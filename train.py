import argparse
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm

from models import get_models
from models.common import upsample_coarse
from utils.config_loader import load_config
from utils.folder_dataset import ConfigurableDownscalingDataset
from utils.losses import LOSS_REGISTRY, build_extra_losses
from utils.metrics import PrecipMetrics, composite_score, format_summary
from utils.normalisation import DEFAULT_MAX_MM, denormalize, target_max_mm, target_to_mm
from utils.regions import resolve_region
from utils.visualization import plot_prediction_vs_target

# Benign xarray/netCDF4 warnings fired on (almost) every file read -- silenced so they
# don't drown out the per-epoch training log.
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"xarray\..*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"xarray\..*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"cartopy\..*")

CRITERION_GAN = nn.BCEWithLogitsLoss()
CRITERION_PIXEL = nn.L1Loss()


def default_num_workers():
    return min(3, os.cpu_count() or 1)


def get_config_dataloader(config_path, batch_size, region_override=None, shuffle=True, num_workers=None):
    config = load_config(config_path)
    if region_override is not None:
        print(f">> --region override: using '{region_override}' instead of the config's region")
        config["region"] = region_override
    dataset = ConfigurableDownscalingDataset(config)
    if num_workers is None:
        num_workers = default_num_workers()
    # persistent_workers: keep the loader processes alive between epochs instead of
    # re-spawning them each epoch (slow on Windows, where workers start from scratch).
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                         num_workers=num_workers,
                         persistent_workers=num_workers > 0,
                         pin_memory=torch.cuda.is_available())
    return config, dataset, loader


def _find_sample_index_for_region(dataset, region_name):
    """Index of the first dataset sample whose patch contains region_name's center --
    e.g. so the training diagnostic plot always shows Ghana even when training on a
    wider multi-patch region (west_africa/africa) where sample 0 may be a different,
    non-overlapping patch."""
    if dataset.patch is None:
        return 0
    target = resolve_region(region_name)
    target_lat = (target["lat_min"] + target["lat_max"]) / 2
    target_lon = (target["lon_min"] + target["lon_max"]) / 2
    for idx, (_, _, _, patch_i, patch_j) in enumerate(dataset.samples):
        bounds = dataset._patch_region(patch_i, patch_j)
        if (bounds["lat_min"] <= target_lat <= bounds["lat_max"]
                and bounds["lon_min"] <= target_lon <= bounds["lon_max"]):
            return idx
    return 0


def get_dry_run_batch(batch_size, dynamic_channels, static_channels, coarse_shape, fine_shape, device):
    dynamics = torch.rand(batch_size, dynamic_channels, *coarse_shape, device=device)
    statics = torch.rand(batch_size, static_channels, *fine_shape, device=device)
    real_rain = torch.rand(batch_size, 1, *fine_shape, device=device)
    return dynamics, statics, real_rain


def _conditional_input(dynamics, statics, rain):
    """Discriminator input for EVERY variant: aligned upsampled coarse inputs +
    static context + the rain field -- so it judges placement given the inputs."""
    coarse_interp = upsample_coarse(dynamics, rain.shape[-2:])
    return torch.cat([coarse_interp, statics, rain], dim=1)


def _discriminator_inputs(variant, dynamics, statics, real_rain, fake_rain):
    return (_conditional_input(dynamics, statics, real_rain),
            _conditional_input(dynamics, statics, fake_rain))


def discriminator_step(netD, netG, optimizer_D, variant, dynamics, statics, real_rain):
    with torch.no_grad():
        fake_rain = netG(dynamics, statics)

    optimizer_D.zero_grad()
    d_real_input, d_fake_input = _discriminator_inputs(variant, dynamics, statics, real_rain, fake_rain)

    logits_real = netD(d_real_input)
    logits_fake = netD(d_fake_input)
    loss_D_real = CRITERION_GAN(logits_real, torch.ones_like(logits_real))
    loss_D_fake = CRITERION_GAN(logits_fake, torch.zeros_like(logits_fake))
    loss_D = (loss_D_real + loss_D_fake) * 0.5
    loss_D.backward()
    optimizer_D.step()
    return loss_D.item()


def generator_step(netG, netD, optimizer_G, variant, dynamics, statics, real_rain, pixel_weight, use_adversarial,
                    extra_losses=None):
    optimizer_G.zero_grad()
    fake_rain = netG(dynamics, statics)
    loss_G_pixel = CRITERION_PIXEL(fake_rain, real_rain)

    if use_adversarial:
        logits_g = netD(_conditional_input(dynamics, statics, fake_rain))
        loss_G_adv = CRITERION_GAN(logits_g, torch.ones_like(logits_g))
    else:
        loss_G_adv = torch.tensor(0.0, device=fake_rain.device)

    loss_G = loss_G_adv + (pixel_weight * loss_G_pixel)
    extra_values = {}
    for name, weight, fn in (extra_losses or []):
        value = fn(fake_rain, real_rain)
        loss_G = loss_G + weight * value
        extra_values[name] = value.item()

    loss_G.backward()
    optimizer_G.step()
    return {"loss_G": loss_G.item(), "loss_G_adv": loss_G_adv.item(), "loss_G_pixel": loss_G_pixel.item(),
            **extra_values}


def era5_tp_baseline_mm(dynamics, dataset, fine_hw):
    """ERA5 tp (the coarse input channel) in mm/day, bilinearly upsampled onto the
    fine grid (aligned) -- the no-skill-added baseline downscaling must beat.
    Returns a numpy [B, H, W] array, or None if the config has no 'tp' input."""
    tp_idx = dataset.channel_index("tp")
    if tp_idx is None:
        return None
    tp_norm = dataset.inputs_spec[[s["name"] for s in dataset.inputs_spec].index("tp")]["normalisation"]
    tp_fine = upsample_coarse(dynamics[:, tp_idx:tp_idx + 1].float().cpu(), fine_hw)[:, 0].numpy()
    return np.clip(denormalize(tp_fine, tp_norm), 0.0, None)


@torch.no_grad()
def validate(netG, val_loader, device, val_dataset):
    """All metrics in mm/day: predictions and targets go through target_to_mm (clamp in
    normalized space, undo z-score, expm1 out of log space, clip >= 0). Returns
    {'model': summary, 'zero': summary, 'era5': summary} (see utils/metrics.py)."""
    target_norm = val_dataset.target_spec["normalisation"]
    max_mm = target_max_mm(val_dataset.target_spec)
    netG.eval()
    acc = {"model": PrecipMetrics(), "zero": PrecipMetrics(), "era5": PrecipMetrics()}
    for batch in val_loader:
        dynamics = batch["dynamic_input"].to(device, non_blocking=True)
        statics = batch["static_input"].to(device, non_blocking=True)
        fake_rain = netG(dynamics, statics)
        real_mm = target_to_mm(batch["target"][:, 0], target_norm, max_mm)
        fake_mm = target_to_mm(fake_rain[:, 0], target_norm, max_mm)
        acc["model"].update(fake_mm, real_mm)
        acc["zero"].update(np.zeros_like(real_mm), real_mm)
        era5_mm = era5_tp_baseline_mm(batch["dynamic_input"], val_dataset, real_mm.shape[-2:])
        if era5_mm is not None:
            acc["era5"].update(era5_mm, real_mm)
    netG.train()
    return {k: (v.summary() if v.n_pix else None) for k, v in acc.items()}


def _selection_score(val_metrics, select_metric):
    if select_metric == "mae" or val_metrics["era5"] is None:
        return val_metrics["model"]["mae"]
    return composite_score(val_metrics["model"], val_metrics["era5"])


def _save_checkpoint(path, netG, netD, variant, epoch, extra=None):
    payload = {
        "generator_state_dict": netG.state_dict(),
        "discriminator_state_dict": netD.state_dict(),
        "variant": variant,
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    # Write to a temp file and rename, so a crash / power cut mid-save never leaves a
    # truncated checkpoint in place of the previous good one.
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    if args.dry_run:
        print(">> DRY RUN: using synthetic data, no real files needed.")
        dynamic_channels, static_channels = 6, 2
        coarse_shape, fine_shape = (9, 9), (128, 128)

        netG, netD = get_models(args.variant, dynamic_channels, static_channels, device)
        optimizer_G = torch.optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
        optimizer_D = torch.optim.Adam(netD.parameters(), lr=args.lr, betas=(0.5, 0.999))
        dry_norm = {"type": "log1p", "stats": {"log1p_mean": 0.5858, "log1p_std": 1.0429}}
        extra_losses = build_extra_losses(args.losses, args, dry_norm, DEFAULT_MAX_MM)

        for epoch in range(args.epochs):
            use_adversarial = epoch >= args.warmup_epochs
            for _ in range(args.dry_run_steps):
                dynamics, statics, real_rain = get_dry_run_batch(
                    args.batch_size, dynamic_channels, static_channels, coarse_shape, fine_shape, device
                )
                if use_adversarial:
                    loss_D = discriminator_step(netD, netG, optimizer_D, args.variant, dynamics, statics, real_rain)
                else:
                    loss_D = 0.0
                losses = generator_step(
                    netG, netD, optimizer_G, args.variant, dynamics, statics, real_rain,
                    args.pixel_weight, use_adversarial, extra_losses=extra_losses,
                )
            tag = "(warmup, no adversarial) " if not use_adversarial else ""
            extra_str = "".join(f" | Loss_{k}: {v:.4f}" for k, v in losses.items()
                                 if k not in ("loss_G", "loss_G_adv", "loss_G_pixel"))
            print(f"Epoch [{epoch+1}/{args.epochs}] (dry run) {tag}"
                  f"Loss_D: {loss_D:.4f} | Loss_G_adv: {losses['loss_G_adv']:.4f} | "
                  f"Loss_G_pixel: {losses['loss_G_pixel']:.4f}{extra_str}")

        ckpt_path = os.path.join(args.checkpoint_dir, f"variant{args.variant}_dryrun.pt")
        _save_checkpoint(ckpt_path, netG, netD, args.variant, args.epochs)
        print(f">> Dry run complete. Checkpoint saved to {ckpt_path}")
        return

    train_config, train_dataset, train_loader = get_config_dataloader(
        args.config, args.batch_size, region_override=args.region, num_workers=args.num_workers)
    target_norm = train_dataset.target_spec["normalisation"]
    max_mm = target_max_mm(train_dataset.target_spec)
    # Saved into every checkpoint, so inference can verify it denormalizes with the
    # SAME stats the model was trained with.
    norm_record = {"target_normalisation": target_norm, "target_max_mm": max_mm,
                   "inputs": [{"name": s["name"], "normalisation": s["normalisation"]}
                              for s in train_dataset.inputs_spec],
                   "additional_data": list(train_dataset.additional_data)}

    probe_batch = next(iter(train_loader))
    dynamic_channels = probe_batch["dynamic_input"].shape[1]
    static_channels = probe_batch["static_input"].shape[1]

    val_loader = None
    if args.val_config:
        _, val_dataset, val_loader = get_config_dataloader(
            args.val_config, args.batch_size, region_override=args.region, shuffle=False,
            num_workers=args.num_workers,
        )
        print(f">> {len(val_dataset)} validation samples")

    netG, netD = get_models(args.variant, dynamic_channels, static_channels, device)

    optimizer_G = torch.optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(netD.parameters(), lr=args.lr, betas=(0.5, 0.999))

    best_score = float("inf")
    best_epoch = None
    epochs_since_best = 0
    last_plotted_epoch = None
    start_epoch = 0
    best_path = os.path.join(args.checkpoint_dir, f"variant{args.variant}_best.pt")
    last_path = os.path.join(args.checkpoint_dir, f"variant{args.variant}_last.pt")

    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        if ckpt.get("variant", args.variant) != args.variant:
            raise SystemExit(f"--resume_from {args.resume_from} is a variant {ckpt['variant']} checkpoint, "
                             f"but --variant {args.variant} was given.")
        netG.load_state_dict(ckpt["generator_state_dict"])
        if "discriminator_state_dict" in ckpt:
            netD.load_state_dict(ckpt["discriminator_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        state = ckpt.get("training_state")
        if state is not None:
            # A *_last.pt checkpoint: restore everything, continue exactly where it stopped.
            optimizer_G.load_state_dict(state["optimizer_G"])
            optimizer_D.load_state_dict(state["optimizer_D"])
            best_score = state["best_score"]
            best_epoch = state["best_epoch"]
            epochs_since_best = state["epochs_since_best"]
            last_plotted_epoch = state["last_plotted_epoch"]
            print(f">> Resuming from {args.resume_from}: epoch {start_epoch} done "
                  f"(full state: weights, optimizers, best score {best_score:.4f} at epoch {best_epoch})")
        else:
            # A *_best.pt (or older) checkpoint: weights only; optimizers restart.
            if "val_score" in ckpt and ckpt.get("select_metric", args.select_metric) == args.select_metric:
                best_score = ckpt["val_score"]
                best_epoch = start_epoch
            print(f">> Resuming from {args.resume_from}: epoch {start_epoch} done "
                  f"(weights only -- optimizer state starts fresh)")
        if start_epoch >= args.epochs:
            print(f">> Nothing to do: checkpoint is already at epoch {start_epoch} of --epochs {args.epochs}.")
            return
    plot_dir = args.plot_dir or os.path.join(args.checkpoint_dir, "plots")
    plot_sample_idx = _find_sample_index_for_region(val_dataset, args.plot_region) if val_loader is not None else None
    extra_losses = build_extra_losses(args.losses, args, target_norm, max_mm)

    for epoch in range(start_epoch, args.epochs):
        use_adversarial = epoch >= args.warmup_epochs
        netG.train()
        netD.train()

        sum_loss_D = sum_loss_G = sum_loss_G_adv = sum_loss_G_pixel = 0.0
        sum_extra = {name: 0.0 for name, _, _ in extra_losses}
        n_batches = 0

        epoch_tag = "(warmup)" if not use_adversarial else ""
        # One bar per epoch, updated in place: fixed width (so it never wraps onto a new
        # line in a narrow terminal), throttled refresh, and kept on screen when done.
        progress = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}] {epoch_tag}".strip(),
                        leave=True, ncols=110, mininterval=1.0)
        for batch in progress:
            dynamics = batch["dynamic_input"].to(device, non_blocking=True)
            statics = batch["static_input"].to(device, non_blocking=True)
            real_rain = batch["target"].to(device, non_blocking=True)

            if use_adversarial:
                loss_D = discriminator_step(netD, netG, optimizer_D, args.variant, dynamics, statics, real_rain)
            else:
                loss_D = 0.0

            losses = generator_step(
                netG, netD, optimizer_G, args.variant, dynamics, statics, real_rain,
                args.pixel_weight, use_adversarial, extra_losses=extra_losses,
            )

            sum_loss_D += loss_D
            sum_loss_G += losses["loss_G"]
            sum_loss_G_adv += losses["loss_G_adv"]
            sum_loss_G_pixel += losses["loss_G_pixel"]
            for name in sum_extra:
                sum_extra[name] += losses[name]
            n_batches += 1
            # Compact postfix (the full per-term breakdown is printed once at epoch end).
            postfix = f"G_pix={sum_loss_G_pixel/n_batches:.3f}"
            if use_adversarial:
                postfix = f"D={sum_loss_D/n_batches:.3f} G_adv={sum_loss_G_adv/n_batches:.3f} " + postfix
            progress.set_postfix_str(postfix, refresh=False)

        n = max(n_batches, 1)
        tag = "(warmup, no adversarial) " if not use_adversarial else ""
        extra_str = "".join(f" | Loss_{name}: {total/n:.4f}" for name, total in sum_extra.items())
        print(f"Epoch [{epoch+1}/{args.epochs}] {tag}"
              f"Loss_D: {sum_loss_D/n:.4f} | Loss_G_adv: {sum_loss_G_adv/n:.4f} | "
              f"Loss_G_pixel: {sum_loss_G_pixel/n:.4f}{extra_str}")

        if val_loader is not None:
            val_metrics = validate(netG, val_loader, device, val_dataset)
            score = _selection_score(val_metrics, args.select_metric)
            print("           " + format_summary("model", val_metrics["model"]))
            if epoch == 0:   # baselines don't change -- print once for reference
                for name in ("zero", "era5"):
                    if val_metrics[name] is not None:
                        print("           " + format_summary(name, val_metrics[name]))
            print(f"           Val score ({args.select_metric}, lower=better): {score:.4f}")

            if score < best_score:
                best_score = score
                best_epoch = epoch + 1
                epochs_since_best = 0
                _save_checkpoint(best_path, netG, netD, args.variant, epoch + 1,
                                  extra={"val_mae_mm": val_metrics["model"]["mae"],
                                         "val_score": score, "select_metric": args.select_metric,
                                         "val_metrics": val_metrics, **norm_record})
                print(f"           >> New best (score={best_score:.4f}). Saved to {best_path}")
            else:
                epochs_since_best += 1

            if args.plot_every > 0 and (epoch + 1) % args.plot_every == 0:
                if best_epoch is None:
                    print("           >> Skipping validation plot: no best checkpoint saved yet")
                elif best_epoch == last_plotted_epoch:
                    print(f"           >> Skipping validation plot: best checkpoint unchanged "
                          f"since last plot (still epoch {best_epoch})")
                else:
                    plot_netG, _ = get_models(args.variant, dynamic_channels, static_channels, device)
                    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
                    plot_netG.load_state_dict(best_ckpt["generator_state_dict"])
                    plot_netG.eval()

                    plot_batch = default_collate([val_dataset[plot_sample_idx]])
                    target_norm = val_dataset.target_spec["normalisation"]
                    with torch.no_grad():
                        pred = plot_netG(plot_batch["dynamic_input"].to(device),
                                          plot_batch["static_input"].to(device))
                    pred_mm = target_to_mm(pred[0, 0], target_norm, max_mm)
                    target_mm = target_to_mm(plot_batch["target"][0, 0], target_norm, max_mm)
                    lat = plot_batch["lat"][0].numpy()
                    lon = plot_batch["lon"][0].numpy()

                    plot_path = os.path.join(plot_dir, f"variant{args.variant}_epoch{epoch+1}.png")
                    plot_prediction_vs_target(
                        pred_mm, target_mm, lat, lon, plot_path,
                        title=f"Variant {args.variant} -- best checkpoint (epoch {best_ckpt['epoch']}) "
                              f"-- evaluated at epoch {epoch+1}",
                    )
                    last_plotted_epoch = best_epoch
                    print(f"           >> Saved validation plot to {plot_path}")

        if not args.save_best_only and ((epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1):
            ckpt_path = os.path.join(args.checkpoint_dir, f"variant{args.variant}_epoch{epoch+1}.pt")
            _save_checkpoint(ckpt_path, netG, netD, args.variant, epoch + 1, extra=norm_record)
            print(f">> Checkpoint saved to {ckpt_path}")

        # Always keep the latest full training state (overwritten each epoch), so an
        # interrupted run continues with --resume_from <checkpoint_dir>/variant{N}_last.pt.
        _save_checkpoint(last_path, netG, netD, args.variant, epoch + 1, extra={
            **norm_record,
            "training_state": {
                "optimizer_G": optimizer_G.state_dict(),
                "optimizer_D": optimizer_D.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "epochs_since_best": epochs_since_best,
                "last_plotted_epoch": last_plotted_epoch,
            },
        })

        if val_loader is not None and args.patience > 0 and epochs_since_best >= args.patience:
            print(f">> Early stopping: no validation improvement for {args.patience} epochs "
                  f"(best epoch {best_epoch}, score {best_score:.4f}).")
            break


def main():
    parser = argparse.ArgumentParser(description="Meteorological Downscaling Operational Core Engine")
    parser.add_argument("--config", type=str, default=None, help="Path to a training YAML config (see configs/)")
    parser.add_argument("--val_config", type=str, default=None, help="Path to a validation YAML config")
    parser.add_argument("--region", type=str, default=None, help="Override the config's region")
    parser.add_argument("--variant", type=int, required=True, choices=[1, 2, 3, 4], help="Downscaling Model Variant ID")
    parser.add_argument("--batch_size", type=int, default=16, help="Optimization deployment batch allocation")
    parser.add_argument("--epochs", type=int, default=50, help="Total epochs loop passes")
    parser.add_argument("--lr", type=float, default=2e-4, help="Adam optimizer base learning rate")
    parser.add_argument("--pixel_weight", type=float, default=10.0, help="L1 pixel-loss weight in the generator loss")
    parser.add_argument("--warmup_epochs", type=int, default=5,
                         help="Epochs of pixel loss only before the discriminator/adversarial term is introduced.")
    parser.add_argument("--losses", type=str, nargs="+", default=[], choices=list(LOSS_REGISTRY),
                         help="Extra generator loss terms to add on top of the base pixel (L1) + adversarial "
                              f"loss. Repeatable, e.g. --losses rain_weighted gradient. Available: {list(LOSS_REGISTRY)} "
                              "(see utils/losses.py for what each one does).")
    parser.add_argument("--rain_weight_loss_weight", type=float, default=1.0,
                         help="Weight for the 'rain_weighted' loss term (only used if it's in --losses)")
    parser.add_argument("--rain_weight_factor", type=float, default=5.0,
                         help="Extra multiplier applied to pixels above --rain_threshold_mm, "
                              "for the 'rain_weighted' loss term")
    parser.add_argument("--rain_threshold_mm", type=float, default=1.0,
                         help="Rain/no-rain threshold in mm/day for the 'rain_weighted' and 'wet_dry' "
                              "loss terms (converted to the target's normalized space internally)")
    parser.add_argument("--wet_dry_loss_weight", type=float, default=1.0,
                         help="Weight for the 'wet_dry' (rain occurrence / placement) loss term")
    parser.add_argument("--mass_loss_weight", type=float, default=1.0,
                         help="Weight for the 'mass' (patch-mean mm/day amount) loss term")
    parser.add_argument("--gradient_loss_weight", type=float, default=1.0,
                         help="Weight for the 'gradient' (spatial-structure) loss term (only used if it's in --losses)")
    parser.add_argument("--ssim_loss_weight", type=float, default=1.0,
                         help="Weight for the 'ssim' (1-SSIM structural) loss term (only used if it's in --losses)")
    parser.add_argument("--ssim_c1", type=float, default=0.01 ** 2, help="SSIM stabilizing constant C1")
    parser.add_argument("--ssim_c2", type=float, default=0.03 ** 2, help="SSIM stabilizing constant C2")
    parser.add_argument("--select_metric", type=str, default="composite", choices=["composite", "mae"],
                         help="Validation score for picking the best checkpoint. 'composite' = "
                              "MAE/MAE_era5 + |relative bias| + (1-FSS@1mm) + (1-FSS@10mm) -- balances "
                              "amount and placement; 'mae' alone favours smooth, dry predictions.")
    parser.add_argument("--patience", type=int, default=15,
                         help="Stop after this many epochs without validation improvement (0 = never)")
    parser.add_argument("--num_workers", type=int, default=default_num_workers(),
                         help="DataLoader worker processes reading the NetCDF files. Raise it "
                              "(e.g. 8) if the GPU is waiting on data; lower it if RAM runs out.")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--checkpoint_every", type=int, default=5)
    parser.add_argument("--save_best_only", action="store_true",
                         help="Skip periodic --checkpoint_every snapshots; only save "
                              "variant{N}_best.pt when validation improves (requires --val_config).")
    parser.add_argument("--plot_every", type=int, default=20,
                         help="Epoch interval for saving a pred/target/diff diagnostic plot from the "
                              "current best checkpoint against a fixed validation sample (0 disables; "
                              "no-op without --val_config).")
    parser.add_argument("--plot_dir", type=str, default=None,
                         help="Directory for diagnostic plots (default: <checkpoint_dir>/plots)")
    parser.add_argument("--plot_region", type=str, default="ghana",
                         help="Named region (see utils/regions.py) whose center picks which "
                              "validation patch the diagnostic plot uses -- matters when "
                              "training on a wider multi-patch region (e.g. west_africa), "
                              "where the first patch may not be this one.")
    parser.add_argument("--resume_from", type=str, default=None, help="Continue an interrupted run from a checkpoint: variant{N}_last.pt restores the full state (weights, optimizers, epoch, best score); variant{N}_best.pt restores weights and epoch only.")
    parser.add_argument("--dry_run", action="store_true", help="Train on synthetic data -- no real config/files needed")
    parser.add_argument("--dry_run_steps", type=int, default=3)
    args = parser.parse_args()

    if not args.dry_run and args.config is None:
        parser.error("--config is required unless --dry_run is set")

    if args.save_best_only and args.val_config is None:
        parser.error("--save_best_only requires --val_config (otherwise no checkpoint would ever be saved)")

    train(args)


if __name__ == "__main__":
    main()
