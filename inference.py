import argparse
import csv
import json
import os
import warnings

import numpy as np
import torch
import xarray as xr
from tqdm import tqdm

from models import get_models
from train import era5_tp_baseline_mm, get_config_dataloader
from utils.metrics import PrecipMetrics, format_summary
from utils.normalisation import target_max_mm, target_to_mm
from utils.visualization import plot_prediction_vs_target

_SEASON_BY_MONTH = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}


def _season_for_date(date_str):
    month = int(date_str[5:7])
    return _SEASON_BY_MONTH[month]

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"xarray\..*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"xarray\..*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"cartopy\..*")


def _sample_meta(meta, i):
    date = meta["date"][i]
    lead_hours = int(meta["lead_hours"][i])
    member = int(meta["member"][i])
    patch = meta["patch"]
    if isinstance(patch, (list, tuple)):
        patch_i, patch_j = int(patch[0][i]), int(patch[1][i])
    else:
        patch_i = patch_j = None
    return date, lead_hours, member, patch_i, patch_j


def _output_stem(variant, date, lead_hours, member, patch_i, patch_j):
    stem = f"variant{variant}_{date}_{lead_hours:04d}h"
    if member is not None and member >= 0:
        stem += f"_m{member}"
    if patch_i is not None:
        stem += f"_p{patch_i}-{patch_j}"
    return stem


def _save_prediction_netcdf(path, pred_mm, target_mm, era5_coarse_mm, lat, lon, date, lead_hours, member):
    ds = xr.Dataset(
        {
            "precipitation_pred": (("latitude", "longitude"), pred_mm,
                                   {"units": "mm/day", "long_name": "downscaled daily precipitation"}),
            "precipitation_target": (("latitude", "longitude"), target_mm,
                                     {"units": "mm/day", "long_name": "IMERG daily precipitation"}),
            "precipitation_era5_coarse": (("latitude", "longitude"), era5_coarse_mm,
                                          {"units": "mm/day",
                                           "long_name": "ERA5 tp, 9x9 area-mean cells bilinearly "
                                                        "upsampled (aligned) onto the fine grid -- the "
                                                        "baseline, not a downscaling"}),
        },
        coords={"latitude": lat, "longitude": lon},
        attrs={"date": date, "lead_hours": lead_hours, "member": member, "units": "mm/day",
               "note": "All precipitation fields are physical mm/day: model output was converted "
                       "from normalized log1p space via utils.normalisation.target_to_mm "
                       "(clamp at target max_mm, inverse z-score, expm1, clip >= 0)."},
    )
    ds.to_netcdf(path)


@torch.no_grad()
def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config, dataset, loader = get_config_dataloader(args.config, args.batch_size, region_override=args.region,
                                                      shuffle=False)
    target_norm = dataset.target_spec["normalisation"]
    max_mm = target_max_mm(dataset.target_spec)
    if dataset.channel_index("tp") is None:
        raise ValueError("inference.py needs a 'tp' input in the config (the coarse ERA5 "
                          "precipitation field) for the ERA5 baseline and comparison panel.")

    probe_batch = next(iter(loader))
    dynamic_channels = probe_batch["dynamic_input"].shape[1]
    static_channels = probe_batch["static_input"].shape[1]

    netG, _ = get_models(args.variant, dynamic_channels, static_channels, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    netG.load_state_dict(ckpt["generator_state_dict"])
    netG.eval()
    print(f">> Loaded generator from {args.checkpoint} (epoch {ckpt.get('epoch', '?')} of its source run)")
    trained_norm = ckpt.get("target_normalisation")
    if trained_norm is None:
        warnings.warn("Checkpoint has no saved normalisation record (trained before it was added) -- "
                      "cannot verify it matches this config's stats.")
    elif trained_norm != target_norm:
        raise ValueError(f"Target normalisation mismatch: checkpoint was trained with {trained_norm}, "
                         f"config has {target_norm}. mm outputs would be wrong -- fix the config.")

    netcdf_dir = os.path.join(args.output_dir, "netcdf")
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(netcdf_dir, exist_ok=True)
    if args.plot_every_n > 0:
        os.makedirs(plot_dir, exist_ok=True)

    metrics_path = os.path.join(args.output_dir, "metrics.csv")
    os.makedirs(args.output_dir, exist_ok=True)
    metrics_file = open(metrics_path, "w", newline="")
    writer = csv.writer(metrics_file)
    writer.writerow(["date", "season", "lead_hours", "member", "patch_i", "patch_j",
                     "mae_mm", "bias_mm", "pred_mean_mm", "target_mean_mm", "era5_mean_mm",
                     "era5_mae_mm", "corr", "rain_coverage_frac"])

    n_samples = 0
    acc = {"model": PrecipMetrics(), "zero": PrecipMetrics(), "era5": PrecipMetrics()}
    season_acc = {}

    for batch in tqdm(loader, desc="Running inference"):
        dynamics = batch["dynamic_input"].to(device, non_blocking=True)
        statics = batch["static_input"].to(device, non_blocking=True)
        target = batch["target"]

        pred = netG(dynamics, statics).cpu()

        batch_size = dynamics.shape[0]
        for i in range(batch_size):
            if args.max_samples is not None and n_samples >= args.max_samples:
                break

            date, lead_hours, member, patch_i, patch_j = _sample_meta(batch["meta"], i)
            # Everything below is physical mm/day (see utils.normalisation.target_to_mm).
            pred_mm = target_to_mm(pred[i, 0], target_norm, max_mm)
            target_mm = target_to_mm(target[i, 0], target_norm, max_mm)
            lat = batch["lat"][i].numpy()
            lon = batch["lon"][i].numpy()
            era5_coarse_mm = era5_tp_baseline_mm(batch["dynamic_input"][i:i + 1], dataset,
                                                 pred_mm.shape)[0].astype(np.float32)

            mae_mm = float(np.abs(pred_mm - target_mm).mean())
            bias_mm = float(pred_mm.mean() - target_mm.mean())
            corr = (float(np.corrcoef(pred_mm.ravel(), target_mm.ravel())[0, 1])
                    if pred_mm.std() > 0 and target_mm.std() > 0 else float("nan"))
            rain_coverage_frac = float((target_mm > args.rain_threshold_mm).mean())
            season = _season_for_date(date)
            writer.writerow([date, season, lead_hours, member, patch_i, patch_j,
                              f"{mae_mm:.4f}", f"{bias_mm:.4f}", f"{pred_mm.mean():.4f}",
                              f"{target_mm.mean():.4f}", f"{era5_coarse_mm.mean():.4f}",
                              f"{np.abs(era5_coarse_mm - target_mm).mean():.4f}",
                              f"{corr:.4f}", f"{rain_coverage_frac:.4f}"])
            metrics_file.flush()
            for key, field in (("model", pred_mm), ("zero", np.zeros_like(target_mm)), ("era5", era5_coarse_mm)):
                acc[key].update(field, target_mm)
            season_acc.setdefault(season, PrecipMetrics()).update(pred_mm, target_mm)
            n_samples += 1

            stem = _output_stem(args.variant, date, lead_hours, member, patch_i, patch_j)
            _save_prediction_netcdf(os.path.join(netcdf_dir, f"{stem}.nc"),
                                     pred_mm, target_mm, era5_coarse_mm, lat, lon, date, lead_hours, member)

            if args.plot_every_n > 0 and n_samples % args.plot_every_n == 0:
                plot_prediction_vs_target(
                    pred_mm, target_mm, lat, lon,
                    os.path.join(plot_dir, f"{stem}.png"),
                    title=f"Variant {args.variant} -- {date} (+{lead_hours}h) -- MAE={mae_mm:.3f} mm/day",
                )

        if args.max_samples is not None and n_samples >= args.max_samples:
            break

    metrics_file.close()

    summary = {k: v.summary() for k, v in acc.items()}
    summary["model_by_season"] = {k: v.summary() for k, v in sorted(season_acc.items())}
    summary["n_samples"] = n_samples
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f">> Ran inference on {n_samples} samples. All values in mm/day:")
    for key in ("model", "era5", "zero"):
        print("   " + format_summary(key, summary[key]))
    for season, s in summary["model_by_season"].items():
        print("   " + format_summary(season, s))
    print(f">> Summary (model vs. baselines, by season) saved to {os.path.join(args.output_dir, 'summary.json')}")
    print(f">> Predictions saved to {netcdf_dir}")
    print(f">> Per-sample metrics saved to {metrics_path}")
    if args.plot_every_n > 0:
        print(f">> Diagnostic plots saved to {plot_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run a trained generator checkpoint over a config-driven dataset")
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML config (see configs/)")
    parser.add_argument("--variant", type=int, required=True, choices=[1, 2, 3, 4], help="Generator variant ID")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a checkpoint .pt file")
    parser.add_argument("--output_dir", type=str, default="./predictions")
    parser.add_argument("--region", type=str, default=None, help="Override the config's region")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=None, help="Cap the number of samples processed")
    parser.add_argument("--plot_every_n", type=int, default=0,
                         help="Save a pred/target/diff diagnostic plot every Nth sample (0 disables)")
    parser.add_argument("--rain_threshold_mm", type=float, default=1.0,
                         help="Threshold (mm) a target pixel must exceed to count toward "
                              "rain_coverage_frac in metrics.csv")
    args = parser.parse_args()

    run_inference(args)


if __name__ == "__main__":
    main()
