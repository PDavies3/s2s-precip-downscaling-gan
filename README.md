# S2S Precipitation Downscaling GAN

Multi-variant GAN pipeline (SRGAN, Pix2Pix, Hybrid U-Net, STFA-GAN) for downscaling
ECMWF S2S forecasts to IMERG-resolution precipitation over West Africa, with a
config-driven variable system and automated test suite.

A configuration-driven GAN pipeline for statistical downscaling of ECMWF S2S
subseasonal forecasts to high-resolution IMERG precipitation fields. Supports
four interchangeable generator architectures (SRGAN, Pix2Pix, Hybrid U-Net, and
a Spatio-Topographic Feature-Attention GAN) selected via a single CLI flag,
with surface and atmospheric input variables declared in one config file — no
model code changes needed to add new predictors. Built for West African
rainfall applications (Ghana domain).

Verified working on CPU: `pytest tests/ -v` → 43 passed.

**Topics:** `gan` `precipitation-downscaling` `climate-deep-learning` `pytorch`
`s2s-forecasting` `west-africa` `imerg` `super-resolution`

## Structure
```
configs/                # YAML configs: variables, region, normalisation, dates (extends-based)
train.py                # training CLI entrypoint: --config/--val_config, --variant {1,2,3,4}, --dry_run
inference.py            # inference CLI entrypoint: run a trained checkpoint over a config-driven dataset
models/                 # generators, discriminator, factory router
utils/config_loader.py  # YAML loader (`extends` inheritance, `!env` tags)
utils/regions.py        # named region presets (africa / west_africa / ghana)
utils/normalisation.py  # per-variable zscore/log1p transforms + target_to_mm (log space -> mm/day)
utils/metrics.py        # MAE/bias/corr/CSI/FSS in mm/day, zero + ERA5 baselines
utils/losses.py         # optional generator loss terms (wet_dry, mass, rain_weighted, ...)
models/common.py        # aligned coarse->fine upsampling, ICNR init, static encoder
scripts/compute_normalisation_stats.py  # fit stats on the training period/region
utils/additional_features.py  # computed static context channels (latlon, day_of_year)
utils/folder_dataset.py # unified per-variable-folder NetCDF dataloader (production, real data)
tests/                  # dataset, architecture (fwd pass), gradient (backward pass) checks
.github/workflows/      # CI: runs the test suite on every push/PR
```

## Configuration

All user-facing settings live in YAML configs under `configs/` — no need to
touch model or dataloader code to change what you train on.

### `configs/ghana_template.yaml` — variable + region declarations
The shared base that `configs/ghana_train.yaml` and `configs/ghana_val.yaml`
`extends:`, so training and validation can never drift apart on which
variables are used.

| Setting | Purpose |
|---|---|
| `region` | Named preset (`africa` / `west_africa` / `ghana`) or explicit `{lat_min, lat_max, lon_min, lon_max}` |
| `patch` | `{coarse_shape, fine_shape, coarse_resolution_deg}` — see below |
| `inputs` | List of `{name, path, normalisation, [levels], [scale]}` — single-level or pressure-level (via `levels`) dynamic predictors |
| `target` | The IMERG precipitation variable + its normalisation |
| `additional_data` / `additional_data_paths` | Static high-resolution context, computed (`latlon`, `day_of_year`) or file-based (`landmask`, `elevation`) |

**Data archive:** a folder named `era5_imerg_daily` **next to the repo**
(`<parent>/s2s-precip-downscaling-gan` + `<parent>/era5_imerg_daily`). The
template's default `data_root` is `../era5_imerg_daily`; relative `data_root`
values are resolved against the repo root (not the working directory). Override
with `export DOWNSCALING_DATA_ROOT=/abs/path`. Used in its own layout: `era5_<var>/<var>_YYYY-MM-DD.nc` for `tp`, `cape`, `tcw`,
`t2m`, `msl`, `u_850`, `v_850`, `w_850`, `w_700`, `w_200` (daily, 0.25°,
ERA5 `tp` already in **mm/day**), `imerg/precipitation_YYYY-MM-DD.nc` (IMERG
daily, mm/day, 0.1°), and `static/elevation.nc` (m) + `static/land_mask.nc`
(0/1) on the IMERG grid. Coverage 3.55–24.95°N / 18.45°W–16.45°E, complete
2019-01-01 → 2025-12-31.

**Splits:** train 2019–2023, validate 2024 (full year — checkpoint selection
sees wet *and* dry seasons), test 2025 (never used for training or selection).

**Normalisation stats** are fit on the training period over the West Africa
region (4–25°N, 18°W–16°E) only, with
`scripts/compute_normalisation_stats.py --config configs/west_africa_train.yaml`
(`make stats`). Precipitation (`tp`, target) and `cape` use log1p; the rest
z-score; elevation is converted to km; the land mask is used raw. If you change
the training domain, re-run the script and paste its output into
`configs/ghana_template.yaml`.

### `configs/ghana_train.yaml` / `configs/ghana_val.yaml` / `configs/west_africa_*.yaml` / `configs/africa_*.yaml`
Each `extends:` its template (`west_africa_template.yaml` and
`africa_template.yaml` both `extend: ghana_template.yaml`, overriding only
`region`, so every domain always trains on the same variable set) and
overrides only `start_date`/`end_date` (and, for training configs,
`patch.random_offset: true`). `data_root` comes from the template:
`!env ${DOWNSCALING_DATA_ROOT:-<default path>}` — the `:-default` fallback is
supported by `utils/config_loader.py`.

**Expected data layout** (one folder per variable under `data_root`):
```
<data_root>/<path>/[number_<member>/][level_<N>/]<name>_<date>[-<HHMM>].nc
```
Every ensemble member is indexed as a **separate** training sample, not
averaged. Dimension names (`latitude`/`longitude` vs. `lat`/`lon`) and a
leftover singleton `time` axis are normalized automatically per file (see
`utils/folder_dataset.py`'s `_standardize_dims`) — real ERA5 and IMERG files
don't actually agree with each other on either convention.

**To add a new predictor variable:** add one entry to `inputs:` in
`configs/ghana_template.yaml`. Channel counts propagate automatically —
`train.py` probes a batch off the dataloader and passes the real channel
count into the model factory (`models/__init__.py`) — no other file needs
to change.

**IMPORTANT — the `patch` block:** all four generators need the static/target
grid to be exactly 128×128, and variants 1/3/4 additionally need the dynamic
input to be exactly 9×9 (`PixelShuffle(4)` ×2 = ×16, then a 17×17 valid conv
crops 144 → 128). With `coarse_resolution_deg: 1.5` one patch is 13.5° on a
side, and:
- each of the 9×9 **coarse cells is the area mean** of the ERA5 pixels inside
  it (a real grid-box value, like a coarse forecast model's) — not a bilinear
  point sample, which aliases noisy fields like `tp`/`w`;
- the **fine grid is the inner 12°** of the patch (half a coarse cell inset on
  each side) at 1.5/16 = 0.09375°/pixel — exactly the footprint the
  generators' 9 → 144 → crop-8 → 128 path produces, so output pixel *m* and
  target pixel *m* are at the same lat/lon (`patch.upsample_factor: 16`);
- every field is sorted to **ascending lat/lon (row 0 = south)** first — see
  "Fixes" below.

With `patch.random_offset: true` (training configs only) the whole tiling is
shifted by a random offset within the region's slack on every draw, so the
model sees continuously varying patch positions and the strips a fixed tiling
never reaches (e.g. 9–16°E). The region is otherwise **tiled** into as many
non-overlapping patches of that 13.5°×13.5° physical size as fit: `ghana` (7×5°) yields a single 1×1 patch,
`west_africa` (21×34°) yields 1×2 = 2, and `africa` (73×72°) yields 5×5 = 25
— see `utils/folder_dataset.py`'s module docstring for the full mechanics.

**Setting your data path** (only needed if the archive isn't next to the repo):
```bash
export DOWNSCALING_DATA_ROOT=/path/to/era5_imerg_daily
```

## Fixes for precipitation placement and amount (Dec 2026)

An assessment of the first trained checkpoint (`variant1_best.pt`) found a
large wet bias (+50 to +150 mm/day seasonal means, up to 800 mm/day on single
days) and rain in the wrong places. Causes found and fixed:

1. **Inputs were N–S flipped relative to the target.** ERA5 stores latitude
   N→S, IMERG and the static files S→N, and the dataset kept each file's own
   order. On real JJA patches, corr(ERA5 `tp`, IMERG) was **0.07 as loaded vs
   0.49 flipped** (0.52 after the fix, JJA 2024). Every field is now sorted to
   ascending lat/lon (`_to_ascending` in `utils/folder_dataset.py`).
2. **Wrong target normalisation stats** (log1p mean/std 1.77/2.27 vs. the real
   ~0.4–0.6/~0.9–1.0): a log-space error of +1σ became ~10× too much rain.
   Recomputed from the archive (see above).
3. **No bound on predictions in mm.** Every precipitation output now goes
   through one function, `utils.normalisation.target_to_mm`: clamp in
   normalized space at the target's `max_mm` (500 mm/day), undo the z-score,
   `expm1` back from log space, clip at ≥ 0 mm (the old inverse could return
   negative mm). Used for validation, checkpoint selection, inference
   NetCDF/CSV, and plots.
4. **Variants 1 and 3 ignored the static context** (terrain, coast, lat/lon,
   season) and their discriminators were unconditional. Both now fuse a static
   encoder at full resolution, and **every discriminator is conditional** on
   the aligned coarse inputs + statics.
5. **Coarse inputs were bilinear point samples** at a 1.69° spacing (not the
   configured 1.5°) and the target spanned a 1.125× larger footprint than the
   generators produce. Fixed by the area-mean / inner-footprint geometry above;
   variant 2 and the discriminator use the same aligned upsampling
   (`models/common.py::upsample_coarse`).
6. **PixelShuffle checkerboard artifacts** (blocky blobs in dry seasons):
   ICNR initialisation for every conv feeding a PixelShuffle.
7. **ERA5 `tp` was scaled ×1000** (metres → mm), but this archive is already in
   mm/day; the `scale` was removed.
8. **Checkpoint selection by MAE alone** favoured smooth/dry output; selection
   now uses a composite of amount and placement skill (below), with early
   stopping.

`checkpoints/variant1_best.pt` was trained on flipped inputs with the old
architecture — it does not load into the new variant 1 and should be retrained.
The rain occurrence/amount losses and metrics are described under "Model
design notes". **Not done yet:** a stochastic generator (noise input +
ensemble/CRPS loss), the main remaining lever for convective-scale placement.

## IMPORTANT: known bug fixed in an earlier version
Older duplicate files (`srgan_v1.py`, `pix2pix_v2.py`, `unet_v3.py`, `stfagan_v4.py`)
had a PixelShuffle channel mismatch (256 instead of 1024/512 pre-shuffle channels),
which crashes with:
```
RuntimeError: expected input[...] to have 64 channels, but got 16 channels instead
```
These files are NOT included here. Only the corrected `variant*_*.py` files are used.
Do not reintroduce the old `_v1`/`_v2`/`_v3`/`_v4`-suffixed files into this folder.

## Model design notes

**Selectable extra loss terms (`--losses`).** By default the generator loss is
just pixel (L1) + adversarial. Plain L1 on sparse, skewed precipitation
rewards a blurry, conservative prediction. `utils/losses.py` adds optional
terms, layered on with `--losses <name> [<name> ...]` (the Makefile's
recommended set is `rain_weighted wet_dry mass`):
- `wet_dry` — rain **occurrence/placement**: BCE between a soft wet/dry call on
  the prediction and the target's wet/dry mask at `--rain_threshold_mm`.
- `mass` — rain **amount**: relative error of each sample's patch-mean
  precipitation in **mm/day** (computed through the differentiable
  `target_to_mm_torch`), so a log-space overshoot is penalized as the large mm
  error it really is.
- `rain_weighted` — L1 with extra weight (`--rain_weight_factor`) on pixels
  wetter than `--rain_threshold_mm` (given in mm/day, converted to normalized
  space internally).
- `gradient` — L1 on finite-difference spatial gradients.
- `ssim` — `1 - SSIM`; its constants (`--ssim_c1`/`--ssim_c2`) may need
  retuning for z-scored values.

Each has its own `--*_loss_weight`. All are additive on top of the base
pixel+adversarial loss.

**No output activation on any generator.** The target fed to the pixel loss
is the `log1p` normalization from `target:` in `configs/ghana_template.yaml`
— which, despite the name, is a *z-scored* log1p value
(`(log1p(x) - log1p_mean) / log1p_std`), not a plain log1p. That's negative
for any below-average log-precip pixel, including every dry pixel (`log1p(0)`
alone z-scores to about -0.45) — so on a semi-arid domain, most target pixels
are negative. Forcing a non-negative output activation (`ReLU`, and
`Softplus` doesn't fix it either — both were tried) makes most of that range
unreachable, and the generator collapses to a near-constant output within a
couple of epochs, freezing the training loss. Physical (mm) non-negativity
and the `max_mm` ceiling are enforced when converting back to mm
(`target_to_mm`), so they don't need to be enforced in normalized training
space.

**Checkpoint selection metric.** `validate()` in `train.py` converts
prediction and target to mm/day (`target_to_mm`) and scores them with
`utils/metrics.py` — MAE, bias, pattern correlation, CSI/POD/FAR at 1/10/25
mm/day, and Fractions Skill Score at 1/10 mm/day — alongside two baselines,
**zero rain** and **ERA5 `tp` upsampled** (printed in the first epoch). With
the default `--select_metric composite` the best checkpoint minimizes
`MAE/MAE_era5 + |relative bias| + (1-FSS@1) + (1-FSS@10)`, balancing amount
and placement (`--select_metric mae` restores the old behaviour).
`--patience` (default 15) stops training after that many epochs without
improvement. Each checkpoint stores the normalisation stats it was trained
with; `inference.py` refuses to run if the config's target stats differ.

**`--save_best_only`.** Skips the periodic `--checkpoint_every` snapshots and
only writes `variant{N}_best.pt` when validation MAE improves. Requires
`--val_config` (otherwise nothing would ever be saved). Default behavior
(periodic + best) is unchanged if you don't pass it.

**`--plot_every N`** (default 20, `0` disables). Every `N` epochs, reloads
the *current best* checkpoint (not necessarily this epoch's live weights)
and predicts on a fixed validation sample so you can visually track how the
same location/date improves across training, rather than comparing against
a different random patch each time. Saves a 1x3 prediction/target/difference
plot (all denormalized to mm) to `<checkpoint_dir>/plots/`. If the best
checkpoint hasn't changed since the last plot (validation hasn't improved in
that interval), it skips instead of re-rendering an identical plot.

**`--plot_region`** (default `"ghana"`) picks *which* validation sample is
that fixed one: `_find_sample_index_for_region()` in `train.py` selects the
first validation sample whose patch contains this named region's center
(see `utils/regions.py`), not simply sample index 0. This matters once
you're training on a wider multi-patch region like `west_africa` (tiled
into multiple side-by-side patches) or `africa` — sample 0 there is
whichever patch happens to be enumerated first (the southwestern-most tile
of the trained region), which may not overlap Ghana at all. Defaulting to
`"ghana"` means the diagnostic plot always shows Ghana specifically,
regardless of which region you're actually training on.

The plot is georeferenced with Cartopy (`utils/visualization.py`) — each
panel is a `PlateCarree` map with real coastlines, country borders, and
lat/lon gridlines, using the sample's own `lat`/`lon` coordinate arrays
(added to `ConfigurableDownscalingDataset.__getitem__`'s returned dict
alongside `dynamic_input`/`static_input`/`target`). Note: the figure
deliberately skips `fig.tight_layout()` in favor of fixed
`subplots_adjust` margins — combined with `gridlines(draw_labels=True)`,
`tight_layout()` can trigger a cartopy/shapely `GEOSException` on a
degenerate gridline-label clip polygon.

**Console output.** Each epoch shows a live `tqdm` progress bar (with running
`Loss_D`/`Loss_G_adv`/`Loss_G_pixel` in the postfix) over the training
batches, then prints the epoch's summary line once it finishes. A handful of
benign `DeprecationWarning`/`RuntimeWarning` messages that xarray's netCDF4
backend fires on (almost) every file read are filtered out at the top of
`train.py` so they don't drown out the log.

## Setup

Using `uv` (recommended):
```bash
uv sync
uv run pytest tests/ -v
```

Using plain `pip` (e.g. Kaggle notebooks):
```bash
pip install -r requirements.txt
pytest tests/ -v
```

## Run tests
```bash
make test           # full suite
make test-dataset   # dataloader checks only
make test-arch      # forward-pass shape checks only
make test-grad      # gradient-flow checks only
make test-v1 / test-v2 / test-v3 / test-v4   # scoped to one variant
```

## Run training
```bash
# Smoke test -- synthetic data, no config or real files needed
uv run train.py --dry_run --variant 4 --batch_size 4 --epochs 1

# Real training, with validation + checkpointing
uv run train.py --config configs/ghana_train.yaml --val_config configs/ghana_val.yaml \
    --variant 4 --batch_size 4 --epochs 50 --warmup_epochs 5

# Recommended: best-only checkpointing + a diagnostic plot on every new best
uv run train.py --config configs/west_africa_train.yaml --val_config configs/west_africa_val.yaml \
    --variant 1 --batch_size 16 --epochs 50 --warmup_epochs 10 \
    --save_best_only --plot_every 1
```

`--num_workers N` (default `min(3, CPU count)`) sets how many DataLoader processes
read the NetCDF files; raise it (e.g. 8) if the GPU sits waiting on data, lower it
if RAM runs out.

`--save_best_only` drops the periodic `--checkpoint_every` snapshots and
keeps only `variant{N}_best.pt`. `--plot_every 1` checks every epoch, but
(per "Model design notes" above) only actually renders a plot when the best
checkpoint changed since the last one — so in practice it fires exactly on
the epochs where validation improved, not on every single epoch.

## Run inference

`inference.py` loads a trained checkpoint and runs it over any config-driven
dataset (typically the val config, or a held-out test config with a
different `start_date`/`end_date`), producing physical (mm) outputs rather
than training-time diagnostics:

```bash
uv run inference.py --config configs/west_africa_test.yaml --variant 4 \
    --checkpoint checkpoints/variant4_best.pt --output_dir predictions/ \
    --plot_every_n 5
```

All precipitation outputs are physical **mm/day** (converted from log space
via `target_to_mm`). For each sample it writes:
- `predictions/netcdf/variant{N}_<date>_<lead>h[_m<member>][_p<i>-<j>].nc` — an
  `xarray` dataset with `precipitation_pred`/`precipitation_target`/
  `precipitation_era5_coarse` (mm/day) on the sample's real lat/lon grid.
- `predictions/metrics.csv` — one row per sample (`mae_mm, bias_mm,
  pred_mean_mm, target_mean_mm, era5_mean_mm, era5_mae_mm, corr,
  rain_coverage_frac`, plus date/season/patch).
- `predictions/summary.json` — full metrics for the model, the zero and ERA5
  baselines, and the model per season (also printed).
- `predictions/plots/*.png` — the same Cartopy pred/target/diff diagnostic
  as training's `--plot_every`, saved every `--plot_every_n` samples (`0`,
  the default, disables plotting so a full test set doesn't dump thousands
  of images).

`--max_samples` caps how many samples are processed, for a quick check
before running the full dataset.

## GPU quickstart: West Africa, all 4 variants

`train.py` already picks up CUDA automatically
(`torch.device("cuda" if torch.cuda.is_available() else "cpu")`) and pins
DataLoader memory / uses non-blocking transfers when a GPU is present — no
flag needed to opt in.

**1. Get the data onto the GPU machine.** `git pull` only brings the code —
the archive (`era5_imerg_daily`: the ten ERA5 variables, IMERG, and
`static/`) has to be copied separately, e.g.:
```bash
rsync -avh --progress ../era5_imerg_daily gpu-machine:<parent-of-the-repo>/
```
Put it next to the repo there too and no environment variable is needed.

**2. Install dependencies** — `uv sync` (or `pip install -r requirements.txt`
if not using uv). Make sure whatever `torch` gets installed is a CUDA build
matching the GPU machine's CUDA version (the plain PyPI `torch` wheel is
sometimes CPU-only — check `python -c "import torch; print(torch.cuda.is_available())"`
after install).

**3. Train each variant** (up to 100 epochs with early stopping, the
recommended `rain_weighted wet_dry mass` losses, batch_size 16 — lower `BATCH`
if you hit an out-of-memory error), then evaluate on the 2025 test year:
```bash
make train-west-africa-v4 BATCH=16
make infer-west-africa-test VARIANT=4
make evaluate-test VARIANT=4
```
(and likewise `v1`–`v3`; compare their `summary.json` files against the ERA5
baseline.)
Each writes best/periodic checkpoints to `./checkpoints/variant{1,2,3,4}_*.pt`
(override with `--checkpoint_dir`, only available via the underlying
`uv run train.py --config configs/west_africa_train.yaml --val_config
configs/west_africa_val.yaml --variant N ...` if you need a flag the
Makefile targets don't expose).

**Resuming an interrupted run.** Every epoch also overwrites
`variant{N}_last.pt` with the full training state (generator, discriminator,
both optimizers, epoch, best score, early-stopping counter). Rerun the *same*
command with `--resume_from checkpoints/variant{N}_last.pt` and training
continues from the next epoch. `--resume_from` also accepts a `_best.pt`
(weights and epoch only; the optimizers restart). Checkpoints are written to a
temp file and then renamed, so a power cut mid-save leaves the previous one
intact.

**Note on cost:** on this (CPU-only) machine, one epoch of `ghana` (half of
`west_africa`'s sample count) measured 4.5 min (variant 2) up to 72 min
(variant 4) — see the variant-by-variant benchmark earlier in this
project's history for the CPU numbers. A GPU should cut variants 1/3/4
dramatically, since their runtime is dominated by a `kernel_size=17`
convolution that GPUs handle far better than CPUs; variant 2 was already
fast on CPU and won't change as much.
