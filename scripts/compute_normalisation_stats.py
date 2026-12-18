"""
scripts/compute_normalisation_stats.py
--------------------------------------
Compute normalisation stats for every input + the target of a config, from the
real files, over the config's region and start_date..end_date (use the TRAINING
config -- never fit stats on val/test periods).

Stats are computed on each file's NATIVE grid, cropped to the region bounds
(not on resampled patches), using running float64 sums so memory stays flat.
Each variable gets the stat type its config spec declares (log1p -> log1p_mean /
log1p_std, zscore -> mean / std). Prints a YAML block to paste into the template.

Usage:
    python scripts/compute_normalisation_stats.py --config configs/west_africa_train.yaml
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import xarray as xr

from utils.config_loader import load_config
from utils.folder_dataset import _FILENAME_RE, _standardize_dims
from utils.regions import resolve_region


def _files_in_period(var_dir, start, end):
    out = []
    for path in sorted(glob.glob(os.path.join(var_dir, "**", "*.nc"), recursive=True)):
        m = _FILENAME_RE.match(os.path.basename(path))
        if m and (start is None or m.group(1) >= start) and (end is None or m.group(1) <= end):
            out.append(path)
    return out


def compute_stats(data_root, spec, region, start, end):
    files = _files_in_period(os.path.join(data_root, spec["path"]), start, end)
    if not files:
        raise FileNotFoundError(f"No files for '{spec['name']}' under {spec['path']} in [{start}, {end}]")
    norm_type = spec["normalisation"]["type"]
    scale = spec.get("scale")
    n = s = ss = 0.0
    for path in files:
        with xr.open_dataset(path) as ds:
            da = _standardize_dims(ds[list(ds.data_vars)[0]], daily_agg=spec.get("daily_aggregation", "mean"))
            da = da.sortby("latitude").sortby("longitude").sel(
                latitude=slice(region["lat_min"], region["lat_max"]),
                longitude=slice(region["lon_min"], region["lon_max"]))
            x = da.values.astype(np.float64).ravel()
        x = x[np.isfinite(x)]
        if scale is not None:
            x = x * scale
        if norm_type == "log1p":
            x = np.log1p(np.clip(x, 0, None))
        n += x.size
        s += x.sum()
        ss += (x * x).sum()
    mean = s / n
    std = float(np.sqrt(max(ss / n - mean * mean, 0.0)))
    keys = ("log1p_mean", "log1p_std") if norm_type == "log1p" else ("mean", "std")
    return len(files), {keys[0]: float(mean), keys[1]: std}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="A TRAINING config (stats are fit on its period only)")
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = os.path.expanduser(config["data_root"])
    region = resolve_region(config["region"])
    start, end = config.get("start_date"), config.get("end_date")
    print(f"# data_root={data_root}\n# region={region}\n# period={start}..{end}")

    for spec in config["inputs"] + [config["target"]]:
        n_files, stats = compute_stats(data_root, spec, region, start, end)
        inner = ", ".join(f"{k}: {v:.6f}" for k, v in stats.items())
        print(f"{spec['name']:>14s} ({spec['normalisation']['type']}, {n_files} files): stats: {{{inner}}}",
              flush=True)


if __name__ == "__main__":
    main()
