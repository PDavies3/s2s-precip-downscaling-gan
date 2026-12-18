import glob
import os
import re

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from utils.additional_features import COMPUTED_FEATURES
from utils.normalisation import normalize
from utils.regions import resolve_region

_FILENAME_RE = re.compile(r".*_(\d{4}-\d{2}-\d{2})(?:-(\d{4}))?\.nc$")
_MEMBER_RE = re.compile(r"number_(\d+)")
_LEVEL_RE = re.compile(r"level_(-?\d+)")


def _crop_region(da, region):
    if region is None:
        return da

    lat_vals = da["latitude"].values
    lon_vals = da["longitude"].values

    # handles both ascending and descending coordinate ordering.
    lat_slice = (slice(region["lat_max"], region["lat_min"])
                 if lat_vals[0] > lat_vals[-1]
                 else slice(region["lat_min"], region["lat_max"]))
    lon_slice = (slice(region["lon_max"], region["lon_min"])
                 if lon_vals[0] > lon_vals[-1]
                 else slice(region["lon_min"], region["lon_max"]))

    cropped = da.sel(latitude=lat_slice, longitude=lon_slice)
    if cropped.sizes.get("latitude", 0) == 0 or cropped.sizes.get("longitude", 0) == 0:
        raise ValueError(
            f"Region crop produced an EMPTY array. Requested region={region}, "
            f"but this file's actual lat range is "
            f"[{lat_vals.min():.2f}, {lat_vals.max():.2f}] and lon range is "
            f"[{lon_vals.min():.2f}, {lon_vals.max():.2f}]. Check for overlap."
        )
    return cropped


def _to_ascending(da):
    """Sort to ascending latitude/longitude (row 0 = SOUTH, col 0 = WEST).

    Real archives disagree: ERA5 stores latitude N->S, IMERG and the static
    files S->N. Keeping each file's own order (as earlier versions did) made
    the coarse inputs N-S FLIPPED relative to the target -- on real JJA 2021
    patches corr(ERA5 tp, IMERG) was 0.07 as loaded vs 0.49 once flipped.
    Every field now goes through this, so all arrays share one orientation."""
    for dim in ("latitude", "longitude"):
        vals = da[dim].values
        if vals.size > 1 and vals[0] > vals[-1]:
            da = da.isel({dim: slice(None, None, -1)})
    return da


def _interp_to_points(da, lat_points, lon_points):
    resampled = da.interp(latitude=lat_points, longitude=lon_points, method="linear")
    if np.any(np.isnan(resampled.values)):
        lat_vals, lon_vals = da["latitude"].values, da["longitude"].values
        raise ValueError(
            f"Resampling produced NaN values -- the target grid "
            f"(lat [{lat_points.min():.3f}, {lat_points.max():.3f}], lon "
            f"[{lon_points.min():.3f}, {lon_points.max():.3f}]) extends beyond the "
            f"source file's actual coverage (lat [{lat_vals.min():.3f}, {lat_vals.max():.3f}], "
            f"lon [{lon_vals.min():.3f}, {lon_vals.max():.3f}]). Shrink the region/patch "
            f"or check the source file's extent."
        )
    return resampled


def _resample_to_shape(da, region, shape):
    n_lat, n_lon = shape
    return _interp_to_points(da, np.linspace(region["lat_min"], region["lat_max"], n_lat),
                             np.linspace(region["lon_min"], region["lon_max"], n_lon))


def _resample_to_resolution(da, region, resolution_deg):
    if resolution_deg is None:
        return da
    n_lat = round((region["lat_max"] - region["lat_min"]) / resolution_deg) + 1
    n_lon = round((region["lon_max"] - region["lon_min"]) / resolution_deg) + 1
    return _resample_to_shape(da, region, (n_lat, n_lon))


def _box_weights(src, edges):
    """[n_cells, n_src] row-normalized 0/1 matrix: cell k averages the source
    points whose centers fall in [edges[k], edges[k+1]). None if any cell is empty."""
    w = ((src[None, :] >= edges[:-1, None]) & (src[None, :] < edges[1:, None])).astype(np.float64)
    counts = w.sum(axis=1, keepdims=True)
    if np.any(counts == 0):
        return None
    return w / counts


def _area_mean_to_cells(da, region, shape):
    """Coarse-grain to shape[0] x shape[1] equal cells tiling `region`, each the
    MEAN of the source pixels inside it -- a real grid-box average, like a
    coarse model's grid value. (Bilinear point sampling instead aliases noisy
    fields like tp/w into single-pixel values.) Falls back to sampling at the
    cell centers if the source is coarser than the cells."""
    lat_edges = np.linspace(region["lat_min"], region["lat_max"], shape[0] + 1)
    lon_edges = np.linspace(region["lon_min"], region["lon_max"], shape[1] + 1)
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    w_lat = _box_weights(da["latitude"].values, lat_edges)
    w_lon = _box_weights(da["longitude"].values, lon_edges)
    if w_lat is None or w_lon is None:
        return _interp_to_points(da, lat_c, lon_c)
    vals = w_lat @ np.asarray(da.transpose("latitude", "longitude").values, dtype=np.float64) @ w_lon.T
    if np.any(np.isnan(vals)):
        raise ValueError(f"Area-mean coarse-graining over {region} produced NaN -- source has gaps there.")
    return xr.DataArray(vals.astype(np.float32), dims=("latitude", "longitude"),
                        coords={"latitude": lat_c, "longitude": lon_c})


def _cell_centers(lo, hi, n):
    step = (hi - lo) / n
    return lo + (np.arange(n) + 0.5) * step


def _patch_bounds(region, patch_extent_lat_deg, patch_extent_lon_deg, patch_i, patch_j,
                  offset_lat=0.0, offset_lon=0.0):
    lat_min = region["lat_min"] + offset_lat + patch_i * patch_extent_lat_deg
    lon_min = region["lon_min"] + offset_lon + patch_j * patch_extent_lon_deg
    return {
        "lat_min": lat_min, "lat_max": lat_min + patch_extent_lat_deg,
        "lon_min": lon_min, "lon_max": lon_min + patch_extent_lon_deg,
    }


def _standardize_dims(da, daily_agg="mean"):
    """
    Real source files are NOT consistent about dimension naming, a leftover
    singleton time axis, or even being daily-aggregated at all -- e.g. in one
    real ERA5/IMERG archive, ERA5 files use ('latitude', 'longitude') while
    IMERG files use ('time', 'lon', 'lat') with time of length 1 (one file =
    one date); some raw ERA5 exports also turn up per-date but still hourly,
    with a 24-length 'valid_time' axis and a leftover singleton
    'pressure_level'/'number' axis for single-level pulls. Normalize all of
    these so _crop_region/_resample_to_shape (which always key off
    'latitude'/'longitude') work regardless of the source convention.

    daily_agg picks how that raw 'valid_time' axis collapses to one daily
    value: 'mean' for instantaneous state variables (cape, msl, tcw, u, v, w
    -- matches scripts/build_daily_cache.py's own convention, see its
    docstring), 'sum' for accumulated flux variables (ERA5 tp is an
    hourly-accumulated depth, not an instantaneous rate -- averaging it
    silently undercounts the true daily total by ~24x; verified against a
    known-good pre-aggregated tp file, where sum-over-24h matched exactly
    and mean-over-24h did not).
    """
    rename = {}
    if "lat" in da.dims and "latitude" not in da.dims:
        rename["lat"] = "latitude"
    if "lon" in da.dims and "longitude" not in da.dims:
        rename["lon"] = "longitude"
    if rename:
        da = da.rename(rename)
    if "time" in da.dims:
        if da.sizes["time"] != 1:
            raise ValueError(
                f"Expected exactly one time step per file (one file = one "
                f"date/lead_hours combination), but '{da.name}' at this path "
                f"has {da.sizes['time']}."
            )
        da = da.isel(time=0)
    if "valid_time" in da.dims:
        da = da.sum(dim="valid_time") if daily_agg == "sum" else da.mean(dim="valid_time")
    extra_dims = [d for d in da.dims if d not in ("latitude", "longitude")]
    if extra_dims:
        da = da.squeeze(extra_dims, drop=True)
    return da


def _parse_path(path):
    fname = os.path.basename(path)
    m = _FILENAME_RE.match(fname)
    if not m:
        return None
    date_str, llll = m.groups()
    member_match = _MEMBER_RE.search(path)
    level_match = _LEVEL_RE.search(path)
    member = int(member_match.group(1)) if member_match else None
    level = int(level_match.group(1)) if level_match else None
    lead_hours = int(llll) if llll is not None else 0
    return date_str, lead_hours, member, level


class ConfigurableDownscalingDataset(Dataset):
    """
    Two resampling modes, controlled by whether config['patch'] is present:

    - No `patch` block (default): the whole `region` is resampled to one
      sample, using each spec's own `resolution_deg` (or native resolution
      if omitted). Fine for a region whose real extent is already close to
      what you want a single sample to cover.

    - `patch` block present: `coarse_resolution_deg` fixes the PHYSICAL size
      of one coarse pixel (e.g. matching the real S2S native grid spacing),
      and `coarse_shape`/`fine_shape` are the fixed pixel counts the chosen
      model variant requires (9x9 / 128x128 for variants 1/3/4). The region
      is tiled into a grid of non-overlapping patches, each exactly
      coarse_shape/fine_shape pixels at that fixed physical resolution --
      so a bigger region (e.g. west_africa) yields MORE samples at the same
      real resolution, rather than the same number of samples at coarser
      resolution. A region smaller than one patch's physical footprint
      (patch_extent_deg = coarse_shape[i] * coarse_resolution_deg) still
      yields exactly one patch, whose bounds extend past the named region
      -- that's inherent to the model's fixed receptive field, not a bug.

      In patch mode: every field is first sorted to ascending lat/lon (row 0 =
      south); each coarse input cell is the AREA MEAN of the source pixels
      inside it; the fine target/static grid is the cell-centered
      fine_shape grid at coarse_resolution_deg/upsample_factor spacing,
      centered in the patch (see __init__ for why); and with
      `patch.random_offset: true` (training configs only) the tiling is
      shifted by a random offset on every draw.
    """

    def __init__(self, config, split="train"):
        self.config = config
        self.data_root = os.path.expanduser(config["data_root"])
        self.region = resolve_region(config.get("region"))
        self.inputs_spec = config["inputs"]
        self.target_spec = config["target"]
        self.additional_data = config.get("additional_data", [])
        self.additional_data_paths = config.get("additional_data_paths", {})
        if not self.additional_data:
            raise ValueError(
                "config['additional_data'] must have at least one entry -- "
                "it provides the static high-resolution context that fixes "
                "the model's OUTPUT RESOLUTION."
            )
        for name in self.additional_data:
            if name not in COMPUTED_FEATURES and name not in self.additional_data_paths:
                raise ValueError(
                    f"additional_data entry '{name}' is not a registered "
                    f"computed feature ({list(COMPUTED_FEATURES.keys())}) "
                    f"and has no path in additional_data_paths."
                )

        self.patch = config.get("patch")
        self._n_lat_patches = self._n_lon_patches = 1
        self._patch_extent_lat_deg = self._patch_extent_lon_deg = None
        if self.patch is not None:
            self.coarse_shape = tuple(self.patch["coarse_shape"])
            self.fine_shape = tuple(self.patch["fine_shape"])
            self.coarse_resolution_deg = self.patch["coarse_resolution_deg"]
            self._patch_extent_lat_deg = self.coarse_shape[0] * self.coarse_resolution_deg
            self._patch_extent_lon_deg = self.coarse_shape[1] * self.coarse_resolution_deg
            self._n_lat_patches = max(1, int(
                (self.region["lat_max"] - self.region["lat_min"]) // self._patch_extent_lat_deg))
            self._n_lon_patches = max(1, int(
                (self.region["lon_max"] - self.region["lon_min"]) // self._patch_extent_lon_deg))
            # Fine grid = the footprint the generators actually produce: the
            # coarse grid upsampled by `upsample_factor` (PixelShuffle 4x4 = 16)
            # and center-cropped to fine_shape. For 9 -> 144 -> 128 that is the
            # inner 12 deg of a 13.5 deg patch, inset by half a coarse cell, at
            # 1.5/16 = 0.09375 deg -- so output pixel m and target pixel m sit at
            # the same lat/lon. (Spanning the full patch, as before, stretched the
            # target 1.125x relative to what a convolution can map.)
            self.upsample_factor = self.patch.get("upsample_factor", 16)
            fine_res = self.coarse_resolution_deg / self.upsample_factor
            self._fine_inset_lat = (self._patch_extent_lat_deg - self.fine_shape[0] * fine_res) / 2
            self._fine_inset_lon = (self._patch_extent_lon_deg - self.fine_shape[1] * fine_res) / 2
            if self._fine_inset_lat < 0 or self._fine_inset_lon < 0:
                raise ValueError(
                    f"fine_shape {self.fine_shape} at {fine_res:.4f} deg/pixel is wider than the "
                    f"coarse patch ({self._patch_extent_lat_deg} x {self._patch_extent_lon_deg} deg) -- "
                    f"check coarse_shape/fine_shape/upsample_factor.")
            # Training-only augmentation: shift the whole tiling by a random
            # offset (within the slack the region leaves) on every draw, so the
            # model sees continuously varying patch positions and the strips a
            # fixed tiling never reaches. Val/test leave this off (deterministic).
            self.random_offset = bool(self.patch.get("random_offset", False))
            self._slack_lat = max(0.0, (self.region["lat_max"] - self.region["lat_min"])
                                  - self._n_lat_patches * self._patch_extent_lat_deg)
            self._slack_lon = max(0.0, (self.region["lon_max"] - self.region["lon_min"])
                                  - self._n_lon_patches * self._patch_extent_lon_deg)

        self.start_date = config.get("start_date")
        self.end_date = config.get("end_date")
        for label, value in (("start_date", self.start_date), ("end_date", self.end_date)):
            if value is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
                raise ValueError(
                    f"config['{label}'] = {value!r} is not in 'YYYY-MM-DD' format."
                )

        self._file_index = {}
        self._static_cache = {}
        for spec in self.inputs_spec + [self.target_spec]:
            self._index_variable(spec)

        probe_name = self.inputs_spec[0]["name"]
        keys = [k for k in self._file_index if k[0] == probe_name]
        base_samples = sorted({(k[1], k[2], k[3]) for k in keys})

        if not base_samples:
            raise FileNotFoundError(
                f"No samples discovered for '{probe_name}' under "
                f"{os.path.join(self.data_root, self.inputs_spec[0]['path'])}."
            )

        if self.start_date is not None or self.end_date is not None:
            n_before = len(base_samples)
            base_samples = [
                s for s in base_samples
                if (self.start_date is None or s[0] >= self.start_date)
                and (self.end_date is None or s[0] <= self.end_date)
            ]
            if not base_samples:
                discovered_dates = sorted({d for d, _, _ in
                                            sorted({(k[1], k[2], k[3]) for k in keys})})
                raise ValueError(
                    f"start_date/end_date filter [{self.start_date}, {self.end_date}] "
                    f"removed all {n_before} discovered samples. Discovered dates range "
                    f"from {discovered_dates[0]} to {discovered_dates[-1]}."
                )
            print(f"[ConfigurableDownscalingDataset] Period filter [{self.start_date or '-inf'}, "
                  f"{self.end_date or '+inf'}]: {n_before} -> {len(base_samples)} samples.")

        self.samples = [
            (date_str, lead_hours, member, patch_i, patch_j)
            for (date_str, lead_hours, member) in base_samples
            for patch_i in range(self._n_lat_patches)
            for patch_j in range(self._n_lon_patches)
        ]

    def _index_variable(self, spec):
        var_dir = os.path.join(self.data_root, spec["path"])
        matches = glob.glob(os.path.join(var_dir, "**", "*.nc"), recursive=True)
        for path in matches:
            parsed = _parse_path(path)
            if parsed is None:
                continue
            date_str, lead_hours, member, level = parsed
            self._file_index[(spec["name"], date_str, lead_hours, member, level)] = path

    def _resolve_path(self, var_name, date_str, lead_hours, member, level):
        key = (var_name, date_str, lead_hours, member, level)
        if key in self._file_index:
            return self._file_index[key]
        fallback_key = (var_name, date_str, lead_hours, None, level)
        if fallback_key in self._file_index:
            return self._file_index[fallback_key]
        raise KeyError(
            f"No file found for variable='{var_name}', date={date_str}, "
            f"lead_hours={lead_hours}, member={member}, level={level}"
        )

    def _patch_region(self, patch_i, patch_j, offset_lat=0.0, offset_lon=0.0):
        """Bounds of the COARSE patch (the 9x9-cell footprint)."""
        if self.patch is None:
            return self.region
        return _patch_bounds(self.region, self._patch_extent_lat_deg, self._patch_extent_lon_deg,
                              patch_i, patch_j, offset_lat, offset_lon)

    def _fine_points(self, region):
        """Cell-center lat/lon of the fine (target/static) grid inside a coarse patch."""
        lat = _cell_centers(region["lat_min"] + self._fine_inset_lat,
                            region["lat_max"] - self._fine_inset_lat, self.fine_shape[0])
        lon = _cell_centers(region["lon_min"] + self._fine_inset_lon,
                            region["lon_max"] - self._fine_inset_lon, self.fine_shape[1])
        return lat, lon

    def _open_standardized(self, path, daily_agg="mean"):
        if path in self._static_cache:
            return self._static_cache[path]
        with xr.open_dataset(path) as ds:
            da = _standardize_dims(ds[list(ds.data_vars)[0]], daily_agg=daily_agg).load()
        return _to_ascending(da)

    def _load_cropped(self, path, region, resolution_deg=None, grid=None, daily_agg="mean"):
        """grid: 'coarse' / 'fine' in patch mode, None for the legacy whole-region mode."""
        da_full = self._open_standardized(path, daily_agg=daily_agg)
        if grid == "coarse":
            return _area_mean_to_cells(da_full, region, self.coarse_shape)
        if grid == "fine":
            return _interp_to_points(da_full, *self._fine_points(region))
        if resolution_deg is not None:
            return _resample_to_resolution(da_full, region, resolution_deg)
        return _crop_region(da_full, region)

    def channel_index(self, name):
        """Index of input variable `name` in dynamic_input (levels expand to several channels)."""
        idx = 0
        for spec in self.inputs_spec:
            if spec["name"] == name:
                return idx
            idx += len(spec.get("levels", [None]))
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        date_str, lead_hours, member, patch_i, patch_j = self.samples[idx]
        offset_lat = offset_lon = 0.0
        if self.patch is not None and self.random_offset:
            # torch RNG (not numpy): DataLoader reseeds it per worker AND per epoch.
            offset_lat = float(torch.rand(())) * self._slack_lat
            offset_lon = float(torch.rand(())) * self._slack_lon
        region = self._patch_region(patch_i, patch_j, offset_lat, offset_lon)
        coarse_grid = "coarse" if self.patch is not None else None
        fine_grid = "fine" if self.patch is not None else None

        channels = []
        for spec in self.inputs_spec:
            levels = spec.get("levels", [None])
            for level in levels:
                path = self._resolve_path(spec["name"], date_str, lead_hours, member, level)
                da = self._load_cropped(path, region, spec.get("resolution_deg"), coarse_grid,
                                         daily_agg=spec.get("daily_aggregation", "mean"))
                arr = da.values
                scale = spec.get("scale")
                if scale is not None:
                    arr = arr * scale
                arr = normalize(arr, spec["normalisation"])
                channels.append(arr)
        dynamic_tensor = torch.from_numpy(np.stack(channels, axis=0)).float()

        target_path = self._resolve_path(self.target_spec["name"], date_str, lead_hours, member, None)
        target_da = self._load_cropped(target_path, region, self.target_spec.get("resolution_deg"), fine_grid)
        target_arr = target_da.values
        target_scale = self.target_spec.get("scale")
        if target_scale is not None:
            target_arr = target_arr * target_scale
        target_arr = normalize(target_arr, self.target_spec["normalisation"])
        target_tensor = torch.from_numpy(target_arr).float().unsqueeze(0)

        valid_time = np.datetime64(date_str) + np.timedelta64(lead_hours, "h")
        ctx = {
            "valid_time": valid_time,
            "shape": target_da.shape,
            "lat": target_da["latitude"].values,
            "lon": target_da["longitude"].values,
        }
        additional_channels = []
        for name in self.additional_data:
            if name in COMPUTED_FEATURES:
                additional_channels.append(COMPUTED_FEATURES[name](ctx))
            else:
                entry = self.additional_data_paths[name]
                if isinstance(entry, dict):
                    path = os.path.join(self.data_root, entry["path"])
                    resolution_deg = entry.get("resolution_deg")
                    norm_config = entry.get("normalisation")
                else:
                    path = os.path.join(self.data_root, entry)
                    resolution_deg = None
                    norm_config = None
                if path not in self._static_cache:   # static: read the file once, not per sample
                    self._static_cache[path] = self._open_standardized(path)
                da = self._load_cropped(path, region, resolution_deg, fine_grid)
                arr = da.values
                if norm_config is not None:
                    arr = normalize(arr, norm_config)
                additional_channels.append(arr[np.newaxis, ...])
        static_tensor = torch.from_numpy(np.concatenate(additional_channels, axis=0)).float()

        return {
            "dynamic_input": dynamic_tensor,
            "static_input": static_tensor,
            "target": target_tensor,
            "lat": torch.from_numpy(ctx["lat"].copy()).float(),
            "lon": torch.from_numpy(ctx["lon"].copy()).float(),
            "meta": {"date": date_str, "lead_hours": lead_hours,
                     "member": member if member is not None else -1,
                     "patch": (patch_i, patch_j) if self.patch is not None else None,
                     "patch_bounds": (region["lat_min"], region["lat_max"], region["lon_min"], region["lon_max"])},
        }
