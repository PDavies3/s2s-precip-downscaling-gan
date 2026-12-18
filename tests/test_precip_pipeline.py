"""Regression tests for the placement/amount fixes: orientation, patch geometry,
area-mean coarse-graining, log-space -> mm conversion, losses and metrics."""
import numpy as np
import pytest
import torch
import xarray as xr

from models.common import UPSAMPLE_FACTOR, upsample_coarse
from utils.folder_dataset import ConfigurableDownscalingDataset, _area_mean_to_cells
from utils.losses import mass_conservation_loss, wet_dry_loss
from utils.metrics import PrecipMetrics
from utils.normalisation import mm_to_target, normalize, target_to_mm, target_to_mm_torch

NORM = {"type": "log1p", "stats": {"log1p_mean": 0.5858, "log1p_std": 1.0429}}


def _write(path, name, data, lat, lon):
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({name: xr.DataArray(data.astype("float32"), dims=("latitude", "longitude"),
                                   coords={"latitude": lat, "longitude": lon})}).to_netcdf(path)


@pytest.fixture
def opposite_order_root(tmp_path):
    """ERA5-style input stored N->S, IMERG-style target + static stored S->N (like the
    real archive). Both fields equal the LATITUDE itself, so any flip is detectable."""
    root = tmp_path / "arch"
    lat_n2s, lat_s2n = np.arange(26.0, 2.99, -0.25), np.arange(3.55, 24.96, 0.1)
    lon_c, lon_f = np.arange(-19.0, 17.01, 0.25), np.arange(-18.45, 16.46, 0.1)
    for d in ("2020-07-01", "2020-07-02"):
        _write(root / "era5_x" / f"x_{d}.nc", "x", np.repeat(lat_n2s[:, None], lon_c.size, 1), lat_n2s, lon_c)
        _write(root / "imerg" / f"precipitation_{d}.nc", "precipitation",
               np.repeat(lat_s2n[:, None], lon_f.size, 1), lat_s2n, lon_f)
    _write(root / "static" / "elev.nc", "elevation", np.repeat(lat_s2n[:, None], lon_f.size, 1), lat_s2n, lon_f)
    return str(root)


def _config(root, **patch):
    return {
        "data_root": root, "region": "west_africa",
        "patch": {"coarse_shape": [9, 9], "fine_shape": [128, 128], "coarse_resolution_deg": 1.5,
                  "upsample_factor": 16, **patch},
        "inputs": [{"name": "x", "path": "era5_x", "normalisation": {"type": "zscore", "stats": {"mean": 0.0, "std": 1.0}}}],
        "target": {"name": "precipitation", "path": "imerg",
                   "normalisation": {"type": "zscore", "stats": {"mean": 0.0, "std": 1.0}}},
        "additional_data": ["elev"], "additional_data_paths": {"elev": "static/elev.nc"},
    }


def test_inputs_target_and_static_share_south_to_north_orientation(opposite_order_root):
    s = ConfigurableDownscalingDataset(_config(opposite_order_root))[0]
    coarse, target, static = s["dynamic_input"][0], s["target"][0], s["static_input"][0]
    assert s["lat"][0] < s["lat"][-1]                       # row 0 = south
    assert coarse[0, 0] < coarse[-1, 0]                      # input increases northward too
    assert target[0, 0] < target[-1, 0] and static[0, 0] < static[-1, 0]
    # And they line up physically: the upsampled input matches the target's latitudes.
    up = upsample_coarse(s["dynamic_input"][None], (128, 128))[0, 0]
    assert torch.allclose(up[:, 64], target[:, 64], atol=0.3)


def test_fine_grid_is_the_inner_footprint_of_the_coarse_patch(opposite_order_root):
    s = ConfigurableDownscalingDataset(_config(opposite_order_root))[0]
    lat_min, lat_max, _, _ = s["meta"]["patch_bounds"]
    step = 1.5 / UPSAMPLE_FACTOR
    assert np.isclose(float(s["lat"][0]), lat_min + 0.75 + step / 2, atol=1e-4)
    assert np.isclose(float(s["lat"][-1]), lat_max - 0.75 - step / 2, atol=1e-4)


def test_random_offset_moves_patches_within_region(opposite_order_root):
    ds = ConfigurableDownscalingDataset(_config(opposite_order_root, random_offset=True))
    torch.manual_seed(0)
    bounds = {ds[0]["meta"]["patch_bounds"] for _ in range(5)}
    assert len(bounds) > 1
    for lat_min, lat_max, lon_min, lon_max in bounds:
        assert 4.0 <= lat_min and lat_max <= 25.0 and -18.0 <= lon_min and lon_max <= 16.0


def test_area_mean_is_a_box_average_not_a_point_sample():
    lat, lon = np.arange(0.125, 3.0, 0.25), np.arange(0.125, 3.0, 0.25)
    vals = np.zeros((lat.size, lon.size))
    vals[0, 0] = 36.0                                       # one spike in the first 1.5-deg cell
    da = xr.DataArray(vals, dims=("latitude", "longitude"), coords={"latitude": lat, "longitude": lon})
    out = _area_mean_to_cells(da, {"lat_min": 0, "lat_max": 3, "lon_min": 0, "lon_max": 3}, (2, 2))
    assert np.isclose(out.values[0, 0], 1.0)                # 36 spread over the cell's 6x6 pixels
    assert np.isclose(out.values.sum(), 1.0)


def test_target_to_mm_is_physical_mm():
    mm = np.array([0.0, 0.5, 3.0, 40.0, 200.0])
    z = normalize(mm, NORM)
    assert np.allclose(target_to_mm(z, NORM), mm, rtol=1e-5, atol=1e-5)  # exact round trip
    assert target_to_mm(np.array([-5.0]), NORM)[0] == 0.0                 # never negative
    assert target_to_mm(np.array([50.0]), NORM, max_mm=500)[0] == pytest.approx(500.0)  # no expm1 blow-up
    t = torch.tensor(z, requires_grad=True)
    out = target_to_mm_torch(t, NORM)
    assert np.allclose(out.detach().numpy(), mm, rtol=1e-4, atol=1e-4)
    out.sum().backward()
    assert torch.isfinite(t.grad).all()


def test_mm_threshold_converts_to_normalized_space():
    assert np.isclose(mm_to_target(1.0, NORM), (np.log1p(1.0) - 0.5858) / 1.0429)


def test_wet_dry_and_mass_losses_reward_correct_rain():
    target = torch.full((1, 1, 8, 8), mm_to_target(0.0, NORM))
    target[..., :4, :] = mm_to_target(20.0, NORM)
    thr = mm_to_target(1.0, NORM)
    flipped = target.flip(-2)
    assert wet_dry_loss(target, target, thr) < wet_dry_loss(flipped, target, thr)
    wet_everywhere = torch.full_like(target, mm_to_target(200.0, NORM))
    assert mass_conservation_loss(target, target, NORM, 500.0) < 1e-5
    assert mass_conservation_loss(wet_everywhere, target, NORM, 500.0) > 1.0


def test_metrics_perfect_vs_baseline():
    rng = np.random.default_rng(0)
    target = rng.gamma(0.5, 8.0, size=(2, 64, 64))
    perfect, zero = PrecipMetrics(), PrecipMetrics()
    perfect.update(target, target)
    zero.update(np.zeros_like(target), target)
    p, z = perfect.summary(), zero.summary()
    assert p["mae"] == 0 and p["fss@1"] == pytest.approx(1.0) and p["csi@10"] == pytest.approx(1.0)
    assert z["mae"] == pytest.approx(target.mean()) and z["rel_bias"] == pytest.approx(-1.0)


def test_env_default_syntax(tmp_path, monkeypatch):
    from utils.config_loader import load_config
    cfg = tmp_path / "c.yaml"
    cfg.write_text("data_root: !env ${SOME_UNSET_VAR_XYZ:-/fallback/path}\n")
    monkeypatch.delenv("SOME_UNSET_VAR_XYZ", raising=False)
    assert load_config(cfg)["data_root"] == "/fallback/path"
    monkeypatch.setenv("SOME_UNSET_VAR_XYZ", "/from/env")
    assert load_config(cfg)["data_root"] == "/from/env"


def test_relative_data_root_resolves_next_to_the_repo(monkeypatch, tmp_path):
    """Default data_root '../era5_imerg_daily' = the folder beside the repo, regardless of cwd."""
    import os
    from utils.config_loader import REPO_ROOT, load_config
    monkeypatch.delenv("DOWNSCALING_DATA_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)  # a different working directory must not matter
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "west_africa_train.yaml"))
    assert cfg["data_root"] == os.path.join(os.path.dirname(REPO_ROOT), "era5_imerg_daily")
