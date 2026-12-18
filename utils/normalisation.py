import numpy as np
import torch

# Default physical ceiling (mm/day) for a predicted daily precipitation value
# when a config's `target:` block has no `max_mm`.
DEFAULT_MAX_MM = 500.0


def zscore_transform(x, stats):
    return (x - stats["mean"]) / stats["std"]


def zscore_inverse(x, stats):
    return x * stats["std"] + stats["mean"]


def log1p_transform(x, stats):
    log_x = np.log1p(np.clip(x, a_min=0, a_max=None))
    return (log_x - stats["log1p_mean"]) / stats["log1p_std"]


def log1p_inverse(x, stats):
    # The forward transform clips at 0 before log1p, so the inverse's valid range
    # is >= 0 too: without this clip, any normalized value below the dry-pixel
    # level comes back as NEGATIVE mm (down to -1).
    log_x = x * stats["log1p_std"] + stats["log1p_mean"]
    return np.clip(np.expm1(log_x), a_min=0, a_max=None)


def minmax_transform(x, stats):
    return 2.0 * (x - stats["min"]) / (stats["max"] - stats["min"]) - 1.0


def minmax_inverse(x, stats):
    return (x + 1.0) / 2.0 * (stats["max"] - stats["min"]) + stats["min"]


_TRANSFORMS = {
    "zscore": (zscore_transform, zscore_inverse),
    "log1p": (log1p_transform, log1p_inverse),
    "minmax": (minmax_transform, minmax_inverse),
}


def normalize(x, norm_config):
    transform_fn, _ = _TRANSFORMS[norm_config["type"]]
    return transform_fn(x, norm_config["stats"])


def denormalize(x, norm_config):
    _, inverse_fn = _TRANSFORMS[norm_config["type"]]
    return inverse_fn(x, norm_config["stats"])


# ----------------------------------------------------------------------------
# Precipitation: normalized (z-scored log1p) space <-> physical mm/day.
#
# EVERY precipitation value that leaves the model -- validation metrics,
# checkpoint selection, inference NetCDF/CSV, plots -- goes through
# target_to_mm (numpy) or target_to_mm_torch (differentiable, for losses), so
# there is exactly one conversion path: clamp in normalized space at the value
# corresponding to max_mm, undo the z-score, expm1 back from log space, and
# clip at 0 mm.
# ----------------------------------------------------------------------------

def _max_z(norm_config, max_mm):
    if norm_config["type"] != "log1p":
        return None
    stats = norm_config["stats"]
    return (np.log1p(max_mm) - stats["log1p_mean"]) / stats["log1p_std"]


def target_to_mm(x, norm_config, max_mm=DEFAULT_MAX_MM):
    """Normalized model output / target (numpy or torch) -> precipitation in mm/day (numpy)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float64)
    max_z = _max_z(norm_config, max_mm)
    if max_z is not None:
        x = np.minimum(x, max_z)
    mm = denormalize(x, norm_config)
    return np.clip(mm, 0.0, max_mm).astype(np.float32)


def target_to_mm_torch(x, norm_config, max_mm=DEFAULT_MAX_MM):
    """Differentiable torch version of target_to_mm (for mm-space losses)."""
    stats = norm_config["stats"]
    if norm_config["type"] == "log1p":
        z = torch.clamp(x, max=float(_max_z(norm_config, max_mm)))
        return torch.clamp(torch.expm1(z * stats["log1p_std"] + stats["log1p_mean"]), min=0.0)
    if norm_config["type"] == "zscore":
        return torch.clamp(x * stats["std"] + stats["mean"], 0.0, max_mm)
    raise ValueError(f"Unsupported target normalisation '{norm_config['type']}'")


def mm_to_target(mm, norm_config):
    """A precipitation amount in mm/day -> its value in normalized space (e.g. rain thresholds)."""
    return float(normalize(np.asarray(mm, dtype=np.float64), norm_config))


def target_max_mm(target_spec):
    return float(target_spec.get("max_mm", DEFAULT_MAX_MM))
