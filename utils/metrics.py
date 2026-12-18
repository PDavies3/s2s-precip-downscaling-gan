"""Precipitation verification metrics, all computed on fields already in mm/day.

PrecipMetrics accumulates over samples and reports:
  mae / rmse                 -- per-pixel error (mm/day)
  bias / rel_bias            -- mean(pred) - mean(target) (mm/day), and / mean(target)
  mean_pred / mean_target    -- domain-mean rain (mm/day)
  corr                       -- mean per-sample spatial (pattern) correlation
  csi/pod/far@T              -- categorical scores for "rain > T mm/day"
  fss@T                      -- Fractions Skill Score (Roberts & Lean 2008) at T mm/day over a
                                `fss_window`-pixel neighbourhood: rewards rain in roughly the right
                                place without the double penalty pixel scores give for small shifts.
                                0 = no skill, 1 = perfect; > 0.5 + f/2 (f = wet fraction) is "useful".

Always compare a model against the two baselines (see `baseline_fields`):
  zero   -- predict no rain anywhere (hard to beat on MAE in dry regimes)
  era5   -- ERA5 tp bilinearly upsampled to the fine grid (what downscaling must improve on)
"""
import numpy as np
from scipy.ndimage import uniform_filter

DEFAULT_THRESHOLDS = (1.0, 10.0, 25.0)
DEFAULT_FSS_THRESHOLDS = (1.0, 10.0)
DEFAULT_FSS_WINDOW = 9   # pixels: 9 x 0.094 deg ~ 0.85 deg ~ 95 km


class PrecipMetrics:
    def __init__(self, thresholds=DEFAULT_THRESHOLDS, fss_thresholds=DEFAULT_FSS_THRESHOLDS,
                 fss_window=DEFAULT_FSS_WINDOW):
        self.thresholds = tuple(thresholds)
        self.fss_thresholds = tuple(fss_thresholds)
        self.fss_window = fss_window
        self.n_pix = 0
        self.sum_abs = self.sum_sq = self.sum_pred = self.sum_target = 0.0
        self.corrs = []
        self.cont = {t: np.zeros(3) for t in self.thresholds}          # hits, misses, false alarms
        self.fss_parts = {t: np.zeros(2) for t in self.fss_thresholds}  # sum (Pf-Po)^2, sum Pf^2+Po^2

    def update(self, pred_mm, target_mm):
        pred_mm = np.asarray(pred_mm, dtype=np.float64)
        target_mm = np.asarray(target_mm, dtype=np.float64)
        if pred_mm.ndim == 2:
            pred_mm, target_mm = pred_mm[None], target_mm[None]
        err = pred_mm - target_mm
        self.n_pix += err.size
        self.sum_abs += np.abs(err).sum()
        self.sum_sq += (err ** 2).sum()
        self.sum_pred += pred_mm.sum()
        self.sum_target += target_mm.sum()
        for p, o in zip(pred_mm, target_mm):
            if p.std() > 0 and o.std() > 0:
                self.corrs.append(float(np.corrcoef(p.ravel(), o.ravel())[0, 1]))
            for t in self.thresholds:
                pw, ow = p > t, o > t
                self.cont[t] += [np.sum(pw & ow), np.sum(~pw & ow), np.sum(pw & ~ow)]
            for t in self.fss_thresholds:
                pf = uniform_filter((p > t).astype(np.float64), self.fss_window, mode="constant")
                of = uniform_filter((o > t).astype(np.float64), self.fss_window, mode="constant")
                self.fss_parts[t] += [np.sum((pf - of) ** 2), np.sum(pf ** 2 + of ** 2)]

    def summary(self):
        n = max(self.n_pix, 1)
        mean_pred, mean_target = self.sum_pred / n, self.sum_target / n
        out = {
            "mae": self.sum_abs / n,
            "rmse": float(np.sqrt(self.sum_sq / n)),
            "bias": mean_pred - mean_target,
            "rel_bias": (mean_pred - mean_target) / max(mean_target, 1e-6),
            "mean_pred": mean_pred,
            "mean_target": mean_target,
            "corr": float(np.mean(self.corrs)) if self.corrs else float("nan"),
        }
        for t, (h, m, f) in self.cont.items():
            out[f"csi@{t:g}"] = h / max(h + m + f, 1)
            out[f"pod@{t:g}"] = h / max(h + m, 1)
            out[f"far@{t:g}"] = f / max(h + f, 1)
        for t, (num, den) in self.fss_parts.items():
            out[f"fss@{t:g}"] = 1.0 - num / den if den > 0 else float("nan")
        return {k: float(v) for k, v in out.items()}


def composite_score(model, era5_baseline):
    """Checkpoint-selection score (LOWER is better), from PrecipMetrics.summary() dicts:
        MAE relative to the ERA5 baseline + |relative bias| + (1 - FSS@1) + (1 - FSS@10)
    Balances amount (MAE, bias) and placement (FSS), so neither a smooth/dry model
    (good MAE, poor FSS) nor a wet-biased one (bad bias) wins by default."""
    fss_terms = sum(1.0 - np.nan_to_num(model.get(f"fss@{t:g}", 0.0)) for t in DEFAULT_FSS_THRESHOLDS)
    return (model["mae"] / max(era5_baseline["mae"], 1e-6) + abs(model["rel_bias"]) + fss_terms)


def format_summary(name, s):
    keys = ["mae", "bias", "rel_bias", "mean_pred", "mean_target", "corr",
            "csi@1", "csi@10", "fss@1", "fss@10"]
    return f"{name:>6s}: " + "  ".join(f"{k}={s[k]:.3f}" for k in keys if k in s)
