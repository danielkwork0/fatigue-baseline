import numpy as np
from scipy.stats import mannwhitneyu


def slope_sanity_check(exponent, is_baseline, cfg):
    base = exponent[is_baseline]
    rest = exponent[~is_baseline]
    if len(rest) == 0:
        return {"baseline_exponent_median": float(np.median(base)), "rest_exponent_median": None,
                "slope_check_p": None, "slope_check_passed": None}
    # Lower aperiodic exponent (flatter 1/f) = higher cortical arousal.
    p = mannwhitneyu(base, rest, alternative="less").pvalue
    return {
        "baseline_exponent_median": float(np.median(base)),
        "rest_exponent_median": float(np.median(rest)),
        "slope_check_p": float(f"{p:.3g}"),
        "slope_check_passed": bool(p < cfg.slope_alpha),
    }
