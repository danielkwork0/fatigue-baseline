import numpy as np
from scipy.stats import median_abs_deviation

from ..params import MAD_TO_SD


def select_alert_segments(log_index, segment, cfg):
    # Pick whole stationary segments rather than the lowest-ranked windows: the bottom tail of a
    # single distribution has a truncated MAD, which inflates z and flags fatigue-free sessions.
    seg_ids = np.unique(segment)
    medians = np.array([np.median(log_index[segment == s]) for s in seg_ids])
    target = cfg.baseline_percentile / 100 * len(log_index)
    chosen, covered = [], 0
    for s in seg_ids[np.argsort(medians)]:
        chosen.append(s)
        covered += (segment == s).sum()
        if covered >= target:
            break
    return np.isin(segment, chosen)


def robust_baseline(log_index, is_baseline):
    values = log_index[is_baseline]
    return float(np.median(values)), float(median_abs_deviation(values))


def personalized_z(log_index, median, mad):
    return (log_index - median) / (MAD_TO_SD * mad)
