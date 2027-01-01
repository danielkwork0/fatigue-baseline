import numpy as np
import ruptures as rpt

from ..params import MAD_TO_SD


def detect_change_points(x, cfg):
    sigma = MAD_TO_SD * np.median(np.abs(np.diff(x))) / np.sqrt(2)
    min_size = max(2, int(cfg.min_segment_s / cfg.step_s))
    if len(x) < min_size:
        raise ValueError(f"only {len(x)} valid windows, need at least {min_size} ({cfg.min_segment_s:g} s); "
                         f"check reject_ptp_v (--reject-uv) or min_segment_s")
    algo = rpt.Pelt(model="l2", min_size=min_size).fit(x.reshape(-1, 1))
    breakpoints = algo.predict(pen=cfg.penalty_scale * np.log(len(x)) * sigma**2)
    segment = np.zeros(len(x), dtype=int)
    for i, (a, b) in enumerate(zip([0, *breakpoints[:-1]], breakpoints)):
        segment[a:b] = i
    return segment
