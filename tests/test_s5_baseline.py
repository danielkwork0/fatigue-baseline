import numpy as np

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s5_baseline import personalized_z, robust_baseline, select_alert_segments


def test_picks_lowest_segments_until_coverage():
    log_index = np.r_[np.full(10, 2.0), np.full(10, 0.0), np.full(80, 1.0)]
    segment = np.repeat([0, 1, 2], [10, 10, 80])
    chosen = select_alert_segments(log_index, segment, FatigueConfig(baseline_percentile=20))
    assert chosen.sum() == 90 and not chosen[:10].any()


def test_robust_z():
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    med, mad = robust_baseline(values, np.ones(5, bool))
    assert (med, mad) == (2.0, 1.0)
    assert personalized_z(np.array([2.0]), med, mad)[0] == 0
