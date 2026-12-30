import numpy as np

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s7_validate import slope_sanity_check


def test_flatter_baseline_passes():
    exponent = np.r_[np.full(20, 1.0), np.full(80, 2.0)] + np.random.default_rng(0).normal(0, 0.05, 100)
    is_baseline = np.arange(100) < 20
    assert slope_sanity_check(exponent, is_baseline, FatigueConfig())["slope_check_passed"]
    assert not slope_sanity_check(exponent, ~is_baseline, FatigueConfig())["slope_check_passed"]


def test_whole_session_baseline_has_no_check():
    assert slope_sanity_check(np.ones(10), np.ones(10, bool), FatigueConfig())["slope_check_passed"] is None
