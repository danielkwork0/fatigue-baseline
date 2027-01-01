import numpy as np

from fateeg.params import FatigueParams
from fateeg.steps.s7_validate import independent_windows, slope_sanity_check


def test_flatter_baseline_passes():
    exponent = np.r_[np.full(20, 1.0), np.full(80, 2.0)] + np.random.default_rng(0).normal(0, 0.05, 100)
    is_baseline = np.arange(100) < 20
    assert slope_sanity_check(exponent, is_baseline, FatigueParams())["slope_check_passed"]
    assert not slope_sanity_check(exponent, ~is_baseline, FatigueParams())["slope_check_passed"]


def test_whole_session_baseline_has_no_check():
    assert slope_sanity_check(np.ones(10), np.ones(10, bool), FatigueParams())["slope_check_passed"] is None


def test_only_non_overlapping_windows_are_tested():
    assert independent_windows(6, FatigueParams()).tolist() == [True, False, True, False, True, False]
    assert independent_windows(3, FatigueParams(step_s=10.0)).all()
