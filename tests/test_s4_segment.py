import numpy as np
import pytest

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s4_segment import detect_change_points


def test_finds_a_step_change():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 0.1, 200), rng.normal(1, 0.1, 200)]
    segment = detect_change_points(x, FatigueConfig())
    assert segment.max() == 1
    assert abs(np.argmax(segment == 1) - 200) <= 5


def test_stationary_signal_is_one_segment():
    segment = detect_change_points(np.random.default_rng(0).normal(0, 0.1, 400), FatigueConfig())
    assert segment.max() == 0


def test_too_few_windows_is_a_clear_error():
    with pytest.raises(ValueError, match="valid windows"):
        detect_change_points(np.zeros(5), FatigueConfig())
