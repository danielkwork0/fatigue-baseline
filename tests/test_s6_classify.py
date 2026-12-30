import numpy as np

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s6_classify import classify_segments, fatigue_episodes


def test_warmup_only_before_first_alert_segment():
    z = np.repeat([5.0, 0.0, 5.0, 0.0, 5.0], 10)
    segment = np.repeat(np.arange(5), 10)
    state = classify_segments(z, segment, FatigueConfig())
    assert [state[i * 10] for i in range(5)] == ["warmup", "alert", "fatigued", "alert", "fatigued"]


def test_episodes_split_on_recovery_and_run_to_end():
    times = np.arange(6) * 5.0 + 5
    state = ["alert", "fatigued", "alert", "fatigued", "fatigued", "fatigued"]
    assert fatigue_episodes(times, state, 5.0, 40.0) == [(7.5, 12.5), (17.5, 40.0)]
