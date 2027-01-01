import warnings

import mne
import numpy as np
import pytest

from fateeg.export.mne import add_fatigue_metadata
from fateeg.main import estimate_personal_fatigue
from fateeg.params import FatigueParams
from fateeg.simulate import simulate_session

ONSET_TOLERANCE_S = 90

warnings.filterwarnings("ignore", category=RuntimeWarning)


@pytest.fixture(scope="module")
def late_fatigue():
    raw = simulate_session(warmup_min=0, onset_min=30, seed=1)
    return raw, *estimate_personal_fatigue(raw)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_detects_onset(seed):
    _, profile, _ = estimate_personal_fatigue(simulate_session(warmup_min=0, onset_min=30, seed=seed))
    assert abs(profile["fatigue_onset_s"] - 30 * 60) < ONSET_TOLERANCE_S
    assert profile["slope_check_passed"]


def test_warmup_is_not_baseline():
    _, profile, annotations = estimate_personal_fatigue(simulate_session(warmup_min=10, onset_min=35, seed=1))
    assert abs(profile["warmup_end_s"] - 10 * 60) < ONSET_TOLERANCE_S
    assert abs(profile["fatigue_onset_s"] - 35 * 60) < ONSET_TOLERANCE_S
    assert set(annotations.description) == {"BAD_warmup", "BAD_fatigue"}


def test_no_fatigue_flags_nothing():
    _, profile, annotations = estimate_personal_fatigue(simulate_session(onset_min=None, seed=1))
    assert profile["fatigue_onset_s"] is None
    assert len(annotations) == 0


def test_scale_invariant(late_fatigue):
    raw, trajectory, _, _ = late_fatigue
    scaled = raw.copy()
    scaled._data *= 0.3
    scaled_trajectory, _, _ = estimate_personal_fatigue(scaled)
    np.testing.assert_allclose(trajectory["personalized_z_score"], scaled_trajectory["personalized_z_score"], atol=1e-6)


def test_trajectory_columns(late_fatigue):
    _, trajectory, _, _ = late_fatigue
    assert {"time_s", "raw_fatigue_index", "personalized_z_score", "is_fatigued"} <= set(trajectory.columns)
    assert trajectory["time_s"].is_monotonic_increasing


def test_annotations_reject_trials(late_fatigue):
    raw, trajectory, _, annotations = late_fatigue
    raw = raw.copy().set_annotations(annotations)
    events = mne.make_fixed_length_events(raw, duration=2.0)
    all_epochs = mne.Epochs(raw, events, tmin=0, tmax=1.0, baseline=None, reject_by_annotation=False, preload=True, verbose=False)
    kept = mne.Epochs(raw, events, tmin=0, tmax=1.0, baseline=None, reject_by_annotation=True, preload=True, verbose=False)
    assert 0 < len(kept) < len(all_epochs)
    assert (kept.events[:, 0] / raw.info["sfreq"]).max() < 31 * 60


def test_annotations_respect_meas_date_and_first_samp(late_fatigue):
    raw = late_fatigue[0]
    cropped = raw.copy().crop(tmin=60)
    cropped.set_meas_date(1_700_000_000)
    _, profile, annotations = estimate_personal_fatigue(cropped)
    cropped.set_annotations(annotations)
    onset_rel = cropped.annotations.onset[0] - cropped.first_time
    assert onset_rel == pytest.approx(profile["fatigue_onset_s"], abs=1e-6)


def test_metadata_injection(late_fatigue):
    raw, trajectory, _, _ = late_fatigue
    events = mne.make_fixed_length_events(raw, duration=2.0)
    epochs = mne.Epochs(raw, events, tmin=0, tmax=1.0, baseline=None, preload=True, verbose=False)
    epochs = add_fatigue_metadata(epochs, trajectory, raw)
    assert {"fatigue_z", "fatigue_state", "is_fatigued"} <= set(epochs.metadata.columns)
    assert len(epochs["not is_fatigued"]) < len(epochs)
    early, late = epochs.metadata["fatigue_z"].iloc[:100].mean(), epochs.metadata["fatigue_z"].iloc[-100:].mean()
    assert late > early


def test_recovery_splits_into_episodes():
    raw = simulate_session(warmup_min=0, onset_min=38, episodes=[(15, 22)], seed=4)
    _, profile, annotations = estimate_personal_fatigue(raw)
    (s1, e1), (s2, _) = profile["fatigue_episodes_s"]
    assert abs(s1 - 15 * 60) < ONSET_TOLERANCE_S and abs(e1 - 22 * 60) < ONSET_TOLERANCE_S
    assert abs(s2 - 38 * 60) < ONSET_TOLERANCE_S
    assert list(annotations.description) == ["BAD_fatigue", "BAD_fatigue"]


def test_transient_dip_recovers():
    _, profile, _ = estimate_personal_fatigue(simulate_session(onset_min=None, episodes=[(20, 27)], seed=8))
    assert profile["n_fatigue_episodes"] == 1
    assert profile["recovered"]


@pytest.mark.parametrize("alpha_freq", [8.0, 12.5])
def test_bands_follow_individual_alpha(alpha_freq):
    raw = simulate_session(onset_min=30, seed=1, alpha_freq=alpha_freq)
    _, profile, _ = estimate_personal_fatigue(raw)
    assert profile["individual_alpha_frequency_hz"] == pytest.approx(alpha_freq, abs=0.5)
    lo, hi = profile["bands"]["alpha"]
    assert lo < alpha_freq < hi
    assert abs(profile["fatigue_onset_s"] - 30 * 60) < ONSET_TOLERANCE_S


def test_fixed_bands_when_disabled():
    _, profile, _ = estimate_personal_fatigue(simulate_session(onset_min=30, seed=1), FatigueParams(individual_alpha=False))
    assert profile["individual_alpha_frequency_hz"] is None
    assert profile["bands"]["alpha"] == [8.0, 12.0]
