import mne
import numpy as np

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s1_preprocess import preprocess
from fatigue_baseline.simulate import simulate_session


def test_picks_good_roi_channels_and_resamples():
    raw = simulate_session(duration_min=2, sfreq=500, onset_min=None, seed=1)
    raw.info["bads"] = ["Pz"]
    clean = preprocess(raw, FatigueConfig())
    assert set(clean.ch_names) == {"P3", "P4", "O1", "Oz", "O2"}
    assert clean.info["sfreq"] == 250


def test_falls_back_to_all_eeg_without_roi():
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    clean = preprocess(raw, FatigueConfig(roi=("X1",)))
    assert clean.ch_names == raw.ch_names


def test_eog_regression_removes_eye_signal():
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    rng = np.random.default_rng(0)
    eog = rng.standard_normal(raw.n_times).cumsum() * 1e-6
    eog -= np.convolve(eog, np.ones(250) / 250, mode="same")
    data = np.vstack([raw.get_data() + 0.5 * eog, eog * 4])
    info = mne.create_info(raw.ch_names + ["VEOG"], raw.info["sfreq"], ["eeg"] * len(raw.ch_names) + ["eog"])
    with_eog = mne.io.RawArray(data, info, verbose=False)
    cfg = FatigueConfig()
    clean, baseline = preprocess(with_eog, cfg), preprocess(raw, cfg)
    assert np.abs(clean.get_data() - baseline.get_data()).mean() < 0.2 * np.abs(0.5 * eog).mean()
