import mne
import numpy as np
import pytest

from fateeg.params import FatigueParams
from fateeg.steps.s2_spectra import aperiodic_exponent, make_windows, window_psd
from fateeg.simulate import simulate_session


def test_window_grid_and_annotation_drops():
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    raw.set_annotations(mne.Annotations([30], [5], ["BAD_movement"]))
    epochs, centers, ptp = make_windows(raw, raw.ch_names, FatigueParams())
    assert np.allclose(np.diff(centers), 5) and centers[0] == 5
    assert np.isnan(ptp).sum() == len(centers) - len(epochs) > 0


def test_psd_resolution_and_exponent_recovery():
    cfg = FatigueParams()
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    epochs, _, _ = make_windows(raw, raw.ch_names, cfg)
    freqs, psd = window_psd(epochs, cfg)
    assert freqs[1] - freqs[0] == 0.5 and psd.shape == (len(epochs), len(freqs))
    assert np.median(aperiodic_exponent(freqs, psd, cfg)) == pytest.approx(np.median(aperiodic_exponent(freqs, psd * 7, cfg)))


def test_window_length_and_picks():
    cfg = FatigueParams()
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    epochs, centers, _ = make_windows(raw, ["Pz", "Oz"], cfg)
    assert epochs.ch_names == ["Pz", "Oz"]
    assert epochs.get_data().shape[-1] == int(cfg.window_s * raw.info["sfreq"])
    assert len(centers) == 11


def test_non_finite_windows_are_skipped():
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    raw._data[raw.ch_names.index("Oz"), int(32 * raw.info["sfreq"])] = np.inf
    epochs, centers, ptp = make_windows(raw, raw.ch_names, FatigueParams())
    assert np.isfinite(epochs.get_data()).all()
    assert np.isnan(ptp[np.abs(centers - 32) < 5]).all() and np.isfinite(ptp[np.abs(centers - 32) >= 5]).all()
