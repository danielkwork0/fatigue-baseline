import mne
import numpy as np
import pytest

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s2_spectra import aperiodic_exponent, make_windows, window_psd
from fatigue_baseline.simulate import simulate_session


def test_window_grid_and_annotation_drops():
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    raw.set_annotations(mne.Annotations([30], [5], ["BAD_movement"]))
    epochs, centers, ptp = make_windows(raw, FatigueConfig())
    assert np.allclose(np.diff(centers), 5) and centers[0] == 5
    assert np.isnan(ptp).sum() == len(centers) - len(epochs) > 0


def test_psd_resolution_and_exponent_recovery():
    cfg = FatigueConfig()
    raw = simulate_session(duration_min=2, onset_min=None, seed=1)
    epochs, _, _ = make_windows(raw, cfg)
    freqs, psd = window_psd(epochs, cfg)
    assert freqs[1] - freqs[0] == 0.5 and psd.shape == (len(epochs), len(freqs))
    assert np.median(aperiodic_exponent(freqs, psd, cfg)) == pytest.approx(np.median(aperiodic_exponent(freqs, psd * 7, cfg)))
