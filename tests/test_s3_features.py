import numpy as np
import pytest

from fatigue_baseline import FatigueConfig
from fatigue_baseline.steps.s3_features import band_power, fatigue_index, individual_bands


def test_band_power_of_flat_spectrum_is_width():
    freqs = np.arange(0, 40.5, 0.5)
    assert band_power(freqs, np.ones((1, len(freqs))), (8, 13))[0] == pytest.approx(4.5)


def test_individual_bands_around_iaf():
    bands = individual_bands(10.0, FatigueConfig())
    assert bands == {"theta": (4.0, 8.0), "alpha": (8.0, 12.0), "beta": (12.0, 30.0)}


def test_fatigue_index():
    assert fatigue_index({"theta": 1.0, "alpha": 3.0, "beta": 2.0}) == 2.0
