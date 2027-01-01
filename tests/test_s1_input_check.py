import warnings

import mne
import numpy as np
import pytest

from fateeg.params import FatigueParams
from fateeg.simulate import simulate_session
from fateeg.steps.s1_input_check import check_input


def _check(raw, cfg=None):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        roi, problems = check_input(raw, cfg or FatigueParams(warn_duration_below_s=0))
    assert [str(w.message) for w in caught] == problems
    return roi, problems


def _unclean(raw):
    with raw.info._unlock():
        raw.info["highpass"], raw.info["lowpass"] = 0.0, raw.info["sfreq"] / 2
        raw.info["custom_ref_applied"] = mne.io.constants.FIFF.FIFFV_MNE_CUSTOM_REF_OFF
    return raw


def test_clean_input_passes_silently_and_is_not_modified():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    before = raw.get_data().copy()
    roi, problems = _check(raw)
    assert problems == []
    assert set(roi) == {"P3", "Pz", "P4", "O1", "Oz", "O2"}
    assert np.array_equal(raw.get_data(), before)


def test_good_roi_channels_only():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    raw.info["bads"] = ["Pz"]
    roi, _ = _check(raw)
    assert set(roi) == {"P3", "P4", "O1", "Oz", "O2"}


@pytest.mark.parametrize("fragment", ["highpass is 0 Hz", "lowpass is 125 Hz", "no re-reference"])
def test_warns_on_unfiltered_unreferenced_input(fragment):
    _, problems = _check(_unclean(simulate_session(duration_min=1, onset_min=None, seed=1)))
    assert any(fragment in p for p in problems)


def test_warns_on_eog_channels():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    raw.add_channels([mne.io.RawArray(np.zeros((1, raw.n_times)), mne.create_info(["VEOG"], raw.info["sfreq"], "eog"), verbose=False)],
                     force_update_info=True)
    _, problems = _check(raw)
    assert any("EOG channels present" in p for p in problems)


def test_falls_back_to_all_good_eeg_without_roi():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    raw.info["bads"] = ["Fz"]
    roi, problems = _check(raw, FatigueParams(roi=("X1",)))
    assert roi == [ch for ch in raw.ch_names if ch != "Fz"]
    assert any("none of the ROI channels" in p for p in problems)


def test_warns_on_non_finite_samples():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    raw._data[raw.ch_names.index("Oz"), 100:110] = np.nan
    _, problems = _check(raw)
    assert any("10 NaN/Inf samples in Oz" in p for p in problems)


def test_warns_on_unmarked_flat_channel():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    raw._data[raw.ch_names.index("O1")] = 0.0
    _, problems = _check(raw)
    assert any("flat channels not marked bad: O1" in p for p in problems)


def test_warns_on_clipping():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1)
    i = raw.ch_names.index("P4")
    rail = np.percentile(raw._data[i], 99)
    raw._data[i] = np.minimum(raw._data[i], rail)
    _, problems = _check(raw)
    assert any("clipping" in p and "P4" in p for p in problems)


def test_warns_on_low_sfreq_and_short_recording():
    raw = simulate_session(duration_min=1, onset_min=None, seed=1).resample(80, verbose=False)
    _, problems = _check(raw, FatigueParams(warn_duration_below_s=600))
    assert any("sampling rate is 80 Hz" in p for p in problems)
    assert any("recording is 1.0 min" in p for p in problems)
