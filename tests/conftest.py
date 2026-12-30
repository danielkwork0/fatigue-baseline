import mne_bids
import pytest

from fatigue_baseline.simulate import simulate_session, write_bids

MEAS_DATE = 1_700_000_000
BIDS_SUBJECTS = {"01": {"onset_min": 12, "seed": 1}, "02": {"onset_min": None, "seed": 2}}


@pytest.fixture(scope="session")
def bids_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("bids")
    for subject, kwargs in BIDS_SUBJECTS.items():
        raw = simulate_session(duration_min=20, **kwargs)
        raw.set_meas_date(MEAS_DATE)
        bids_path = mne_bids.BIDSPath(subject=subject, task="sart", root=root, datatype="eeg")
        write_bids(raw, bids_path)
    return root
