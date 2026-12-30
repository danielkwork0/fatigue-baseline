import sys
from pathlib import Path

import mne_bids
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from simulate import simulate_session  # noqa: E402

MEAS_DATE = 1_700_000_000
BIDS_SUBJECTS = {"01": {"onset_min": 12, "seed": 1}, "02": {"onset_min": None, "seed": 2}}


@pytest.fixture(scope="session")
def bids_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("bids")
    for subject, kwargs in BIDS_SUBJECTS.items():
        raw = simulate_session(duration_min=20, **kwargs)
        raw.set_meas_date(MEAS_DATE)
        bids_path = mne_bids.BIDSPath(subject=subject, task="sart", root=root, datatype="eeg")
        mne_bids.write_raw_bids(raw, bids_path, format="BrainVision", allow_preload=True, overwrite=True, verbose=False)
    return root
