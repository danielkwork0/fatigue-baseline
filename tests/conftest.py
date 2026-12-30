import pytest

from fateeg.simulate import simulate_session

MEAS_DATE = 1_700_000_000
SUBJECTS = {"01": {"onset_min": 12, "seed": 1}, "02": {"onset_min": None, "seed": 2}}


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    for subject, kwargs in SUBJECTS.items():
        raw = simulate_session(duration_min=20, **kwargs)
        raw.set_meas_date(MEAS_DATE)
        (root / f"sub-{subject}").mkdir()
        raw.save(root / f"sub-{subject}" / f"sub-{subject}_task-sart_eeg.fif", verbose=False)
    return root
