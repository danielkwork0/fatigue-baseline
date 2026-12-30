import warnings

import mne_bids

EEG_EXTENSIONS = [".vhdr", ".edf", ".bdf", ".set", ".fif", ".cnt", ".mff"]


def find_recordings(root, subjects=None, sessions=None, tasks=None):
    paths = mne_bids.find_matching_paths(
        root, subjects=subjects, sessions=sessions, tasks=tasks,
        datatypes="eeg", suffixes="eeg", extensions=EEG_EXTENSIONS,
    )
    # Split FIF recordings are read through their first part, which pulls in the rest.
    return sorted((p for p in paths if p.split in (None, "01")), key=str)


def read_recording(bids_path):
    # Sidecar notices (no events.tsv, EOG without positions) are routine for continuous EEG and drown the progress output.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return mne_bids.read_raw_bids(bids_path, verbose=False)


def recording_id(bids_path):
    return "_".join([f"sub-{bids_path.subject}", *(f"{k}-{v}" for k, v in entities(bids_path).items())])


def entities(bids_path):
    return {k: v for k, v in (("ses", bids_path.session), ("task", bids_path.task), ("acq", bids_path.acquisition), ("run", bids_path.run)) if v is not None}
