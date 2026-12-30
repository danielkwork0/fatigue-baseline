import json
import warnings

import mne
import mne_bids
import pandas as pd

EEG_EXTENSIONS = [".vhdr", ".edf", ".bdf", ".set", ".fif", ".cnt", ".mff"]
# EEGReference values that mean the online/recording reference was kept, i.e. no re-reference was applied.
ONLINE_REFERENCES = {"", "n/a", "cms", "cms/drl"}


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
        raw = mne_bids.read_raw_bids(bids_path, verbose=False)
    _apply_sidecar_filters(raw, bids_path)
    return raw


def _apply_sidecar_filters(raw, bids_path):
    # Raw files don't carry MNE's filter/reference bookkeeping; BIDS keeps it in channels.tsv and eeg.json.
    channels = bids_path.copy().update(suffix="channels", extension=".tsv").fpath
    if channels.exists():
        table = pd.read_csv(channels, sep="\t", na_values="n/a")
        eeg = table[table["type"].str.upper() == "EEG"]
        with raw.info._unlock():
            if "low_cutoff" in eeg and eeg["low_cutoff"].notna().any():
                raw.info["highpass"] = float(eeg["low_cutoff"].min())
            if "high_cutoff" in eeg and eeg["high_cutoff"].notna().any():
                raw.info["lowpass"] = float(eeg["high_cutoff"].max())
    sidecar = bids_path.copy().update(suffix="eeg", extension=".json").fpath
    if sidecar.exists():
        reference = str(json.loads(sidecar.read_text()).get("EEGReference", "")).strip().lower()
        if reference not in ONLINE_REFERENCES:
            with raw.info._unlock():
                raw.info["custom_ref_applied"] = mne.io.constants.FIFF.FIFFV_MNE_CUSTOM_REF_ON


def recording_id(bids_path):
    return "_".join([f"sub-{bids_path.subject}", *(f"{k}-{v}" for k, v in entities(bids_path).items())])


def entities(bids_path):
    return {k: v for k, v in (("ses", bids_path.session), ("task", bids_path.task), ("acq", bids_path.acquisition), ("run", bids_path.run)) if v is not None}
