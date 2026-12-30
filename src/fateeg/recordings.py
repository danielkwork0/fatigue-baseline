import re
from pathlib import Path

import mne

SUBJECT = "{subject}"
# Data files only, so a loose pattern doesn't also pick up .fdt / .vmrk / .eeg companions.
EEG_EXTENSIONS = {".vhdr", ".edf", ".bdf", ".set", ".fif", ".cnt", ".mff"}


def _pattern(basename):
    if basename.count(SUBJECT) != 1:
        raise ValueError(f"basename must contain {SUBJECT} exactly once, e.g. '{SUBJECT}_task-sart.set'; got {basename!r}")
    head, tail = basename.split(SUBJECT)
    glob = lambda part: ".*".join(map(re.escape, part.split("*")))
    return re.compile(f"{glob(head)}(?P<subject>.+?){glob(tail)}")


def find_recordings(root, basename, subjects=None):
    pattern = _pattern(basename)
    found = []
    for path in sorted(Path(root).rglob("*")):
        match = pattern.fullmatch(path.name)
        if path.is_file() and path.suffix.lower() in EEG_EXTENSIONS and match and (subjects is None or match["subject"] in map(str, subjects)):
            found.append((path, match["subject"]))
    return found


def read_recording(path):
    return mne.io.read_raw(path, verbose=False)
