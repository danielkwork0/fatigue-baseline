import mne
import numpy as np
import pandas as pd

from ..steps.s6_classify import FATIGUED, WARMUP

STATE_TO_DESCRIPTION = {FATIGUED: "BAD_fatigue", WARMUP: "BAD_warmup"}


def make_annotations(trajectory, raw, cfg):
    onsets, durations, descriptions = [], [], []
    runs = trajectory["fatigue_state"].ne(trajectory["fatigue_state"].shift()).cumsum()
    for _, run in trajectory.groupby(runs):
        description = STATE_TO_DESCRIPTION.get(run["fatigue_state"].iloc[0])
        if description is None:
            continue
        # Interior runs split the overlap at step midpoints; edge runs extend to the recording bounds.
        first, last = run.index[0] == trajectory.index[0], run.index[-1] == trajectory.index[-1]
        start = 0.0 if first else run["time_s"].iloc[0] - cfg.step_s / 2
        end = raw.times[-1] if last else run["time_s"].iloc[-1] + cfg.step_s / 2
        onsets.append(start)
        durations.append(end - start)
        descriptions.append(description)
    # Annotations with orig_time are anchored to meas_date, i.e. to sample 0 rather than first_samp.
    offset = raw.first_time if raw.info["meas_date"] is not None else 0.0
    return mne.Annotations(np.array(onsets) + offset, durations, descriptions, orig_time=raw.info["meas_date"])


def add_fatigue_metadata(epochs, trajectory, raw):
    valid = trajectory[trajectory["valid"]]
    event_t = (epochs.events[:, 0] - raw.first_samp) / raw.info["sfreq"]
    nearest = np.abs(valid["time_s"].to_numpy()[None, :] - event_t[:, None]).argmin(axis=1)
    metadata = epochs.metadata.copy() if epochs.metadata is not None else pd.DataFrame(index=range(len(epochs)))
    metadata["fatigue_z"] = np.interp(event_t, valid["time_s"], valid["smoothed_z"])
    metadata["fatigue_state"] = valid["fatigue_state"].to_numpy()[nearest]
    metadata["is_fatigued"] = valid["is_fatigued"].to_numpy()[nearest]
    epochs.metadata = metadata
    return epochs
