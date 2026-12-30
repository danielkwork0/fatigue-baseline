import numpy as np

ALERT = "alert"
WARMUP = "warmup"
FATIGUED = "fatigued"


def classify_segments(z, segment, cfg):
    ids = np.unique(segment)
    elevated = {s: np.median(z[segment == s]) > cfg.z_threshold for s in ids}
    # Warm-up is only the elevated run the session opens with; any later elevated stretch is fatigue,
    # including repeated episodes after the subject recovers.
    first_alert = next((s for s in ids if not elevated[s]), ids[-1] + 1)
    state = np.empty(len(z), dtype=object)
    for s in ids:
        state[segment == s] = (WARMUP if s < first_alert else FATIGUED) if elevated[s] else ALERT
    return state


def fatigue_episodes(times, state, step_s, end_s):
    episodes, start = [], None
    for t, s in zip(times, state):
        if s == FATIGUED and start is None:
            start = t - step_s / 2
        elif s != FATIGUED and start is not None:
            episodes.append((float(start), float(t - step_s / 2)))
            start = None
    if start is not None:
        episodes.append((float(start), float(end_s)))
    return episodes
