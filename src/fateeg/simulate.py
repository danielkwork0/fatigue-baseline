import mne
import mne_bids
import numpy as np

CHANNELS = ["Fz", "Cz", "P3", "Pz", "P4", "O1", "Oz", "O2"]
EPISODE_RAMP_S = 120
EPISODE_PEAK = 0.8
CHUNK_S = 10
# The pipeline expects cleaned input, so simulated sessions come out band-passed and average-referenced.
CLEAN_BAND_HZ = (1.0, 40.0)


def colored_noise(n, sfreq, exponent, rng):
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    amp = np.zeros_like(freqs)
    amp[1:] = freqs[1:] ** (-exponent / 2)
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(len(freqs))), n)
    return x / x.std()


def drowsiness(t, duration, warmup_min=0, onset_min=None, episodes=()):
    # 1 = drowsy, 0 = alert: optional groggy start, transient drowsy episodes with recovery,
    # and an optional final fatigue ramp that lasts until the end.
    level = np.zeros_like(t)
    if warmup_min:
        level += np.clip(1 - t / (warmup_min * 60), 0, 1)
    for start_min, end_min in episodes:
        rise = np.clip((t - start_min * 60) / EPISODE_RAMP_S, 0, 1)
        fall = np.clip((end_min * 60 - t) / EPISODE_RAMP_S, 0, 1)
        level += EPISODE_PEAK * np.minimum(rise, fall)
    if onset_min is not None:
        level += np.clip((t - onset_min * 60) / (duration - onset_min * 60), 0, 1)
    return np.clip(level, 0, 1)


def eeg_chunk(tt, d, sfreq, rng, alpha_freq=10.0, alpha_gain=1.0, jitter=False, theta_weight=1.0, alpha_weight=1.0):
    # Arousal flattens the 1/f slope; drowsiness steepens it and boosts theta/alpha relative to beta.
    # With jitter, alpha also slows with drowsiness and band frequencies vary per chunk.
    f_alpha = alpha_freq - 1.0 * d + rng.normal(0, 0.2) if jitter else alpha_freq
    bg = colored_noise(len(tt), sfreq, 1.3 + 0.8 * d, rng)
    f_theta = rng.uniform(5, 7) if jitter else alpha_freq - 4
    theta = theta_weight * (0.3 + 1.0 * d) * np.sin(2 * np.pi * f_theta * tt + rng.uniform(0, 2 * np.pi))
    alpha = alpha_weight * alpha_gain * (0.6 + 1.4 * d) * np.sin(2 * np.pi * f_alpha * tt + rng.uniform(0, 2 * np.pi))
    f_beta = rng.uniform(18, 22) if jitter else 20.0
    beta = (0.6 - 0.35 * d) * np.sin(2 * np.pi * f_beta * tt + rng.uniform(0, 2 * np.pi))
    return bg + theta + alpha + beta


def add_artifact_bursts(data, sfreq, chunk, rate, rng):
    # Electrode pop / movement burst on a few channels; a burst common to all channels would cancel under average ref.
    for start in range(0, data.shape[1], chunk):
        if rng.random() < rate:
            width = int(rng.uniform(0.2, 0.6) * sfreq)
            pos = start + rng.integers(0, max(1, chunk - width))
            chans = rng.choice(len(data), size=2, replace=False)
            data[chans, pos:pos + width] += rng.uniform(200e-6, 400e-6) * np.hanning(width)


def as_cleaned(raw):
    raw.filter(*CLEAN_BAND_HZ, picks="eeg", verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    return raw


def write_bids(raw, bids_path):
    mne_bids.write_raw_bids(raw, bids_path, format="BrainVision", allow_preload=True, overwrite=True, verbose=False)
    sidecar = bids_path.copy().update(suffix="eeg", extension=".json")
    mne_bids.update_sidecar_json(sidecar, {"EEGReference": "average", "SoftwareFilters": {
        "Butterworth band-pass": {"HighPass": CLEAN_BAND_HZ[0], "LowPass": CLEAN_BAND_HZ[1]}}}, verbose=False)


def simulate_session(duration_min=50, sfreq=250, warmup_min=0, onset_min=30, seed=0, chunk_s=CHUNK_S,
                     alpha_gain=1.0, artifact_rate=0.0, episodes=(), alpha_freq=10.0):
    rng = np.random.default_rng(seed)
    duration = duration_min * 60
    n = int(duration * sfreq)
    t = np.arange(n) / sfreq
    drowsy = drowsiness(t, duration, warmup_min, onset_min, episodes)
    data = np.empty((len(CHANNELS), n))
    chunk = int(chunk_s * sfreq)
    for ch in range(len(CHANNELS)):
        gain = rng.uniform(0.6, 1.6)
        sig = np.empty(n)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            sig[start:stop] = eeg_chunk(t[start:stop], drowsy[start:stop].mean(), sfreq, rng, alpha_freq, alpha_gain)
        data[ch] = gain * 10e-6 * sig
    add_artifact_bursts(data, sfreq, chunk, artifact_rate, rng)
    info = mne.create_info(CHANNELS, sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), verbose=False)
    return as_cleaned(raw)
