import mne
import numpy as np

CHANNELS = ["Fz", "Cz", "P3", "Pz", "P4", "O1", "Oz", "O2"]


def _colored_noise(n, sfreq, exponent, rng):
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    amp = np.zeros_like(freqs)
    amp[1:] = freqs[1:] ** (-exponent / 2)
    spectrum = amp * np.exp(2j * np.pi * rng.random(len(freqs)))
    x = np.fft.irfft(spectrum, n)
    return x / x.std()


EPISODE_RAMP_S = 120
EPISODE_PEAK = 0.8


def _profile(t, duration, warmup_min, onset_min, episodes):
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


def simulate_session(duration_min=50, sfreq=250, warmup_min=0, onset_min=30, seed=0, chunk_s=10,
                     alpha_gain=1.0, artifact_rate=0.0, episodes=(), alpha_freq=10.0):
    rng = np.random.default_rng(seed)
    duration = duration_min * 60
    n = int(duration * sfreq)
    t = np.arange(n) / sfreq
    drowsy = _profile(t, duration, warmup_min, onset_min, episodes)
    data = np.empty((len(CHANNELS), n))
    chunk = int(chunk_s * sfreq)
    for ch in range(len(CHANNELS)):
        gain = rng.uniform(0.6, 1.6)
        sig = np.empty(n)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            d = drowsy[start:stop].mean()
            # Arousal flattens the 1/f slope; drowsiness steepens it and boosts theta/alpha relative to beta.
            bg = _colored_noise(stop - start, sfreq, 1.3 + 0.8 * d, rng)
            tt = t[start:stop]
            theta = (0.3 + 1.0 * d) * np.sin(2 * np.pi * (alpha_freq - 4) * tt + rng.uniform(0, 2 * np.pi))
            alpha = alpha_gain * (0.6 + 1.4 * d) * np.sin(2 * np.pi * alpha_freq * tt + rng.uniform(0, 2 * np.pi))
            beta = (0.6 - 0.35 * d) * np.sin(2 * np.pi * 20 * tt + rng.uniform(0, 2 * np.pi))
            sig[start:stop] = bg + theta + alpha + beta
        data[ch] = gain * 10e-6 * sig
    for start in range(0, n, chunk):
        if rng.random() < artifact_rate:
            # Electrode pop / movement burst on a few channels; a burst common to all channels would cancel under average ref.
            width = int(rng.uniform(0.2, 0.6) * sfreq)
            pos = start + rng.integers(0, max(1, chunk - width))
            chans = rng.choice(len(CHANNELS), size=2, replace=False)
            data[chans, pos:pos + width] += rng.uniform(200e-6, 400e-6) * np.hanning(width)
    info = mne.create_info(CHANNELS, sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), verbose=False)
    return raw
