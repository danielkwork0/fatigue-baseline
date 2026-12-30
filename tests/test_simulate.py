import numpy as np
from scipy.signal import welch

from fatigue_baseline.simulate import CHANNELS, colored_noise, drowsiness, simulate_session


def test_shape_and_sampling_rate():
    raw = simulate_session(duration_min=2, sfreq=500, onset_min=None, seed=1)
    assert raw.get_data().shape == (len(CHANNELS), 2 * 60 * 500)
    assert raw.info["sfreq"] == 500
    assert np.isfinite(raw.get_data()).all()


def test_same_seed_same_output():
    a = simulate_session(duration_min=1, seed=7).get_data()
    b = simulate_session(duration_min=1, seed=7).get_data()
    c = simulate_session(duration_min=1, seed=8).get_data()
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_amplitude_is_eeg_scale():
    ptp_uv = np.ptp(simulate_session(duration_min=2, onset_min=None, seed=1).get_data(), axis=1) * 1e6
    assert (ptp_uv > 10).all() and (ptp_uv < 300).all()


def test_drowsiness_profile():
    t = np.arange(0, 3600, 1.0)
    level = drowsiness(t, 3600, warmup_min=5, onset_min=40, episodes=[(20, 30)])
    assert level[0] == 1 and level[10 * 60] == 0
    assert level[25 * 60] == 0.8
    assert level[39 * 60] == 0 and level[-1] > 0.99
    assert (level >= 0).all() and (level <= 1).all()


def test_colored_noise_exponent():
    sfreq = 250
    x = colored_noise(60 * sfreq, sfreq, 2.0, np.random.default_rng(0))
    freqs, psd = welch(x, fs=sfreq, nperseg=4 * sfreq)
    band = (freqs >= 2) & (freqs <= 40)
    slope = np.polyfit(np.log10(freqs[band]), np.log10(psd[band]), 1)[0]
    assert abs(slope + 2.0) < 0.2


def test_drowsy_raises_theta_alpha_over_beta():
    raw = simulate_session(duration_min=20, onset_min=10, seed=1)
    sfreq = raw.info["sfreq"]
    data = raw.get_data(picks=["Pz"])[0]
    half = len(data) // 2

    def ratio(x):
        freqs, psd = welch(x, fs=sfreq, nperseg=int(2 * sfreq))
        band = lambda lo, hi: psd[(freqs >= lo) & (freqs < hi)].sum()
        return (band(4, 8) + band(8, 13)) / band(13, 30)

    assert ratio(data[-half // 2:]) > 2 * ratio(data[:half])
