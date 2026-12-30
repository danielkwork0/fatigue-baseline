import mne
import numpy as np
from scipy.signal import welch
from specparam import SpectralGroupModel


def make_windows(raw, picks, cfg):
    events = mne.make_fixed_length_events(raw, duration=cfg.window_s, overlap=cfg.window_s - cfg.step_s)
    epochs = mne.Epochs(raw, events, tmin=0, tmax=cfg.window_s - 1 / raw.info["sfreq"], picks=picks, baseline=None,
                        reject_by_annotation=True, preload=True, verbose=False)
    n_total = len(epochs.drop_log)
    centers = np.arange(n_total) * cfg.step_s + cfg.window_s / 2
    # Peak-to-peak is kept per window (NaN where a BAD annotation dropped it) so callers can apply
    # the amplitude rejection themselves; features are computed for every window that survived annotations.
    ptp = np.full(n_total, np.nan)
    ptp[epochs.selection] = np.ptp(epochs.get_data(), axis=-1).max(axis=1)
    return epochs, centers, ptp


def window_psd(epochs, cfg):
    sfreq = epochs.info["sfreq"]
    freqs, psd = welch(epochs.get_data(), fs=sfreq, nperseg=int(cfg.welch_seg_s * sfreq), axis=-1)
    return freqs, psd.mean(axis=1)


def aperiodic_exponent(freqs, psd, cfg):
    fg = SpectralGroupModel(aperiodic_mode="fixed", max_n_peaks=cfg.max_n_peaks, verbose=False)
    fg.fit(freqs, psd, list(cfg.aperiodic_range))
    return fg.get_params("aperiodic", "exponent")
