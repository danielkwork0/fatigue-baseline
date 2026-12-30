import numpy as np
from scipy.integrate import trapezoid
from specparam import SpectralModel


def band_power(freqs, psd, band):
    mask = (freqs >= band[0]) & (freqs < band[1])
    return trapezoid(psd[:, mask], freqs[mask], axis=-1)


def band_powers(freqs, psd, bands):
    return {name: band_power(freqs, psd, band) for name, band in bands.items()}


def individual_alpha_frequency(freqs, psd, cfg):
    fm = SpectralModel(aperiodic_mode="fixed", max_n_peaks=cfg.max_n_peaks, verbose=False)
    fm.fit(freqs, np.median(psd, axis=0), list(cfg.aperiodic_range))
    peaks = np.atleast_2d(fm.get_params("peak"))
    lo, hi = cfg.iaf_search_range
    peaks = peaks[(peaks[:, 0] >= lo) & (peaks[:, 0] <= hi)] if peaks.size else peaks
    return float(peaks[peaks[:, 1].argmax(), 0]) if len(peaks) else None


def individual_bands(iaf, cfg):
    return {
        "theta": (iaf - cfg.alpha_half_width - cfg.theta_width, iaf - cfg.alpha_half_width),
        "alpha": (iaf - cfg.alpha_half_width, iaf + cfg.alpha_half_width),
        "beta": (iaf + cfg.alpha_half_width, cfg.bands["beta"][1]),
    }


def fatigue_index(bp):
    return (bp["theta"] + bp["alpha"]) / bp["beta"]
