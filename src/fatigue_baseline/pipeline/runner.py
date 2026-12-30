import numpy as np
import pandas as pd

from ..config import FatigueConfig
from ..export.mne import make_annotations
from ..steps import s1_preprocess, s2_spectra, s3_features, s4_segment, s5_baseline, s6_classify, s7_validate


def _rolling_median(values, valid, n):
    series = pd.Series(np.where(valid, values, np.nan))
    return series.rolling(n, center=True, min_periods=1).median().to_numpy()


def estimate_personal_fatigue(raw, cfg=None):
    _, trajectory, profile, annotations = run_pipeline(raw, cfg or FatigueConfig())
    return trajectory, profile, annotations


def run_pipeline(raw, cfg):
    clean = s1_preprocess.preprocess(raw, cfg)
    epochs, centers, ptp = s2_spectra.make_windows(clean, cfg)
    kept = ~np.isnan(ptp)
    valid = ptp <= cfg.reject_ptp_v
    freqs, psd = s2_spectra.window_psd(epochs, cfg)

    exponent = np.full(len(centers), np.nan)
    exponent[kept] = s2_spectra.aperiodic_exponent(freqs, psd, cfg)

    def score(bands):
        power = {}
        for name, values in s3_features.band_powers(freqs, psd, bands).items():
            power[name] = np.full(len(centers), np.nan)
            power[name][kept] = values
        log_index = np.log(np.where(valid, s3_features.fatigue_index(power), np.nan))
        segment = np.full(len(centers), -1)
        segment[valid] = s4_segment.detect_change_points(log_index[valid], cfg)
        is_baseline = np.zeros(len(centers), dtype=bool)
        is_baseline[valid] = s5_baseline.select_alert_segments(log_index[valid], segment[valid], cfg)
        return power, log_index, segment, is_baseline

    bands = cfg.bands
    power, log_index, segment, is_baseline = score(bands)
    iaf = None
    if cfg.individual_alpha:
        # Alpha slows with drowsiness, so the peak is read from the alert baseline of a fixed-band first pass.
        iaf = s3_features.individual_alpha_frequency(freqs, psd[is_baseline[kept]], cfg)
        if iaf is not None:
            bands = s3_features.individual_bands(iaf, cfg)
            power, log_index, segment, is_baseline = score(bands)
    raw_index = np.exp(log_index)

    med, mad = s5_baseline.robust_baseline(log_index, is_baseline)
    z = s5_baseline.personalized_z(log_index, med, mad)
    smoothed_z = s5_baseline.personalized_z(_rolling_median(log_index, valid, cfg.smooth_windows), med, mad)

    state = np.full(len(centers), None, dtype=object)
    state[valid] = s6_classify.classify_segments(z[valid], segment[valid], cfg)
    state = pd.Series(state).ffill().bfill().to_numpy()

    trajectory = pd.DataFrame({
        "time": centers,
        "valid": valid,
        "ptp_uv": ptp * 1e6,
        **{f"{name}_power": values for name, values in power.items()},
        "raw_fatigue_index": raw_index,
        "aperiodic_exponent": exponent,
        "personalized_z_score": z,
        "smoothed_z": smoothed_z,
        "is_baseline": is_baseline,
        "segment": segment,
        "fatigue_state": state,
        "is_fatigued": state == s6_classify.FATIGUED,
        "is_warmup": state == s6_classify.WARMUP,
    })

    episodes = s6_classify.fatigue_episodes(centers, state, cfg.step_s, raw.times[-1])
    warmup_times = trajectory.loc[trajectory["is_warmup"], "time"]
    profile = {
        "individual_alpha_frequency": iaf,
        "bands": {name: [round(lo, 1), round(hi, 1)] for name, (lo, hi) in bands.items()},
        "baseline_log_median": med,
        "baseline_log_mad": mad,
        "baseline_n_windows": int(is_baseline.sum()),
        "fatigue_onset_time": episodes[0][0] if episodes else None,
        "fatigue_episodes": episodes,
        "n_fatigue_episodes": len(episodes),
        "recovered": bool(episodes) and episodes[-1][1] < raw.times[-1],
        "warmup_end_time": float(warmup_times.iloc[-1] + cfg.step_s / 2) if len(warmup_times) else None,
        "valid_epochs_percentage": float(100 * valid.mean()),
        "fatigued_percentage": float(100 * trajectory["is_fatigued"].mean()),
        "n_change_points": int(segment.max()),
        **s7_validate.slope_sanity_check(exponent[valid], is_baseline[valid], cfg),
    }

    return clean, trajectory, profile, make_annotations(trajectory, raw, cfg)
