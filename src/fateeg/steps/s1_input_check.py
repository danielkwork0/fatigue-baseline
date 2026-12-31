import warnings

import numpy as np

FLAT_STD_V = 1e-7
# Unclipped EEG reaches its extreme value a handful of times; a clipped channel sits on the rail.
CLIP_FRACTION = 0.001


def check_input(raw, cfg):
    # Read-only: the input must already be cleaned, so this only flags data that breaks that contract.
    problems = []
    if raw.info["highpass"] < cfg.warn_highpass_below_hz:
        problems.append(f"highpass is {raw.info['highpass']:g} Hz (< {cfg.warn_highpass_below_hz:g} Hz): "
                        f"slow drifts may cause false {cfg.reject_ptp_v * 1e6:g} µV window rejections")
    if raw.info["lowpass"] > cfg.warn_lowpass_above_hz:
        problems.append(f"lowpass is {raw.info['lowpass']:g} Hz (> {cfg.warn_lowpass_above_hz:g} Hz): "
                        "line noise or EMG may distort beta power and the 1/f slope")
    if not raw.info["custom_ref_applied"]:
        problems.append("no re-reference recorded: the online reference may skew spatial power")
    if raw.info["sfreq"] < cfg.warn_sfreq_below_hz:
        problems.append(f"sampling rate is {raw.info['sfreq']:g} Hz (< {cfg.warn_sfreq_below_hz:g} Hz): "
                        f"too low to resolve beta and the 1/f fit up to {cfg.aperiodic_range[1]:g} Hz")
    if raw.times[-1] < cfg.warn_duration_below_s:
        problems.append(f"recording is {raw.times[-1] / 60:.1f} min (< {cfg.warn_duration_below_s / 60:g} min): "
                        f"too few {cfg.min_segment_s:g} s segments for a reliable alert baseline")
    if "eog" in raw.get_channel_types():
        problems.append("EOG channels present: blinks and slow eye movements must already be removed, they leak into theta")
    good_eeg = [ch for ch, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "eeg" and ch not in raw.info["bads"]]
    roi = [ch for ch in cfg.roi if ch in good_eeg]
    if not roi:
        problems.append(f"none of the ROI channels ({', '.join(cfg.roi)}) found: using all {len(good_eeg)} good EEG channels")
        roi = good_eeg
    data = raw.get_data(picks=roi)
    finite = np.isfinite(data)
    if not finite.all():
        problems.append(f"{(~finite).sum()} NaN/Inf samples in {', '.join(np.array(roi)[~finite.all(axis=1)])}: "
                        "windows containing them are skipped")
    std = np.array([ch[ok].std() if ok.any() else 0.0 for ch, ok in zip(data, finite)])
    flat = [ch for ch, s in zip(roi, std) if s < FLAT_STD_V]
    if flat:
        problems.append(f"flat channels not marked bad: {', '.join(flat)}; add them to raw.info['bads']")
    clipped = [ch for ch, x, ok, s in zip(roi, data, finite, std)
               if s >= FLAT_STD_V and np.isin(x[ok], (x[ok].min(), x[ok].max())).mean() > CLIP_FRACTION]
    if clipped:
        problems.append(f"possible amplifier clipping (samples stuck at min/max): {', '.join(clipped)}")
    for problem in problems:
        warnings.warn(problem, stacklevel=2)
    return roi, problems
