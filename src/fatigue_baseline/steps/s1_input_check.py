import warnings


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
    if "eog" in raw.get_channel_types():
        problems.append("EOG channels present: blinks and slow eye movements must already be removed, they leak into theta")
    good_eeg = [ch for ch, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "eeg" and ch not in raw.info["bads"]]
    roi = [ch for ch in cfg.roi if ch in good_eeg]
    if not roi:
        problems.append(f"none of the ROI channels ({', '.join(cfg.roi)}) found: using all {len(good_eeg)} good EEG channels")
        roi = good_eeg
    for problem in problems:
        warnings.warn(problem, stacklevel=2)
    return roi, problems
