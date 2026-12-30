import mne


def preprocess(raw, cfg):
    raw = raw.copy().load_data(verbose=False)
    if "eog" in raw.get_channel_types():
        raw.filter(cfg.l_freq, cfg.h_freq, picks=["eeg", "eog"], verbose=False)
        raw.set_eeg_reference("average", verbose=False)
        # Drowsy slow eye movements leak into theta and would mimic fatigue.
        regression = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog")
        with mne.use_log_level("warning"):
            regression.fit(raw).apply(raw, copy=False)
    else:
        raw.filter(cfg.l_freq, cfg.h_freq, picks="eeg", verbose=False)
        raw.set_eeg_reference("average", verbose=False)
    roi = [ch for ch in cfg.roi if ch in raw.ch_names and ch not in raw.info["bads"]]
    raw.pick(roi or "eeg", exclude="bads")
    if raw.info["sfreq"] > cfg.resample_sfreq:
        raw.resample(cfg.resample_sfreq, verbose=False)
    return raw
