import shutil
from pathlib import Path

import mne
import mne_bids
import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "01_raw"
BIDS_ROOT = RAW_DIR / "sim"
MEAS_DATE = 1_735_000_000
TASK = "sart"

EEG = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
       "P7", "P3", "Pz", "P4", "P8", "PO3", "POz", "PO4", "O1", "Oz", "O2"]
EOG = ["HEOG", "VEOG"]
POSTERIOR = {"P7", "P3", "Pz", "P4", "P8", "PO3", "POz", "PO4", "O1", "Oz", "O2"}
FRONTAL = {"Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"}

CHUNK_S = 10
EPISODE_RAMP_S = 120
EPISODE_PEAK = 0.8
LINE_FREQ = 50

# Ground truth per recording. onset_min=None means the subject never tires.
RECORDINGS = [
    dict(subject="01", session=None, duration_min=40, sfreq=250, onset_min=25, seed=11,
         note="clean, single late fatigue onset"),
    dict(subject="02", session=None, duration_min=40, sfreq=250, onset_min=None, seed=12,
         note="null: never tires, expect 0 episodes"),
    dict(subject="03", session=None, duration_min=45, sfreq=250, onset_min=32, warmup_min=6, seed=13,
         note="groggy start (warmup) then late fatigue"),
    dict(subject="04", session=None, duration_min=45, sfreq=250, onset_min=None, episodes=[(14, 19), (30, 35)], seed=14,
         note="two transient drowsy episodes with recovery, no final ramp"),
    dict(subject="05", session="01", duration_min=35, sfreq=500, onset_min=18, seed=15,
         note="500 Hz (exercises resample), fatigue onset"),
    dict(subject="05", session="02", duration_min=35, sfreq=500, onset_min=None, seed=16,
         note="500 Hz, second session, no fatigue"),
    dict(subject="06", session=None, duration_min=40, sfreq=250, onset_min=22, seed=17,
         alpha_gain=0.5, artifact_rate=0.08, bads=["Pz", "T8"], bad_spans=[(300, 25), (1500, 40)],
         note="low-alpha subject, movement artifacts, bad channels, BAD_movement annotations"),
    dict(subject="07", session=None, duration_min=40, sfreq=250, onset_min=20, seed=18, eog_gain=3.0,
         note="strong slow eye movements while drowsy (EOG regression matters)"),
]


def colored_noise(n, sfreq, exponent, rng):
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    amp = np.zeros_like(freqs)
    amp[1:] = freqs[1:] ** (-exponent / 2)
    x = np.fft.irfft(amp * np.exp(2j * np.pi * rng.random(len(freqs))), n)
    return x / x.std()


def drowsiness(t, duration, warmup_min, onset_min, episodes):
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


def eye_signals(drowsy, sfreq, rng, gain):
    n = len(drowsy)
    # Slow rolling eye movements (~0.3 Hz) grow with drowsiness; blinks fade as the subject gets drowsy.
    slow = colored_noise(n, sfreq, 2.5, rng)
    slow = mne.filter.filter_data(slow, sfreq, None, 0.5, verbose=False)
    heog = gain * 60e-6 * drowsy * slow / slow.std()
    veog = np.zeros(n)
    t_blink = 0.0
    while True:
        t_blink += rng.exponential(4.0)
        pos = int(t_blink * sfreq)
        if pos >= n:
            break
        if rng.random() < 1 - 0.7 * drowsy[pos]:
            width = int(0.3 * sfreq)
            seg = veog[pos:pos + width]
            seg += 150e-6 * np.hanning(width)[:len(seg)]
    veog += 0.5 * heog
    return heog, veog


def simulate(rec):
    rng = np.random.default_rng(rec["seed"])
    sfreq = rec["sfreq"]
    duration = rec["duration_min"] * 60
    n = int(duration * sfreq)
    t = np.arange(n) / sfreq
    drowsy = drowsiness(t, duration, rec.get("warmup_min", 0), rec["onset_min"], rec.get("episodes", []))
    alpha_gain = rec.get("alpha_gain", 1.0)
    chunk = CHUNK_S * sfreq

    data = np.empty((len(EEG) + len(EOG), n))
    for ch, name in enumerate(EEG):
        gain = rng.uniform(0.7, 1.4)
        a_w = 1.0 if name in POSTERIOR else 0.35
        th_w = 1.0 if name in FRONTAL or name in {"Cz", "C3", "C4"} else 0.7
        sig = np.empty(n)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            d = drowsy[start:stop].mean()
            tt = t[start:stop]
            f_alpha = 10.0 - 1.0 * d + rng.normal(0, 0.2)
            bg = colored_noise(stop - start, sfreq, 1.3 + 0.8 * d, rng)
            theta = th_w * (0.3 + 1.0 * d) * np.sin(2 * np.pi * rng.uniform(5, 7) * tt + rng.uniform(0, 2 * np.pi))
            alpha = a_w * alpha_gain * (0.6 + 1.4 * d) * np.sin(2 * np.pi * f_alpha * tt + rng.uniform(0, 2 * np.pi))
            beta = (0.6 - 0.35 * d) * np.sin(2 * np.pi * rng.uniform(18, 22) * tt + rng.uniform(0, 2 * np.pi))
            sig[start:stop] = bg + theta + alpha + beta
        data[ch] = gain * 10e-6 * sig

    heog, veog = eye_signals(drowsy, sfreq, rng, rec.get("eog_gain", 1.0))
    data[len(EEG)] = heog
    data[len(EEG) + 1] = veog
    for ch, name in enumerate(EEG):
        # Eye artifacts propagate with frontal-to-occipital falloff.
        leak = 0.6 if name in FRONTAL else 0.25 if name in {"T7", "C3", "Cz", "C4", "T8"} else 0.08
        data[ch] += leak * (heog * rng.uniform(-1, 1) + veog * rng.uniform(0.5, 1))

    data += 2e-6 * np.sin(2 * np.pi * LINE_FREQ * t)

    for start in range(0, n, chunk):
        if rng.random() < rec.get("artifact_rate", 0.0):
            width = int(rng.uniform(0.2, 0.6) * sfreq)
            pos = start + rng.integers(0, max(1, chunk - width))
            chans = rng.choice(len(EEG), size=2, replace=False)
            data[chans, pos:pos + width] += rng.uniform(200e-6, 400e-6) * np.hanning(width)

    for onset, dur in rec.get("bad_spans", []):
        a, b = int(onset * sfreq), int((onset + dur) * sfreq)
        data[:len(EEG), a:b] += 300e-6 * colored_noise(b - a, sfreq, 0.5, rng)
    for name in rec.get("bads", []):
        i = EEG.index(name)
        data[i] = rng.normal(0, 80e-6, n) if name == "T8" else 0.5e-6 * rng.normal(size=n)

    info = mne.create_info(EEG + EOG, sfreq, ["eeg"] * len(EEG) + ["eog"] * len(EOG))
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), verbose=False)
    raw.info["line_freq"] = LINE_FREQ
    raw.info["bads"] = list(rec.get("bads", []))
    raw.set_meas_date(MEAS_DATE)
    if rec.get("bad_spans"):
        onsets, durs = zip(*rec["bad_spans"])
        raw.set_annotations(mne.Annotations(onsets, durs, ["BAD_movement"] * len(onsets)))
    return raw


def main():
    if BIDS_ROOT.exists():
        shutil.rmtree(BIDS_ROOT)
    rows = []
    for rec in RECORDINGS:
        raw = simulate(rec)
        path = mne_bids.BIDSPath(subject=rec["subject"], session=rec["session"], task=TASK, root=BIDS_ROOT, datatype="eeg")
        mne_bids.write_raw_bids(raw, path, format="BrainVision", allow_preload=True, overwrite=True, verbose=False)
        rows.append({
            "subject": rec["subject"], "session": rec["session"] or "n/a",
            "duration_s": rec["duration_min"] * 60, "sfreq": rec["sfreq"],
            "fatigue_onset_s": rec["onset_min"] * 60 if rec["onset_min"] is not None else "n/a",
            "warmup_end_s": rec.get("warmup_min", 0) * 60 or "n/a",
            "episodes_s": ";".join(f"{a * 60}-{b * 60}" for a, b in rec.get("episodes", [])) or "n/a",
            "bads": ",".join(rec.get("bads", [])) or "n/a",
            "note": rec["note"],
        })
        print(f"wrote {path.basename}")
    pd.DataFrame(rows).to_csv(RAW_DIR / "sim_ground_truth.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
