import shutil
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from fateeg.simulate import CHUNK_S, add_artifact_bursts, as_cleaned, colored_noise, drowsiness, eeg_chunk

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "01_raw"
SIM_ROOT = RAW_DIR / "sim"
SIM_BASENAME = "sub-{subject}_*eeg.fif"
MEAS_DATE = 1_735_000_000
TASK = "sart"

EEG = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
       "P7", "P3", "Pz", "P4", "P8", "PO3", "POz", "PO4", "O1", "Oz", "O2"]
POSTERIOR = {"P7", "P3", "Pz", "P4", "P8", "PO3", "POz", "PO4", "O1", "Oz", "O2"}
FRONTAL = {"Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"}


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
         note="500 Hz, fatigue onset"),
    dict(subject="05", session="02", duration_min=35, sfreq=500, onset_min=None, seed=16,
         note="500 Hz, second session, no fatigue"),
    dict(subject="06", session=None, duration_min=40, sfreq=250, onset_min=22, seed=17,
         alpha_gain=0.5, artifact_rate=0.08, bads=["Pz", "T8"], bad_spans=[(300, 25), (1500, 40)],
         note="low-alpha subject, movement artifacts, bad channels, BAD_movement annotations"),
    dict(subject="07", session=None, duration_min=40, sfreq=250, onset_min=20, seed=18,
         note="clean, earlier fatigue onset"),
]


def simulate(rec):
    rng = np.random.default_rng(rec["seed"])
    sfreq = rec["sfreq"]
    duration = rec["duration_min"] * 60
    n = int(duration * sfreq)
    t = np.arange(n) / sfreq
    drowsy = rec.get("effect", 1.0) * drowsiness(t, duration, rec.get("warmup_min", 0), rec["onset_min"], rec.get("episodes", []))
    alpha_gain = rec.get("alpha_gain", 1.0)
    chunk = CHUNK_S * sfreq

    data = np.empty((len(EEG), n))
    for ch, name in enumerate(EEG):
        gain = rng.uniform(0.7, 1.4)
        a_w = 1.0 if name in POSTERIOR else 0.35
        th_w = 1.0 if name in FRONTAL or name in {"Cz", "C3", "C4"} else 0.7
        sig = np.empty(n)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            sig[start:stop] = eeg_chunk(t[start:stop], drowsy[start:stop].mean(), sfreq, rng, alpha_gain=alpha_gain,
                                        jitter=True, theta_weight=th_w, alpha_weight=a_w)
        data[ch] = gain * 10e-6 * sig

    add_artifact_bursts(data, sfreq, chunk, rec.get("artifact_rate", 0.0), rng)

    for onset, dur in rec.get("bad_spans", []):
        a, b = int(onset * sfreq), int((onset + dur) * sfreq)
        data[:, a:b] += 300e-6 * colored_noise(b - a, sfreq, 0.5, rng)
    for name in rec.get("bads", []):
        i = EEG.index(name)
        data[i] = rng.normal(0, 80e-6, n) if name == "T8" else 0.5e-6 * rng.normal(size=n)

    info = mne.create_info(EEG, sfreq, "eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"), verbose=False)
    raw.info["bads"] = list(rec.get("bads", []))
    raw.set_meas_date(MEAS_DATE)
    if rec.get("bad_spans"):
        onsets, durs = zip(*rec["bad_spans"])
        raw.set_annotations(mne.Annotations(onsets, durs, ["BAD_movement"] * len(onsets)))
    return as_cleaned(raw)


def ground_truth_row(rec):
    return {
        "subject": rec["subject"], "session": rec["session"] or "n/a",
        "duration_s": rec["duration_min"] * 60, "sfreq": rec["sfreq"],
        "fatigue_onset_s": rec["onset_min"] * 60 if rec["onset_min"] is not None else "n/a",
        "warmup_end_s": rec.get("warmup_min", 0) * 60 or "n/a",
        "episodes_s": ";".join(f"{a * 60}-{b * 60}" for a, b in rec.get("episodes", [])) or "n/a",
        "bads": ",".join(rec.get("bads", [])) or "n/a",
        "note": rec["note"],
    }


def main():
    if SIM_ROOT.exists():
        shutil.rmtree(SIM_ROOT)
    rows = []
    for rec in RECORDINGS:
        raw = simulate(rec)
        ses = f"_ses-{rec['session']}" if rec["session"] else ""
        path = SIM_ROOT / f"sub-{rec['subject']}" / f"sub-{rec['subject']}{ses}_task-{TASK}_eeg.fif"
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.save(path, verbose=False)
        rows.append(ground_truth_row(rec))
        print(f"wrote {path.name}")
    pd.DataFrame(rows).to_csv(RAW_DIR / "sim_ground_truth.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
