import argparse
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BAND_HZ = (1.0, 40.0)
SFREQ = 250
BAD_CHANNEL_Z = 5.0
BAD_CHANNEL_WINDOW_S = 10.0
# Filtered scalp EEG has an SD of tens of µV; a median far above that means a broken recording, not artifacts.
MAX_EEG_SD_V = 100e-6
ICA_VARIANCE = 0.99
ICA_SEED = 42
ICA_REJECT_V = 500e-6
EOG_THRESHOLD = 0.5
# BioSemi BCIT layout: vertical pair above/below the eye, horizontal pair at the outer canthi.
BIPOLAR_EOG = {"VEOG": ("UVEOG", "LVEOG"), "HEOG": ("LHEOG", "RHEOG")}


def read_raw_bids_eeg(path):
    raw = mne.io.read_raw(path, verbose=False)
    # .set doesn't store channel types; BIDS keeps them in channels.tsv next to it.
    channels = pd.read_csv(path.with_name(path.name.replace("_eeg.set", "_channels.tsv")), sep="\t")
    types = {"EEG": "eeg", "EOG": "eog", "MISC": "misc", "OTHER": "misc"}
    raw.set_channel_types({row.name: types[row.type] for row in channels.itertuples() if row.name in raw.ch_names}, verbose=False)
    raw.set_montage("biosemi64", on_missing="ignore", verbose=False)
    return raw


def bad_channels(raw):
    # Robust z of each channel's typical SD after average reference. The SD is the median over windows, so blinks
    # and other bursts that ICA removes later don't mark a channel bad; flat or constantly noisy channels still do.
    ref = raw.copy().pick("eeg").set_eeg_reference("average", verbose=False)
    data = ref.get_data()
    w = int(BAD_CHANNEL_WINDOW_S * raw.info["sfreq"])
    n = data.shape[1] // w
    sd = np.median(data[:, :n * w].reshape(len(data), n, w).std(axis=2), axis=1)
    med = np.median(sd)
    z = (sd - med) / (1.4826 * np.median(np.abs(sd - med)))
    return [ch for ch, value in zip(ref.ch_names, z) if abs(value) > BAD_CHANNEL_Z]


def preprocess(raw):
    raw.pick(["eeg", "eog"]).load_data(verbose=False)
    raw.filter(*BAND_HZ, verbose=False).resample(SFREQ, verbose=False)
    sd = np.median(raw.get_data(picks="eeg").std(axis=1))
    if sd > MAX_EEG_SD_V:
        raise ValueError(f"median EEG SD is {sd * 1e6:.0f} µV after filtering (> {MAX_EEG_SD_V * 1e6:g} µV)")
    raw.info["bads"] = bad_channels(raw)
    for name, (anode, cathode) in BIPOLAR_EOG.items():
        mne.set_bipolar_reference(raw, anode, cathode, name, drop_refs=False, copy=False, verbose=False)
    raw.set_channel_types(dict.fromkeys(BIPOLAR_EOG, "eog"), verbose=False)
    raw.set_eeg_reference("average", verbose=False)

    ica = mne.preprocessing.ICA(n_components=ICA_VARIANCE, method="fastica", random_state=ICA_SEED, max_iter=1000, verbose=False)
    ica.fit(raw, picks="eeg", decim=4, reject=dict(eeg=ICA_REJECT_V), verbose=False)
    eog_idx, scores = ica.find_bads_eog(raw, ch_name=list(BIPOLAR_EOG), measure="correlation", threshold=EOG_THRESHOLD, verbose=False)
    ica.apply(raw, exclude=eog_idx, verbose=False)
    raw.pick("eeg", exclude=[])
    best = {name: float(np.abs(s).max()) for name, s in zip(BIPOLAR_EOG, scores)}
    return raw, ica, eog_idx, best


def main():
    parser = argparse.ArgumentParser(description="Filter, re-reference and ICA-clean raw BIDS EEG (.set) into .fif files.")
    parser.add_argument("input", type=Path, help="BIDS dataset root")
    parser.add_argument("-o", "--output", type=Path, help="default: data/02_intermediate/<input folder>")
    parser.add_argument("--subject", nargs="+", help="labels without 'sub-'")
    args = parser.parse_args()
    out = args.output or ROOT / "data" / "02_intermediate" / args.input.name
    out.mkdir(parents=True, exist_ok=True)

    warnings.simplefilter("ignore", RuntimeWarning)
    for path in sorted(args.input.rglob("sub-*_eeg.set")):
        if args.subject and path.name.split("_")[0][4:] not in args.subject:
            continue
        target = out / path.name.replace(".set", ".fif")
        try:
            raw, ica, eog_idx, best = preprocess(read_raw_bids_eeg(path))
        except ValueError as exc:
            target.unlink(missing_ok=True)
            print(f"{path.stem}: skipped, {exc}")
            continue
        # .fif, unlike .set, stores highpass, lowpass and the reference, so step 1 can check them.
        raw.save(target, overwrite=True, verbose=False)
        print(f"{path.stem}: bads {raw.info['bads'] or '-'}, {ica.n_components_} ICA components, "
              f"removed {list(map(int, eog_idx))} (max |r| VEOG {best['VEOG']:.2f}, HEOG {best['HEOG']:.2f})")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
