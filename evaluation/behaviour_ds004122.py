import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "01_raw" / "ds004122"
OUTPUTS = {"iaf": ROOT / "data" / "03_primary" / "ds004122", "fixed": ROOT / "data" / "03_primary" / "ds004122_fixed"}
PERTURBATION_ONSETS = {"1111", "1121"}
CORRECTION_ONSET = "4311"
MAX_RT_S = 5.0
N_PARTS = 5


def reaction_times(events_path):
    ev = pd.read_csv(events_path, sep="\t", dtype={"value": str})
    onsets = ev.loc[ev["value"].isin(PERTURBATION_ONSETS), "onset"].to_numpy()
    corrections = ev.loc[ev["value"] == CORRECTION_ONSET, "onset"].to_numpy()
    rows = []
    for onset in onsets:
        later = corrections[corrections > onset]
        # A correction more than MAX_RT_S later belongs to another perturbation: count it as a miss.
        rt = later[0] - onset if len(later) and later[0] - onset < MAX_RT_S else np.nan
        rows.append((onset, rt))
    return pd.DataFrame(rows, columns=["onset_s", "rt_s"])


def behaviour(rts):
    hit = rts.dropna()
    parts = np.array_split(hit["rt_s"].to_numpy(), N_PARTS)
    rho, p = spearmanr(hit["onset_s"], hit["rt_s"])
    return {
        "n_perturbations": len(rts),
        "missed": int(rts["rt_s"].isna().sum()),
        "rt_first_fifth_s": round(float(np.median(parts[0])), 3),
        "rt_last_fifth_s": round(float(np.median(parts[-1])), 3),
        "rt_time_rho": round(float(rho), 2),
        "rt_time_p": float(f"{p:.2g}"),
    }


def eeg(out_dir, rec_id):
    subject = rec_id.split("_")[0]
    profile = json.loads((out_dir / subject / f"{rec_id}_desc-fatigue_profile.json").read_text())
    return {"onset_min": round(profile["fatigue_onset_s"] / 60, 1) if profile["fatigue_onset_s"] is not None else None,
            "fatigued_pct": profile["fatigued_percentage"], "slope_ok": profile["slope_check_passed"]}


def main():
    parser = argparse.ArgumentParser(description="Steering reaction times per ds004122 run next to the fatigue results.")
    parser.parse_args()
    rows = []
    for events in sorted(RAW.rglob("sub-*_events.tsv")):
        rec_id = events.name.replace("_events.tsv", "_eeg")
        if not (OUTPUTS["iaf"] / rec_id.split("_")[0] / f"{rec_id}_desc-fatigue_profile.json").exists():
            continue
        row = {"recording": rec_id.replace("_ses-01_task-Drive", "").replace("_eeg", ""), **behaviour(reaction_times(events))}
        for name, out in OUTPUTS.items():
            row.update({f"{name}_{k}": v for k, v in eeg(out, rec_id).items()})
        rows.append(row)
    print(pd.DataFrame(rows).set_index("recording").to_string(na_rep="-"))
    print()
    print(f"rt = perturbation onset → start of steering correction (< {MAX_RT_S:g} s, else missed); "
          f"rho = Spearman of RT vs time in the run")


if __name__ == "__main__":
    main()
