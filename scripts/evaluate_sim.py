import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_sim_dataset import RAW_DIR, TASK

ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH = RAW_DIR / "sim_ground_truth.tsv"
OUTPUT_DIR = ROOT / "data" / "03_primary" / "sim"


def load_ground_truth(path=GROUND_TRUTH):
    return pd.read_csv(path, sep="\t", dtype=str, na_values="n/a", keep_default_na=False)


def recording_id(row):
    ses = f"_ses-{row['session']}" if pd.notna(row["session"]) else ""
    return f"sub-{row['subject']}{ses}_task-{TASK}"


def true_episodes(row):
    episodes = []
    if pd.notna(row["episodes_s"]):
        episodes += [tuple(float(x) for x in span.split("-")) for span in row["episodes_s"].split(";")]
    if pd.notna(row["fatigue_onset_s"]):
        episodes.append((float(row["fatigue_onset_s"]), float(row["duration_s"])))
    return sorted(episodes)


def evaluate(row, profile, trajectory):
    truth = true_episodes(row)
    found = profile["fatigue_episodes_s"]
    t = trajectory["time_s"].to_numpy()
    true_fatigued = np.zeros(len(t), dtype=bool)
    for a, b in truth:
        true_fatigued |= (t >= a) & (t < b)
    true_warmup = float(row["warmup_end_s"]) if pd.notna(row["warmup_end_s"]) else None
    return {
        "recording": recording_id(row),
        "true_episodes": len(truth),
        "found_episodes": len(found),
        "true_onset_s": truth[0][0] if truth else None,
        "found_onset_s": found[0][0] if found else None,
        "onset_error_s": found[0][0] - truth[0][0] if truth and found else None,
        "true_warmup_end_s": true_warmup,
        "found_warmup_end_s": profile["warmup_end_s"],
        "window_agreement_pct": round(100 * float((trajectory["is_fatigued"].to_numpy() == true_fatigued).mean()), 1),
        "slope_check_passed": profile["slope_check_passed"],
    }


def load_outputs(out_dir, rec_id):
    folder = out_dir / rec_id.split("_")[0]
    profile = json.loads((folder / f"{rec_id}_desc-fatigue_profile.json").read_text())
    trajectory = pd.read_csv(folder / f"{rec_id}_desc-fatigue_trajectory.tsv", sep="\t", na_values="n/a")
    return profile, trajectory


def main():
    parser = argparse.ArgumentParser(description="Compare a pipeline run on data/01_raw/sim with the simulation's ground truth.")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="folder written by `fatigue-baseline data/01_raw/sim`")
    args = parser.parse_args()

    rows = [evaluate(row, *load_outputs(args.output, recording_id(row))) for _, row in load_ground_truth().iterrows()]
    table = pd.DataFrame(rows).set_index("recording")
    print(table.to_string(na_rep="-"))
    print()
    print("mean |onset error| (s):", round(table["onset_error_s"].abs().mean(), 1))
    print("episode count correct:", f"{(table['true_episodes'] == table['found_episodes']).sum()}/{len(table)}")
    print("mean window agreement (%):", round(table["window_agreement_pct"].mean(), 1))


if __name__ == "__main__":
    main()
