import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fateeg.simulate import drowsiness
from make_sim_dataset import RAW_DIR, TASK

# The simulated fatigue ramps up from 0, so its first sample is invisible to any detector. A window counts as truly
# fatigued once the drowsiness profile reaches this fraction of its full effect.
ONSET_LEVEL = 0.1
ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH = RAW_DIR / "sim_ground_truth.tsv"
OUTPUT_DIR = ROOT / "data" / "03_primary" / "sim"


def load_ground_truth(path=GROUND_TRUTH):
    return pd.read_csv(path, sep="\t", dtype=str, na_values="n/a", keep_default_na=False)


def recording_id(row):
    ses = f"_ses-{row['session']}" if pd.notna(row["session"]) else ""
    return f"sub-{row['subject']}{ses}_task-{TASK}_eeg"


def true_episodes(row):
    episodes = []
    if pd.notna(row["episodes_s"]):
        episodes += [tuple(float(x) for x in span.split("-")) for span in row["episodes_s"].split(";")]
    if pd.notna(row["fatigue_onset_s"]):
        episodes.append((float(row["fatigue_onset_s"]), float(row["duration_s"])))
    return sorted(episodes)


def fatigue_level(row, t):
    # Same profile as the simulation, without the warm-up: warm-up is scored separately.
    onset_min = float(row["fatigue_onset_s"]) / 60 if pd.notna(row["fatigue_onset_s"]) else None
    episodes = [(float(a) / 60, float(b) / 60) for a, b in
                (span.split("-") for span in row["episodes_s"].split(";"))] if pd.notna(row["episodes_s"]) else []
    return drowsiness(t, float(row["duration_s"]), 0, onset_min, episodes)


def level_onset(row):
    t = np.arange(0, float(row["duration_s"]), 0.5)
    above = np.flatnonzero(fatigue_level(row, t) >= ONSET_LEVEL)
    return float(t[above[0]]) if len(above) else None


def window_scores(true_fatigued, found_fatigued):
    tp = (true_fatigued & found_fatigued).sum()
    tn = (~true_fatigued & ~found_fatigued).sum()
    observed = (tp + tn) / len(true_fatigued)
    chance = true_fatigued.mean() * found_fatigued.mean() + (~true_fatigued).mean() * (~found_fatigued).mean()
    return {
        "sensitivity_pct": round(100 * tp / true_fatigued.sum(), 1) if true_fatigued.any() else None,
        "specificity_pct": round(100 * tn / (~true_fatigued).sum(), 1) if (~true_fatigued).any() else None,
        # Undefined when truth and detector are both constant (null recording with nothing found).
        "kappa": round(float((observed - chance) / (1 - chance)), 3) if chance < 1 else None,
    }


def evaluate(row, profile, trajectory):
    truth = true_episodes(row)
    found = profile["fatigue_episodes_s"]
    # Rejected windows only inherit a neighbour's state, so they are left out of the window scores.
    valid = trajectory["valid"].to_numpy(dtype=bool)
    true_fatigued = fatigue_level(row, trajectory["time_s"].to_numpy())[valid] >= ONSET_LEVEL
    found_fatigued = trajectory["is_fatigued"].to_numpy(dtype=bool)[valid]
    true_onset = level_onset(row)
    true_warmup = float(row["warmup_end_s"]) if pd.notna(row["warmup_end_s"]) else None
    return {
        "recording": recording_id(row),
        "true_episodes": len(truth),
        "found_episodes": len(found),
        "ramp_start_s": truth[0][0] if truth else None,
        "true_onset_s": true_onset,
        "found_onset_s": found[0][0] if found else None,
        "onset_error_s": found[0][0] - true_onset if true_onset is not None and found else None,
        "error_vs_ramp_s": found[0][0] - truth[0][0] if truth and found else None,
        "true_warmup_end_s": true_warmup * (1 - ONSET_LEVEL) if true_warmup else None,
        "found_warmup_end_s": profile["warmup_end_s"],
        **window_scores(true_fatigued, found_fatigued),
        "slope_check_passed": profile["slope_check_passed"],
    }


def summarize(table):
    return {
        "mean_abs_onset_error_s": round(table["onset_error_s"].abs().mean(), 1),
        "max_abs_onset_error_s": round(table["onset_error_s"].abs().max(), 1),
        "mean_abs_error_vs_ramp_s": round(table["error_vs_ramp_s"].abs().mean(), 1),
        "episode_count_correct": f"{(table['true_episodes'] == table['found_episodes']).sum()}/{len(table)}",
        "false_episodes_in_null": int(table.loc[table["true_episodes"] == 0, "found_episodes"].sum()),
        "mean_sensitivity_pct": round(table["sensitivity_pct"].mean(), 1),
        "mean_specificity_pct": round(table["specificity_pct"].mean(), 1),
        "mean_kappa": round(table["kappa"].mean(), 3),
    }


def load_outputs(out_dir, rec_id):
    folder = out_dir / rec_id.split("_")[0]
    profile = json.loads((folder / f"{rec_id}_desc-fatigue_profile.json").read_text())
    trajectory = pd.read_csv(folder / f"{rec_id}_desc-fatigue_trajectory.tsv", sep="\t", na_values="n/a")
    return profile, trajectory


def main():
    parser = argparse.ArgumentParser(description="Compare a pipeline run on data/01_raw/sim with the simulation's ground truth.")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="folder written by `fateeg data/01_raw/sim -b 'sub-{subject}_*eeg.fif'`")
    args = parser.parse_args()

    rows = [evaluate(row, *load_outputs(args.output, recording_id(row))) for _, row in load_ground_truth().iterrows()]
    table = pd.DataFrame(rows).set_index("recording")
    print(table.to_string(na_rep="-"))
    print()
    print(f"true onset = drowsiness reaches {ONSET_LEVEL:g} of its full effect; window scores use valid windows only")
    for name, value in summarize(table).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
