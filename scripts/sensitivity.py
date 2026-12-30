import argparse
import warnings
from dataclasses import replace

import pandas as pd

import fatigue_baseline as fb
from evaluate_sim import evaluate, load_ground_truth, recording_id
from make_sim_dataset import BIDS_ROOT
from fatigue_baseline import bids

# One parameter changed at a time; everything else stays at the defaults.
VARIATIONS = {
    "z_threshold": [1.5, 2.0, 2.5, 3.0],
    "baseline_percentile": [10.0, 20.0, 30.0],
    "penalty_scale": [1.5, 3.0, 6.0],
    "min_segment_s": [30.0, 60.0, 120.0],
    "window_s": [5.0, 10.0, 20.0],
}


def load_raws():
    raws = {}
    for path in bids.find_recordings(BIDS_ROOT):
        raw = bids.read_recording(path)
        raw.load_data(verbose=False)
        raws[bids.recording_id(path)] = raw
    return raws


def score(raws, truth, cfg):
    results = fb.run(raws, config=cfg, verbose=False)
    rows = [evaluate(row, results[recording_id(row)].profile, results[recording_id(row)].trajectory) for _, row in truth.iterrows()]
    table = pd.DataFrame(rows)
    return {
        "mean_abs_onset_error_s": round(table["onset_error_s"].abs().mean(), 1),
        "max_abs_onset_error_s": round(table["onset_error_s"].abs().max(), 1),
        "episode_count_correct": f"{(table['true_episodes'] == table['found_episodes']).sum()}/{len(table)}",
        "false_episodes_in_null": int(table.loc[table["true_episodes"] == 0, "found_episodes"].sum()),
        "mean_window_agreement_pct": round(table["window_agreement_pct"].mean(), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Change one parameter at a time and score the simulated dataset against ground truth.")
    parser.add_argument("--param", choices=list(VARIATIONS), nargs="+", default=list(VARIATIONS))
    args = parser.parse_args()

    warnings.simplefilter("ignore")
    raws, truth = load_raws(), load_ground_truth()
    default = fb.FatigueConfig()
    for name in args.param:
        rows = []
        for value in VARIATIONS[name]:
            overrides = {name: value}
            if name == "window_s":
                overrides["step_s"] = value / 2
            rows.append({name: value, "default": value == getattr(default, name), **score(raws, truth, replace(default, **overrides))})
        print(pd.DataFrame(rows).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
