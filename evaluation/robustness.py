import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

import fateeg as fb
from evaluate_sim import evaluate, recording_id, summarize
from make_sim_dataset import RECORDINGS, ground_truth_row, simulate
from fateeg.params import FatigueParams

EFFECTS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.02]
N_NULL = 30
NULL_SEED0 = 1000


def run(recs):
    truth = pd.DataFrame([ground_truth_row(r) for r in recs]).astype(str).replace("n/a", np.nan)
    raws = {recording_id(row): simulate(rec) for rec, (_, row) in zip(recs, truth.iterrows())}
    return truth, fb.run(raws, verbose=False)


def effect_sweep():
    rows = []
    for effect in EFFECTS:
        truth, results = run([{**rec, "effect": effect} for rec in RECORDINGS])
        table = pd.DataFrame([evaluate(row, results[recording_id(row)].profile, results[recording_id(row)].trajectory)
                              for _, row in truth.iterrows()])
        rows.append({"effect": effect, "default": effect == 1.0, **summarize(table)})
    print("fatigue effect scaled (1.0 = data/01_raw/sim)")
    print(pd.DataFrame(rows).to_string(index=False))
    print()


def all_windows_p(trajectory):
    # The previous 1/f test: every valid window, although neighbours overlap by half.
    t = trajectory[trajectory["valid"]]
    base, rest = t.loc[t["is_baseline"], "aperiodic_exponent"], t.loc[~t["is_baseline"], "aperiodic_exponent"]
    return mannwhitneyu(base, rest, alternative="less").pvalue


def null_seeds(n):
    recs = [dict(subject=str(900 + i), session=None, duration_min=40, sfreq=250, onset_min=None, seed=NULL_SEED0 + i,
                 note="null seed") for i in range(n)]
    _, results = run(recs)
    alpha = FatigueParams().slope_alpha
    table = pd.DataFrame([{"false_episode": r.profile["n_fatigue_episodes"] > 0,
                           "slope_pass": bool(r.profile["slope_check_passed"]),
                           "slope_pass_all_windows": all_windows_p(r.trajectory) < alpha} for r in results])
    print(f"{n} null recordings (never tire, seeds {NULL_SEED0}-{NULL_SEED0 + n - 1})")
    for col, label in [("false_episode", "with a false fatigue episode"),
                       ("slope_pass", "1/f check passed, non-overlapping windows"),
                       ("slope_pass_all_windows", "1/f check passed, all overlapping windows")]:
        k = int(table[col].sum())
        ci = binomtest(k, n).proportion_ci()
        print(f"{label}: {k}/{n} = {k / n:.2f}, 95% CI {ci.low:.2f}-{ci.high:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Detection vs fatigue effect size, and false positives over null seeds.")
    parser.add_argument("--part", choices=["effect", "null"], nargs="+", default=["effect", "null"])
    parser.add_argument("--n-null", type=int, default=N_NULL)
    args = parser.parse_args()

    warnings.simplefilter("ignore")
    if "effect" in args.part:
        effect_sweep()
    if "null" in args.part:
        null_seeds(args.n_null)


if __name__ == "__main__":
    main()
