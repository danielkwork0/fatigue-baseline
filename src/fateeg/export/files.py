import json
import shlex
from dataclasses import fields
from pathlib import Path

import numpy as np

from ..params import FatigueParams
from .report import build_report

SUMMARY_FIELDS = ["individual_alpha_frequency_hz", "valid_epochs_percentage", "baseline_n_windows", "n_fatigue_episodes", "fatigue_onset_s",
                  "warmup_end_s", "fatigued_percentage", "recovered", "slope_check_passed", "slope_check_p"]


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def summary_row(rec):
    row = {"recording": rec.id, "subject": rec.subject, "duration_s": round(rec.duration, 2) if rec.duration is not None else None}
    row.update({k: (rec.profile or {}).get(k) for k in SUMMARY_FIELDS})
    row["input_warnings"] = "; ".join((rec.profile or {}).get("input_warnings", [])) or None
    row["error"] = rec.error
    return row


def _flags(params):
    yield "--z-threshold", params.z_threshold
    yield "--reject-uv", round(params.reject_ptp_v * 1e6, 6)
    yield "--window", params.window_s
    yield "--step", params.step_s
    yield "--baseline-percentile", params.baseline_percentile
    yield "--min-segment", params.min_segment_s
    yield "--penalty-scale", params.penalty_scale
    yield "--smooth", params.smooth_windows
    yield "--roi", ",".join(params.roi)


FLAG_PARAMS = {"z_threshold", "reject_ptp_v", "window_s", "step_s", "baseline_percentile", "min_segment_s", "penalty_scale",
               "smooth_windows", "roi", "individual_alpha"}


def command(results, skip=()):
    # The shell command that reproduces this run; Python-only parameters are listed after it since no flag can set them.
    if results.source is None:
        return None
    parts = ["fateeg", str(results.source.resolve()), "-b", results.selection["basename"]]
    if results.selection.get("subjects"):
        parts += ["--subject", *results.selection["subjects"]]
    default = dict(_flags(FatigueParams()))
    for flag, value in _flags(results.params):
        if flag not in skip and value != default[flag]:
            parts += [flag, f"{value:g}" if isinstance(value, float) else str(value)]
    if not results.params.individual_alpha:
        parts.append("--fixed-bands")
    line = shlex.join(parts)
    python_only = [f"{f.name}={getattr(results.params, f.name)!r}" for f in fields(FatigueParams)
                   if f.name not in FLAG_PARAMS and getattr(results.params, f.name) != getattr(FatigueParams(), f.name)]
    return line + (f"\n# also set in Python, no flag: {', '.join(python_only)}" if python_only else "")


def save(results, out, report=True):
    out.mkdir(parents=True, exist_ok=True)
    cmd = command(results)
    if cmd:
        (out / "command.txt").write_text(cmd + "\n")
    for rec in results:
        if rec.ok:
            _write_recording(out, rec, results.params, report)
    results.summary.to_csv(out / "summary.tsv", sep="\t", na_rep="n/a")


def _write_recording(out, rec, cfg, report):
    folder = out / f"sub-{rec.subject}" if rec.subject else out
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{rec.id}_desc-fatigue"
    rec.trajectory.to_csv(f"{stem}_trajectory.tsv", sep="\t", index=False, na_rep="n/a")
    Path(f"{stem}_profile.json").write_text(json.dumps(rec.profile, indent=2, default=_json_default))
    # Onsets relative to the first sample, matching the trajectory's time column.
    rec.events.to_csv(f"{stem}_annot.tsv", sep="\t", index=False)
    if report:
        build_report(rec.trajectory, rec.profile, cfg, f"{stem}_qc.html")
