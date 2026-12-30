import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from .report import build_report

SUMMARY_FIELDS = ["individual_alpha_frequency_hz", "valid_epochs_percentage", "baseline_n_windows", "n_fatigue_episodes", "fatigue_onset_s",
                  "warmup_end_s", "fatigued_percentage", "recovered", "slope_check_passed", "slope_check_p"]


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def summary_row(rec):
    row = {"recording": rec.id, "subject": rec.subject, **rec.entities, "duration_s": round(rec.duration, 2) if rec.duration is not None else None}
    row.update({k: (rec.profile or {}).get(k) for k in SUMMARY_FIELDS})
    row["input_warnings"] = "; ".join((rec.profile or {}).get("input_warnings", [])) or None
    row["error"] = rec.error
    return row


def save(results, out, report=True):
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_description.json").write_text(json.dumps({
        "Name": "fatigue-baseline",
        "BIDSVersion": "1.9.0",
        "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "fatigue-baseline", "Version": version("fatigue-baseline")}],
    }, indent=2))
    # A complete run profile, so `fatigue-baseline -c <out>/config.yaml` reproduces these outputs.
    profile = {"input": str(results.source) if results.source else None, "output": str(out),
               **results.selection, "params": results.config.to_dict()}
    (out / "config.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    for rec in results:
        if rec.ok:
            _write_recording(out, rec, results.config, report)
    results.summary.to_csv(out / "summary.tsv", sep="\t", na_rep="n/a")


def _write_recording(out, rec, cfg, report):
    folder = out / f"sub-{rec.subject}" if rec.subject else out
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{rec.id}_desc-fatigue"
    rec.trajectory.to_csv(f"{stem}_trajectory.tsv", sep="\t", index=False, na_rep="n/a")
    Path(f"{stem}_profile.json").write_text(json.dumps(rec.profile, indent=2, default=_json_default))
    # Onsets relative to the first sample, matching the trajectory's time column and BIDS events.tsv.
    rec.events.to_csv(f"{stem}_annot.tsv", sep="\t", index=False)
    if report:
        build_report(rec.trajectory, rec.profile, cfg, f"{stem}_qc.html")
