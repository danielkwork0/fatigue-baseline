import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from . import bids
from .config import FatigueConfig, load_profile
from .export import dashboard as html_dashboard, files
from .export.mne import add_fatigue_metadata, make_annotations
from .pipeline.runner import run_pipeline

PRIMARY_DIR = Path("data") / "03_primary"


@dataclass
class RecordingResult:
    id: str
    subject: str | None
    entities: dict
    duration: float | None
    trajectory: pd.DataFrame | None = None
    profile: dict | None = None
    annotations: mne.Annotations | None = None
    trace: np.ndarray | None = field(default=None, repr=False)
    trace_channel: str | None = None
    annotation_offset: float = 0.0
    error: str | None = None

    @property
    def ok(self):
        return self.error is None

    @property
    def events(self):
        # BIDS events.tsv convention: onsets in seconds from the first sample, matching trajectory["time_s"].
        a = self.annotations
        return pd.DataFrame({"onset": a.onset - self.annotation_offset, "duration": a.duration, "trial_type": a.description})

    def add_metadata(self, epochs, raw):
        return add_fatigue_metadata(epochs, self.trajectory, raw)


class Results:
    def __init__(self, recordings, config, source=None, selection=None):
        self.recordings = list(recordings)
        self.config = config
        self.source = Path(source) if source is not None else None
        self.selection = selection or {}

    def __len__(self):
        return len(self.recordings)

    def __iter__(self):
        return iter(self.recordings)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.recordings[key]
        for rec in self.recordings:
            if rec.id == key:
                return rec
        raise KeyError(key)

    def __repr__(self):
        return f"<Results: {len(self)} recordings, {len(self.failed)} failed>"

    def _repr_html_(self):
        return self.summary.to_html(na_rep="")

    @property
    def failed(self):
        return [r for r in self.recordings if not r.ok]

    @property
    def summary(self):
        return pd.DataFrame([files.summary_row(r) for r in self.recordings]).set_index("recording")

    @property
    def trajectories(self):
        frames = [r.trajectory.assign(recording=r.id, subject=r.subject) for r in self.recordings if r.ok]
        return pd.concat(frames, ignore_index=True)

    def save(self, out_dir=None, report=True):
        out = Path(out_dir) if out_dir is not None else self._default_out()
        files.save(self, out, report=report)
        return out

    def dashboard(self, path=None, open_browser=True):
        path = Path(path) if path is not None else self._default_out() / "dashboard.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        html_dashboard.write_dashboard(self, path)
        if open_browser:
            import webbrowser
            webbrowser.open(path.resolve().as_uri())
        return path

    def _default_out(self):
        if self.source is None:
            raise ValueError("results don't come from a BIDS folder; pass an output path")
        return PRIMARY_DIR / self.source.name


def estimate_personal_fatigue(raw, cfg=None):
    cfg = cfg or FatigueConfig()
    _, trajectory, profile = run_pipeline(raw, cfg)
    return trajectory, profile, make_annotations(trajectory, raw, cfg)


def analyze(raw, name="recording", cfg=None, subject=None, entities=None):
    cfg = cfg or FatigueConfig()
    roi, trajectory, profile = run_pipeline(raw, cfg)
    annotations = make_annotations(trajectory, raw, cfg)
    trace, channel = html_dashboard.trace(raw, roi)
    offset = raw.first_time if raw.info["meas_date"] is not None else 0.0
    return RecordingResult(name, subject, entities or {}, float(raw.times[-1]), trajectory, profile, annotations, trace, channel, offset)


def _inputs(source, subjects, sessions, tasks):
    if isinstance(source, (str, Path)):
        recordings = bids.find_recordings(source, subjects, sessions, tasks)
        if not recordings:
            raise FileNotFoundError(f"no EEG recordings found under {source}")
        for bids_path in recordings:
            yield bids.recording_id(bids_path), bids_path.subject, bids.entities(bids_path), lambda p=bids_path: bids.read_recording(p)
        return
    if isinstance(source, mne.io.BaseRaw):
        source = {"recording": source}
    elif not isinstance(source, dict):
        source = {f"rec-{i:02d}": raw for i, raw in enumerate(source, 1)}
    for name, raw in source.items():
        yield name, None, {}, lambda r=raw: r


def run(source, subjects=None, sessions=None, tasks=None, config=None, verbose=True):
    cfg = config or FatigueConfig()
    items = list(_inputs(source, subjects, sessions, tasks))
    results = []
    for n, (rec_id, subject, entities, load) in enumerate(items, 1):
        if verbose:
            print(f"[{n}/{len(items)}] {rec_id}", flush=True)
        raw = None
        try:
            raw = load()
            results.append(analyze(raw, rec_id, cfg, subject, entities))
        except Exception as exc:
            # One unreadable or too-short recording shouldn't sink a cohort run; it's listed in the summary.
            if verbose:
                print(f"  failed: {exc}", file=sys.stderr)
                traceback.print_exc(limit=1)
            results.append(RecordingResult(rec_id, subject, entities, float(raw.times[-1]) if raw is not None else None, error=str(exc)))
    selection = {"subjects": subjects, "sessions": sessions, "tasks": tasks}
    return Results(results, cfg, source if isinstance(source, (str, Path)) else None, selection)


def run_experiment(profile, report=True, open_browser=True, verbose=True):
    if not isinstance(profile, dict):
        profile = load_profile(profile)
    results = run(profile["input"], profile.get("subjects"), profile.get("sessions"), profile.get("tasks"), profile["params"], verbose)
    out = results.save(profile.get("output"), report=report)
    path = results.dashboard(out / "dashboard.html", open_browser=open_browser) if len(results.failed) < len(results) else None
    return results, out, path
