import base64
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np

from . import files

DASHBOARD_SRC = Path(__file__).parent.parent / "dashboard"
TRACE_SFREQ = 100
TRACE_PREFERRED = ("Pz", "POz", "Oz", "P3", "P4")
TRACE_UV_PER_UNIT = 0.05
# Flags the browser sets itself from its sliders when it builds the rerun command.
BROWSER_FLAGS = {"--z-threshold", "--reject-uv", "--baseline-percentile", "--min-segment", "--penalty-scale", "--smooth"}
# Closing-tag-safe JSON for a <script> block; the payload carries user-provided file names.
SCRIPT_ESCAPES = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", " ": "\\u2028", " ": "\\u2029"}


def trace(raw, roi):
    channel = next((ch for ch in TRACE_PREFERRED if ch in roi), roi[0])
    data = mne.filter.resample(raw.get_data(picks=[channel])[0], up=TRACE_SFREQ, down=raw.info["sfreq"], verbose=False)
    return data * 1e6, channel


def _nullable(values, decimals):
    return [None if not np.isfinite(v) else round(float(v), decimals) for v in values]


def _entry(rec):
    tr = rec.trajectory
    # int16 at 0.05 µV/unit keeps traces small; ±1.6 mV is far beyond filtered EEG.
    q = np.clip(np.round(rec.trace / TRACE_UV_PER_UNIT), -32768, 32767).astype("<i2")
    return {
        "id": rec.id,
        "subject": rec.subject,
        # The sidebar already shows sub-<subject>; keep only the rest of the file name (e.g. ses/task) as the label.
        "label": rec.id.removeprefix(f"sub-{rec.subject}").removeprefix(rec.subject).lstrip("_-") if rec.subject else "",
        "duration": rec.duration,
        "traceChannel": rec.trace_channel,
        "trace": base64.b64encode(q.tobytes()).decode(),
        "iaf": rec.profile["individual_alpha_frequency_hz"],
        "bands": rec.profile["bands"],
        "t": tr["time_s"].round(2).tolist(),
        "theta": _nullable(tr["theta_power_v2"], 16),
        "alpha": _nullable(tr["alpha_power_v2"], 16),
        "beta": _nullable(tr["beta_power_v2"], 16),
        "exponent": _nullable(tr["aperiodic_exponent"], 4),
        "ptp": _nullable(tr["ptp_uv"], 2),
    }


def _dataset_name(source):
    return source.resolve().name if source is not None else None


def write_dashboard(results, path):
    c = asdict(results.params)
    payload = {
        "dataset": _dataset_name(results.source),
        "version": version("fateeg"),
        "windowS": c["window_s"], "stepS": c["step_s"], "traceSfreq": TRACE_SFREQ, "traceUvPerUnit": TRACE_UV_PER_UNIT,
        "config": {"windowS": c["window_s"], "rejectUv": c["reject_ptp_v"] * 1e6, "smoothWindows": c["smooth_windows"], "minSegmentS": c["min_segment_s"],
                   "penaltyScale": c["penalty_scale"], "baselinePercentile": c["baseline_percentile"],
                   "slopeAlpha": c["slope_alpha"], "zThreshold": c["z_threshold"]},
        "command": files.command(results, skip=BROWSER_FLAGS),
        "subjects": [_entry(r) for r in results if r.ok],
        "failed": [{"id": r.id, "error": r.error} for r in results if not r.ok],
    }
    data = json.dumps(payload).translate(str.maketrans(SCRIPT_ESCAPES))
    html = (DASHBOARD_SRC / "index.html").read_text()
    html = html.replace('<script src="core.js"></script>', f"<script>\n{(DASHBOARD_SRC / 'core.js').read_text()}</script>")
    html = html.replace("<!-- COHORT -->", f'<script id="cohort" type="application/json">{data}</script>')
    path.write_text(html)
