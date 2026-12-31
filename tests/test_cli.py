import json
import re

import yaml
import shutil
import subprocess

import mne
import pandas as pd
import pytest

import fateeg as fb
from fateeg.cli import main
from fateeg.simulate import simulate_session

ONSET_TOLERANCE_S = 90
BASENAME = "sub-{subject}_task-sart_eeg.fif"


@pytest.fixture(scope="module")
def results(data_root):
    return fb.run(data_root, BASENAME, verbose=False)


@pytest.fixture(scope="module")
def derivatives(results, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "fateeg"
    results.save(out, report=False)
    return out


@pytest.fixture(scope="module")
def dashboard(results, derivatives):
    return results.dashboard(derivatives / "dashboard.html", open_browser=False)


def _payload(path):
    return json.loads(re.search(r'<script id="cohort" type="application/json">(.*?)</script>', path.read_text(), re.S).group(1))


def test_results_api(results):
    assert len(results) == 2 and not results.failed
    assert results["sub-01_task-sart_eeg"].subject == "01"
    assert abs(results.summary.loc["sub-01_task-sart_eeg", "fatigue_onset_s"] - 12 * 60) < ONSET_TOLERANCE_S
    assert results.summary.loc["sub-02_task-sart_eeg", "n_fatigue_episodes"] == 0
    assert set(results.trajectories["recording"]) == {"sub-01_task-sart_eeg", "sub-02_task-sart_eeg"}


def test_events_relative_to_first_sample(results):
    rec = results["sub-01_task-sart_eeg"]
    assert rec.events["onset"].iloc[0] == pytest.approx(rec.profile["fatigue_onset_s"], abs=1e-6)
    assert list(rec.events.columns) == ["onset", "duration", "trial_type"]


def test_writes_derivatives(derivatives):
    for subject in ("01", "02"):
        stem = derivatives / f"sub-{subject}" / f"sub-{subject}_task-sart_eeg_desc-fatigue"
        for suffix in ("_trajectory.tsv", "_profile.json", "_annot.tsv"):
            assert (stem.parent / (stem.name + suffix)).exists()
    summary = pd.read_csv(derivatives / "summary.tsv", sep="\t")
    assert list(summary["recording"]) == ["sub-01_task-sart_eeg", "sub-02_task-sart_eeg"]


def test_dashboard_is_self_contained(dashboard):
    html = dashboard.read_text()
    assert 'src="' not in html and "fetch(" not in html
    payload = _payload(dashboard)
    assert [s["id"] for s in payload["subjects"]] == ["sub-01_task-sart_eeg", "sub-02_task-sart_eeg"]
    assert all(s["trace"] for s in payload["subjects"])


def test_dashboard_escapes_labels(tmp_path):
    raw = simulate_session(duration_min=8, onset_min=None, seed=3)
    results = fb.run({"</script><b>x": raw}, verbose=False)
    path = results.dashboard(tmp_path / "d.html", open_browser=False)
    assert "</script><b>" not in path.read_text()
    assert _payload(path)["subjects"][0]["id"] == "</script><b>x"


def test_run_on_raw_objects():
    raw = simulate_session(duration_min=20, onset_min=12, seed=1)
    results = fb.run([raw], verbose=False)
    assert results[0].id == "rec-01" and results[0].ok
    with pytest.raises(ValueError):
        results.save()


def test_failed_recording_is_reported(tmp_path):
    short = mne.io.RawArray([[0.0] * 500] * 2, mne.create_info(["Pz", "Oz"], 250, "eeg"), verbose=False)
    results = fb.run({"short": short, "ok": simulate_session(duration_min=8, onset_min=None, seed=2)}, verbose=False)
    assert [r.id for r in results.failed] == ["short"]
    assert results.summary.loc["short", "error"]
    payload = _payload(results.dashboard(tmp_path / "d.html", open_browser=False))
    assert [f["id"] for f in payload["failed"]] == ["short"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_dashboard_core_matches_python(results, dashboard, tmp_path):
    # The dashboard recomputes everything in JS so the threshold slider is live; it must agree with the Python results.
    core = re.search(r"<script>\n(const MAD_TO_SD.*?)</script>", dashboard.read_text(), re.S).group(1)
    (tmp_path / "core.js").write_text(core)
    (tmp_path / "cohort.json").write_text(json.dumps(_payload(dashboard)))
    script = f"""
      const {{ analyzeSubject }} = require({json.dumps(str(tmp_path / "core.js"))});
      const c = require({json.dumps(str(tmp_path / "cohort.json"))});
      console.log(JSON.stringify(c.subjects.map(s => ({{ id: s.id, state: analyzeSubject(s, {{ ...c.config, stepS: c.stepS }}).state }}))));
    """
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    for r in out:
        agree = (results[r["id"]].trajectory["fatigue_state"].to_numpy() == r["state"]).mean()
        assert agree > 0.98, f"{r['id']}: JS and Python states agree on only {agree:.1%} of windows"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_dashboard_params_match_python_rerun(data_root, dashboard, tmp_path):
    # Moving a browser-side parameter must give what a Python rerun with that value gives.
    core = re.search(r"<script>\n(const MAD_TO_SD.*?)</script>", dashboard.read_text(), re.S).group(1)
    (tmp_path / "core.js").write_text(core)
    (tmp_path / "cohort.json").write_text(json.dumps(_payload(dashboard)))
    script = f"""
      const {{ analyzeSubject }} = require({json.dumps(str(tmp_path / "core.js"))});
      const c = require({json.dumps(str(tmp_path / "cohort.json"))});
      console.log(JSON.stringify(c.subjects.map(s => ({{ id: s.id, state: analyzeSubject(s, {{ ...c.config, stepS: c.stepS, minSegmentS: 120, baselinePercentile: 30 }}).state }}))));
    """
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    rerun = fb.run(data_root, BASENAME, config=fb.FatigueConfig(min_segment_s=120, baseline_percentile=30), verbose=False)
    for r in out:
        agree = (rerun[r["id"]].trajectory["fatigue_state"].to_numpy() == r["state"]).mean()
        assert agree > 0.98, f"{r['id']}: JS and Python rerun agree on only {agree:.1%} of windows"


def test_dashboard_carries_run_profile(results, dashboard):
    run = _payload(dashboard)["run"]
    assert run["basename"] == BASENAME and run["params"] == results.config.to_dict()


def test_cli(data_root, tmp_path):
    main([str(data_root), "-b", BASENAME, "-o", str(tmp_path / "o"), "--subject", "02", "--no-report", "--no-open"])
    assert list(pd.read_csv(tmp_path / "o" / "summary.tsv", sep="\t")["subject"]) == [2]
    assert (tmp_path / "o" / "dashboard.html").exists()
    with pytest.raises(SystemExit):
        main([str(tmp_path / "empty"), "-b", BASENAME, "--no-open"])


def test_cli_config_file_and_overrides(data_root, tmp_path):
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({"input": str(data_root), "basename": BASENAME, "output": str(tmp_path / "o"), "subjects": ["02"],
                                      "params": {"z_threshold": 3.0, "smooth_windows": 5}}))
    main(["-c", str(config), "--baseline-percentile", "25", "--no-report", "--no-open"])
    saved = fb.load_profile(tmp_path / "o" / "config.yaml")
    p = saved["params"]
    assert (p.z_threshold, p.smooth_windows, p.baseline_percentile, saved["subjects"]) == (3.0, 5, 25.0, ["02"])
    assert list(pd.read_csv(tmp_path / "o" / "summary.tsv", sep="\t")["subject"]) == [2]


def test_default_output_is_primary_data(data_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main([str(data_root), "-b", BASENAME, "--subject", "02", "--no-report", "--no-open"])
    assert (tmp_path / "data" / "03_primary" / data_root.name / "summary.tsv").exists()


def test_cli_requires_a_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["--no-open"])
    assert exc.value.code == 2
