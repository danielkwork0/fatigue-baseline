# fatigue-baseline

Self-calibrating personal EEG fatigue baseline for long cognitive sessions. EEG only, no ML, no training data: each recording is scored against its own most alert part, in bands set around that person's alpha peak.

## Input contract

`fateeg` expects **already-cleaned, continuous EEG** and never modifies the signal:

- band-pass filtered, 1–40 Hz
- re-referenced (e.g. average reference)
- eye artifacts (blinks, slow eye movements) removed, e.g. by ICA or EOG regression
- bad channels marked in `bads`, bad spans as `BAD_*` annotations
- one file per recording, any format `mne.io.read_raw` opens (`.set`, `.fif`, `.edf`, `.bdf`, `.vhdr`, `.cnt`, …)

Step 1 only checks this. It warns, and records the warning in `profile["input_warnings"]` and the `input_warnings` column of `summary.tsv`, when the highpass is below 0.5 Hz, the lowpass is above 45 Hz, the sampling rate is below 100 Hz, the recording is shorter than 10 min, no re-reference is recorded, EOG channels are still present, or none of the ROI channels exist (it then uses all good EEG channels). On the ROI channels it also warns about NaN/Inf samples (windows containing them are skipped in step 2), flat channels not marked in `bads`, and samples stuck at the channel's min/max (amplifier clipping). Filter and reference are read from the file itself; formats that don't store them (e.g. EEGLAB `.set`) always trigger those warnings. Raw recordings run anyway, but their scores are unreliable until cleaned (e.g. with MNE: `raw.filter(1, 40)`, `raw.set_eeg_reference("average")`, ICA).

```python
import fateeg as fb

results = fb.run("/data/my-study", "{subject}_N2pc_*.set")   # every matching file under the folder
results.summary                     # one row per recording (pandas)
results.dashboard()                 # writes and opens data/03_primary/my-study/dashboard.html
results.save()                      # trajectories, BAD_fatigue spans, profiles, QC reports
```

The basename is a file name pattern: `{subject}` marks the subject ID (exactly once) and `*` matches anything. The folder is searched recursively, so `sub-01/sub-01_task-sart.fif` and `1/1_N2pc_ica.set` layouts both work. Each file is one recording, its ID is the file name without extension.

Or from the shell, which does all three. No dataset ships with the repo.

```bash
fateeg /path/to/study -b "{subject}_N2pc_*.set"     # → data/03_primary/<folder name>/, opens dashboard.html
fateeg /path/to/study -b "{subject}_N2pc_*.set" --subject 1 2 -o results/my-run
fateeg /path/to/study -b "{subject}_N2pc_*.set" --z-threshold 2.5 --no-open
fateeg -c configs/my-study.yaml                    # same, with input/filters/params in a file (see configs/example.yaml)
```

## Project layout

Organized as a pipe-and-filter project: the folders follow the pipeline's order, dependencies only point downward, and parameters live in YAML rather than in code.

```
configs/example.yaml        template run profile: input, output, filters, parameter overrides
data/                       not tracked in git
├── 01_raw/sim/             simulated dataset, one .fif per recording (+ sim_ground_truth.tsv), made by evaluation/make_sim_dataset.py
└── 03_primary/sim/         outputs of a run
evaluation/
├── make_sim_dataset.py     regenerates data/01_raw/sim
├── evaluate_sim.py         scores a run on data/01_raw/sim against sim_ground_truth.tsv
├── sensitivity.py          one parameter at a time → scores vs ground truth
├── robustness.py           smaller fatigue effects, false positives over 30 null seeds
└── results.txt             each command followed by its output
src/fateeg/
├── main.py                 orchestrator: run, analyze, run_experiment, Results
├── cli.py                  shell entry point → main.run_experiment
├── config.py               FatigueConfig, filled from defaults.yaml; load_profile
├── defaults.yaml           every algorithm parameter and its default
├── recordings.py           find files by basename pattern, read them
├── simulate.py             synthetic EEG with known fatigue ground truth (tests + evaluation)
├── pipeline/runner.py      run_pipeline: steps 1–7 in order, one recording
├── steps/
│   ├── s1_input_check.py   read-only input checks (filter, reference, EOG, ROI) → ROI channels + warnings
│   ├── s2_spectra.py       10 s windows, peak-to-peak, Welch PSD, 1/f exponent
│   ├── s3_features.py      band powers, individual alpha frequency, (θ+α)/β
│   ├── s4_segment.py       PELT change points
│   ├── s5_baseline.py      alert-segment baseline, robust z
│   ├── s6_classify.py      alert / warmup / fatigued, episodes
│   └── s7_validate.py      1/f sanity check
├── export/
│   ├── files.py            per-recording output files, summary.tsv, config.yaml
│   ├── report.py           mne.Report QC figure
│   ├── dashboard.py        self-contained dashboard.html
│   └── mne.py              BAD_* annotations, epoch metadata
└── dashboard/              index.html + core.js (JS port of steps 4–7)
tests/                      test_s1…test_s7 per step, test_simulate, test_runner, test_cli
```

Dependency flow is `cli → main → pipeline → steps → config`, with `main` also calling `export`. Steps never import each other or anything above them, the pipeline never imports `export`, and `export` only reads results.

## Install

```bash
pip install -e .          # from a clone of this repo
```

Python ≥ 3.10. Pulls in MNE, specparam and ruptures.

## Working with results

```python
results = fb.run("/data/my-study", "sub-{subject}_task-sart.fif", subjects=["01", "02"])

rec = results["sub-01_task-sart"]
rec.trajectory          # one row per 10 s window: band powers, index, z, 1/f exponent, state
rec.profile             # alpha peak, bands, baseline, onset, episodes, 1/f check
rec.annotations         # mne.Annotations: BAD_fatigue / BAD_warmup
rec.events              # same spans as an events.tsv-style DataFrame

results.trajectories    # every window of every recording, long format, for group stats
results.failed          # recordings that couldn't be processed, with the error
```

Drop tired trials, or keep them with fatigue as a covariate:

```python
raw.set_annotations(raw.annotations + rec.annotations)
epochs = mne.Epochs(raw, events, reject_by_annotation=True)   # BAD_fatigue / BAD_warmup trials dropped
epochs = rec.add_metadata(epochs, raw)                        # adds fatigue_z, fatigue_state, is_fatigued
```

Already loaded? Pass `mne.io.Raw` objects directly:

```python
results = fb.run({"P01": raw1, "P02": raw2})
results.dashboard("fatigue.html")
```

Single recording: `fb.analyze(raw)`, or the lower-level `fb.estimate_personal_fatigue(raw)` → `(trajectory, profile, annotations)`.

## Dashboard

One self-contained HTML file with all data inside, no server needed. It opens on a cohort overview: every recording's state over time, cohort stats, and a sortable summary table. Click a recording to see its fatigue score, 1/f exponent, trial states and raw EEG for any 10 s window next to a typical alert window.

The threshold slider and **More parameters** (baseline coverage, minimum segment length, change-point penalty, score smoothing, peak-to-peak rejection) recompute steps 4–7 in the browser. **Download summary.tsv** exports the table at the current settings, and **Download config.yaml** writes the run's full profile with those settings, so `fateeg -c config.yaml` reruns it and exports matching files. The files from `save()` always reflect the settings the run used. Window length, ROI, bands and the 1/f fit change the spectra themselves, so they can only be changed by rerunning in Python.

Each recording adds about 0.8 MB per 50 minutes (a 100 Hz single-channel trace for the trial viewer).

## Method

1. **Input check.** No signal is modified (see *Input contract*). Picks the parieto-occipital ROI, `bads` excluded, and warns about input that looks uncleaned.
2. **Windows.** 10 s, 5 s step. Windows overlapping an existing `BAD_*` annotation are skipped; windows over 150 µV peak-to-peak are excluded from scoring.
3. **Individual bands.** The individual alpha frequency (IAF) is the strongest `specparam` peak in 7–14 Hz, read from the alert baseline of a first pass with standard bands, since alpha slows as people tire. α = IAF ± 2 Hz, θ = the 4 Hz below, β = α's upper edge to 30 Hz. With no alpha peak the standard 4–8 / 8–12 / 12–30 Hz are used.
4. **Index.** `log((θ+α)/β)` per window from a Welch PSD.
5. **Segments.** PELT change points (`ruptures`) split the session into stationary parts.
6. **Baseline.** The lowest-index segments covering ≥ 20 % of the session; median + MAD. Whole segments rather than the lowest-ranked windows: the bottom tail of one noisy distribution has a truncated MAD, which inflates z and flags fatigue-free sessions.
7. **States.** Robust z against the baseline. Elevated segments before the first alert one → `warmup`; any later elevated segment → `fatigued`, so recoveries produce separate episodes.
8. **1/f check.** The aperiodic exponent should be lower (flatter, more aroused) in the baseline than in the rest of the session (one-sided Mann-Whitney, p < 0.05). Only non-overlapping windows enter the test (every 2nd at 10 s / 5 s), because overlapping windows share data and would make the p-value too small. A failed check is flagged in the dashboard: expected when someone never tires, worth a look otherwise.

## Units

| Name | Unit |
|---|---|
| `time_s`, `fatigue_onset_s`, `warmup_end_s`, `fatigue_episodes_s`, `duration_s`, annotation onsets | s from the first sample |
| `theta_power_v2`, `alpha_power_v2`, `beta_power_v2` | V² (Welch PSD in V²/Hz integrated over the band, averaged over ROI channels) |
| `ptp_uv` | µV, max over ROI channels |
| `individual_alpha_frequency_hz`, `bands` | Hz |
| `raw_fatigue_index` | ratio (θ+α)/β, unitless |
| `personalized_z_score`, `smoothed_z` | robust z of log index vs the alert baseline (1.4826 · MAD), unitless |
| `aperiodic_exponent` | 1/f exponent χ in PSD ∝ 1/f^χ, unitless |
| `*_percentage` | % of 10 s windows |

## Assumptions

- Fatigue shows up in posterior EEG as more θ+α relative to β and a steeper 1/f slope.
- Every recording contains an alert part covering at least 20 % of the session (`baseline_percentile`), and the alert state is the lowest-index part of the session.
- Fatigue changes slowly: states are assigned per stationary segment (at least 60 s, `min_segment_s`), not per window.
- The alpha peak measured in the alert baseline is the person's individual alpha frequency, and one IAF holds for the whole session.
- The input is already cleaned (*Input contract*): in particular, slow eye movements were removed upstream, otherwise they pass as θ. Windows over 150 µV peak-to-peak and windows touching a `BAD_*` annotation are artifacts and are left out.

## Limitations

- The scores below come from simulated EEG (`fateeg/simulate.py`, `data/01_raw/sim`). The simulator is built on the same assumptions as the method, so good scores there show the code does what it was designed to do, not that it measures fatigue in real people.
- On real driving EEG (OpenNeuro ds004122, 37 runs) `evaluation/behaviour_ds004122.py` compares the result with steering reaction times (perturbation onset → correction). The 1/f check passed in 31/37 runs, but the runs flagged as fatigued are not the ones whose reaction times slowed: 16 runs slowed significantly, 14 were flagged, 6 both (Fisher exact p = 1.0), and the share of the run flagged fatigued doesn't correlate with how much RT slowed (Spearman ρ = −0.18, p = 0.28). Steering is a motor task, which may confound α/β power; 3/37 runs had no alpha peak and used the fixed bands. Validation on a sustained-attention task (PVT, SART) is still missing.
- The simulated fatigue effect is large (fatigued segments sit at z ≈ 10–100), so `z_threshold` and `baseline_percentile` barely change the simulated scores (`evaluation/results.txt`). `evaluation/robustness.py` scales the effect down: down to 10 % of it, every episode is still found (κ ≥ 0.92); at 5 %, sensitivity drops to 68 % and at 2 % 2 of 8 episode counts are wrong. How the thresholds behave on borderline real data is unknown.
- The true onset is taken as the moment the simulated drowsiness reaches 10 % of its full effect (`ONSET_LEVEL` in `evaluation/evaluate_sim.py`), because the very start of a ramp is invisible to any detector. Against it, onsets come out about 62 s *early* on average (max 118 s, sub-07). The segment containing the ramp is split ahead of the 10 % point. Against the start of the ramp they are 36 s off. The 60 s minimum segment and the 5 s window grid limit how precisely an onset can be placed.
- Window scores (sensitivity 99 %, specificity 97 %, Cohen's κ 0.94) leave out rejected windows, which only inherit a neighbour's state.
- Over 30 null recordings (never tire), 0 had a false fatigue episode (95 % CI 0–12 %).
- Someone tired for the whole session has no alert baseline, so their fatigue is invisible: everything is scored against their own most alert part. Results are relative to each person and can't be compared between people as absolute levels.
- The 1/f check fails, as expected, for sessions with no fatigue (sub-05 ses-02), so a failed check alone doesn't mean the baseline is wrong.
- The dashboard recomputes states with a JavaScript port of steps 4–7, checked to agree with Python on > 98 % of windows (not 100 %), also with changed parameters (`test_dashboard_params_match_python_rerun`). IAF and bands are not recomputed in the browser.

## AI use

<!-- Course requirement: the prompts used and your own evaluation of what the AI produced. -->

| Part | Prompt | What the AI produced | How it was checked / what was changed |
|---|---|---|---|
| | | | |

## Configuration

Algorithm defaults live in `src/fateeg/defaults.yaml`. A run profile picks the data and overrides any of them:

```yaml
# configs/my-study.yaml
input: /data/my-study
basename: "sub-{subject}_task-sart.fif"
output: data/03_primary/my-study   # or null for data/03_primary/<input folder>
subjects: ["01", "02"]
params:
  z_threshold: 2.5
  individual_alpha: false
  roi: [Pz, POz, Oz]
```

```python
results, out, dashboard = fb.run_experiment("configs/my-study.yaml")
# or, without a file:
results = fb.run("/data/my-study", "sub-{subject}_task-sart.fif", config=fb.FatigueConfig(z_threshold=2.5))
```

Copy `configs/example.yaml` per study. A folder given on the command line replaces `input` and `-b` replaces `basename`, and other CLI flags override the profile: `--z-threshold`, `--reject-uv`, `--window`, `--step`, `--baseline-percentile`, `--roi`, `--fixed-bands`, plus `--subject`, `-o`, `--no-report`, `--no-open`. Each run writes its complete resolved profile to `<output>/config.yaml`; `fateeg -c <output>/config.yaml` reproduces it.

## Output files

`results.save()` writes to `data/03_primary/<input folder>/` (relative to the working directory), or to the folder you pass:

| File | |
|---|---|
| `sub-*/…_desc-fatigue_trajectory.tsv` | `rec.trajectory` |
| `sub-*/…_desc-fatigue_annot.tsv` | `rec.events`, onsets in s from the first sample |
| `sub-*/…_desc-fatigue_profile.json` | `rec.profile` |
| `sub-*/…_desc-fatigue_qc.html` | `mne.Report` QC figure (skip with `report=False`) |
| `summary.tsv` | `results.summary` |
| `config.yaml` | the run profile: input, basename, subjects, every parameter |

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

Each pipeline step has its own test file (`tests/test_s1_input_check.py` … `test_s7_validate.py`). `test_runner.py` and `test_cli.py` run whole simulated sessions with known ground truth (`fateeg/simulate.py`, sanity-checked in `test_simulate.py`), saved as `.fif` files in a temporary folder for the end-to-end tests. `python evaluation/make_sim_dataset.py` regenerates the larger 8-recording dataset in `data/01_raw/sim`. After `fateeg data/01_raw/sim -b 'sub-{subject}_*eeg.fif'`, `python evaluation/evaluate_sim.py` prints onset error, episode counts, per-window sensitivity, specificity and κ against `sim_ground_truth.tsv`; `python evaluation/sensitivity.py [--param ...]` repeats that while changing one parameter at a time (about 2.5 min for all); `python evaluation/robustness.py` scales the fatigue effect down and counts false positives over 30 null seeds (about 3 min). `python evaluation/behaviour_ds004122.py` puts steering reaction times next to the fatigue results for ds004122 (needs `data/03_primary/ds004122` and `ds004122_fixed`, from `evaluation/preprocess_bids.py` and a run each with and without `--fixed-bands`). `test_dashboard_core_matches_python` and `test_dashboard_params_match_python_rerun` check the dashboard's JS port of the pipeline against Python (need Node).
