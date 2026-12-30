# fatigue-baseline — end-to-end process

What happens, in order, from `fatigue-baseline <bids_root>` (or `fb.run_experiment("configs/my-study.yaml")`) to the dashboard in the browser. File references are `file:line` in `src/fatigue_baseline/`; the layout is described under *Project layout* in the README.

```
-c profile.yaml (opt.) ─ load_profile ─→ input, output, filters, FatigueConfig (defaults.yaml + params)
data/01_raw/<dataset> (BIDS), or mne.io.Raw objects
  └─ main.run ─ for each recording ───────────────────────────────────────┐
       load raw → main.analyze → pipeline/runner.run_pipeline             │
                                   s1_input_check → s2_spectra → s3_features│
                                   → s4_segment → s5_baseline → s6_classify│
                                   → s7_validate → export/mne annotations  │
                               → export/dashboard.trace                    │
                               → RecordingResult                           │
  ────────────────────────────────────────────────────────────────────────┘
  Results ─┬─ .summary / .trajectories / [id]   pandas + mne objects in memory
           ├─ .save()       → export/files.save              → data/03_primary/<dataset>/
           └─ .dashboard()  → export/dashboard.write_dashboard → one self-contained dashboard.html
                                                                → browser re-runs core.js live
```

---

## 0. Entry points

- **Shell:** console script `fatigue-baseline` → `cli:main` (`cli.py:27`), also `python -m fatigue_baseline`. Builds a run profile (step 1) and hands it to `main.run_experiment`.
- **Python, from a profile:** `fb.run_experiment(path_or_profile)` (`main.py:159`) = `run` → `save` → `dashboard`; returns `(results, out_dir, dashboard_path)`, with `dashboard_path = None` when every recording failed.
- **Python, direct:** `fb.run(source, subjects=, sessions=, tasks=, config=, verbose=)` (`main.py:138`) → `Results`. `fb.analyze(raw)` (`main.py:113`) processes one recording; `fb.estimate_personal_fatigue(raw)` (`main.py:107`) is the bare pipeline plus annotations.

## 1. Configuration — `defaults.yaml`, run profile, `FatigueConfig` (`config.py:30`)

Three layers, later wins:

1. **`src/fatigue_baseline/defaults.yaml`**: every algorithm parameter. It's read once at import and becomes the `FatigueConfig` dataclass defaults. Lists become tuples.
2. **Run profile** (`-c file`, optional; template in `configs/example.yaml`): `input`, `output`, `subjects`, `sessions`, `tasks`, and a `params:` block of overrides. `load_profile` (`config.py:56`) turns `params` into a `FatigueConfig`.
3. **CLI flags**: `cli._profile` (`cli.py:9`). A positional BIDS root replaces `input`, `-o` replaces `output`, `--subject/--session/--task` replace the filters, and the flags below replace params. There is no default dataset: if neither the positional folder nor the profile sets `input`, the CLI exits with a usage error (code 2).

In Python, pass `config=fb.FatigueConfig(...)` to `run`, or a profile path/dict to `run_experiment`.

| Flag | Config field | Default |
|---|---|---|
| `--z-threshold` | `z_threshold` | 2.0 |
| `--window` | `window_s` | 10 s |
| `--step` | `step_s` | 5 s |
| `--baseline-percentile` | `baseline_percentile` | 20 % |
| `--reject-uv` (µV → V) | `reject_ptp_v` | 150 µV |
| `--roi a,b,c` | `roi` | P3 Pz P4 P7 P8 PO3 POz PO4 O1 Oz O2 |
| `--fixed-bands` | `individual_alpha = False` | IAF on |

Other CLI flags: `--subject/--session/--task` (filters), `-o` (output folder), `--no-report`, `--no-open`.

No flag (set them under `params:` or in `FatigueConfig`): input-check limits (highpass 0.5 Hz, lowpass 45 Hz), 2 s Welch segments, 7-window smoothing, 60 s min segment, PELT penalty scale 3, 1/f fit range 2–40 Hz, slope check α = 0.05, IAF search 7–14 Hz, IAF band widths (θ 4 Hz, α ±2 Hz), fixed bands 4–8 / 8–13 / 13–30 Hz.

## 2. Inputs — `main._inputs` (`main.py:122`)

`run` accepts three kinds of `source`:

| Source | Recording ids | Subject / entities |
|---|---|---|
| BIDS root (`str` / `Path`) | `bids.recording_id` (`bids.py:50`), e.g. `sub-05_ses-01_task-sart` | from the BIDS path |
| `{"name": raw, ...}` | the dict keys | none |
| a single `Raw`, or a list of them | `recording`, or `rec-01`, `rec-02`, … | none |

For a BIDS root, `bids.find_recordings` (`bids.py:13`):
- `mne_bids.find_matching_paths` with `datatype=eeg`, `suffix=eeg`, extensions `.vhdr .edf .bdf .set .fif .cnt .mff`, filtered by subjects/sessions/tasks.
- Split FIF files: only `split-01` (or no split) is kept; MNE pulls in the rest.
- Sorted by path string. Empty → `FileNotFoundError` (the CLI exits with the message).
- `bids.entities` (`bids.py:54`) keeps ses/task/acq/run when present; they become summary columns and dashboard labels.

## 3. Per-recording loop — `main.run` (`main.py:138`)

For each recording:

1. Load lazily: `read_raw_bids` for BIDS (channel types, `bads`, and existing `BAD_*` annotations come from the sidecars), or the `Raw` as given.
2. `main.analyze` (`main.py:113`): `run_pipeline(raw, cfg)` (`pipeline/runner.py:12`, steps 4–10 below), then the dashboard trace (step 13), then the annotation offset (`raw.first_time` when `meas_date` is set).
3. Result is a `RecordingResult` (`main.py:20`).
4. Any exception → printed with a one-frame traceback when `verbose`, stored as a `RecordingResult` with `error` set (and duration if the raw loaded), loop continues. Nothing is written to disk during the loop.

## 4. Input check — `steps/s1_input_check.py:4`

Read-only: the input must already be cleaned (1–40 Hz, re-referenced, eye artifacts removed; README *Input contract*). Nothing is filtered, re-referenced, regressed, resampled or copied.

1. `warnings.warn` for each violation, also returned and stored as `profile["input_warnings"]` (→ `summary.tsv` column `input_warnings`):
   - `info["highpass"]` < 0.5 Hz (`warn_highpass_below_hz`): slow drifts → false 150 µV rejections.
   - `info["lowpass"]` > 45 Hz (`warn_lowpass_above_hz`): line noise / EMG in β and the 1/f fit.
   - `info["custom_ref_applied"]` off: still on the online reference.
   - EOG channels present: eye activity must already be removed, it leaks into θ.
   - no ROI channel present: falls back to all good EEG channels.
2. Returns the ROI channels that exist and aren't in `bads`; `s2` epochs only those (`picks=`).

For BIDS input, `bids.read_recording` fills `highpass`/`lowpass` from `channels.tsv` `low_cutoff`/`high_cutoff` and sets `custom_ref_applied` when `eeg.json` `EEGReference` names a re-reference (anything other than empty, `n/a`, `CMS`, `CMS/DRL`), since raw files don't carry MNE's bookkeeping.

## 5. Windowing — `steps/s2_spectra.py:7`

- `make_fixed_length_events` + `mne.Epochs(picks=roi)`: 10 s windows, 5 s step (5 s overlap), `reject_by_annotation=True` → windows touching a `BAD_*` annotation are dropped. Only the ROI channels are loaded.
- `centers[i] = i·step + window/2` for **all** windows, dropped or not, so the time axis is regular.
- `ptp[i]` = max over channels of peak-to-peak amplitude; `NaN` for annotation-dropped windows.

Two masks in `run_pipeline` (`pipeline/runner.py:15`):
- `kept` = survived annotations (features computed).
- `valid` = `ptp ≤ 150 µV` (used for scoring). `NaN ≤ x` is False, so annotation-dropped windows are also invalid.

## 6. Spectra — `steps/s2_spectra.py:20`

- Welch per window per channel, `nperseg = 2 s` (0.5 Hz resolution), then averaged across ROI channels → one PSD per kept window.
- 1/f aperiodic exponent per kept window: `SpectralGroupModel` (fixed aperiodic, ≤ `max_n_peaks` = 4 peaks) over 2–40 Hz (`steps/s2_spectra.py:26`).

## 7. Scoring pass — `score(bands)` (`pipeline/runner.py:22`)

Run once with fixed bands, then possibly again with individual bands (step 8).

1. **Band power** (`steps/s3_features.py:6`): trapezoid integral of PSD over `[lo, hi)` for θ, α, β.
2. **Fatigue index** (`steps/s3_features.py:32`): `log((θ + α) / β)` on valid windows; `NaN` elsewhere.
3. **Change points** — `steps/s4_segment.py:7`, on valid windows only:
   - Noise σ from first differences: `1.4826 · median(|diff x|) / √2` (`MAD_TO_SD`).
   - `ruptures.Pelt(model="l2", min_size = 60 s / step = 12 windows)`.
   - Penalty `3 · ln(n) · σ²`.
   - Output: integer segment label per valid window (`-1` for invalid).
4. **Alert baseline** — `steps/s5_baseline.py:7`:
   - Median index per segment; sort segments ascending by median.
   - Add whole segments until they cover ≥ 20 % of valid windows.
   - Whole segments, not bottom-20 % windows: the lower tail of one distribution has a truncated MAD, which inflates z and falsely flags sessions with no fatigue.

## 8. Individual alpha frequency (IAF) — `pipeline/runner.py:36`

Only when `individual_alpha` is on (default):

1. Take PSDs of the baseline windows from the fixed-band pass (alpha slows with drowsiness, so it's measured while alert).
2. `s3_features.individual_alpha_frequency` (`steps/s3_features.py:15`): `SpectralModel` on their median PSD; strongest peak in 7–14 Hz.
3. If a peak exists, bands become (`steps/s3_features.py:24`, widths from `theta_width` / `alpha_half_width`):
   - θ = `[IAF−6, IAF−2)`, α = `[IAF−2, IAF+2)`, β = `[IAF+2, 30)` (IAF 10 Hz → 4–8 / 8–12 / 12–30).
4. Re-run the whole of step 7 with those bands (index, change points, baseline all recomputed).
5. No peak, or `--fixed-bands` → stay on 4–8 / 8–13 / 13–30 Hz; `individual_alpha_frequency_hz = null` in the profile.

## 9. Personalised z and states

1. **Baseline stats** (`steps/s5_baseline.py:22`): median and MAD of log index over baseline windows.
2. **z** (`steps/s5_baseline.py:27`): `(log_index − median) / (1.4826 · MAD)` — every window, so artifact windows get a z too.
3. **smoothed_z**: centred rolling median over 7 windows (invalid → NaN, ignored), then same z transform (`pipeline/runner.py:7`).
4. **Segment classification** — `steps/s6_classify.py:8`:
   - Segment is *elevated* if its median z > threshold (2.0).
   - Elevated segments **before the first non-elevated segment** → `warmup`.
   - Any later elevated segment → `fatigued` (each recovery and relapse is a new episode).
   - Everything else → `alert`.
5. Invalid windows inherit state by forward-fill then back-fill (`pipeline/runner.py:51`).

## 10. Profile and annotations

**Episodes** (`steps/s6_classify.py:20`): contiguous `fatigued` runs; boundaries at step midpoints (`t − step/2`); an open run ends at recording end.

**Profile dict** (`pipeline/runner.py:71`):

| Key | Meaning |
|---|---|
| `individual_alpha_frequency_hz`, `bands` | IAF (or null) and the bands actually used |
| `baseline_log_median`, `baseline_log_mad`, `baseline_n_windows` | baseline stats |
| `fatigue_onset_s` | start of first episode (s) |
| `fatigue_episodes_s`, `n_fatigue_episodes`, `recovered` | episodes list; `recovered` = last episode ends before recording end |
| `warmup_end_s` | last warmup window centre + step/2 |
| `valid_epochs_percentage`, `fatigued_percentage` | % of windows |
| `n_change_points` | max segment label |
| `input_warnings` | list of step-1 input-check warnings (empty for clean input) |
| `baseline_exponent_median`, `rest_exponent_median`, `slope_check_p`, `slope_check_passed` | 1/f check below |

**1/f sanity check** (`steps/s7_validate.py:5`): one-sided Mann-Whitney U, baseline exponent < rest exponent (flatter 1/f = more aroused). `p < 0.05` → passed. If the baseline is the whole session, the check is `null`. A fail means the baseline isn't confirmed more alert than the rest — expected if the subject never tires.

**Annotations** — `export/mne.py:10`:
- One `BAD_fatigue` / `BAD_warmup` annotation per contiguous state run.
- Interior runs split at step midpoints; runs touching the first/last window extend to 0 / recording end.
- Onsets shifted by `raw.first_time` when `meas_date` is set (MNE anchors annotations to meas_date, i.e. sample 0, not `first_samp`).

`run_pipeline` returns `(roi_channels, trajectory, profile)`; `main.analyze` and `main.estimate_personal_fatigue` then build the annotations, so the pipeline never imports `export`.

---

## 11. `RecordingResult` and `Results` (`main.py:20`, `main.py:47`)

Per recording:

| Attribute | Content |
|---|---|
| `id`, `subject`, `entities`, `duration` | identity and length (s) |
| `trajectory` | one row per window: `time_s, valid, ptp_uv, theta/alpha/beta_power_v2, raw_fatigue_index, aperiodic_exponent, personalized_z_score, smoothed_z, is_baseline, segment, fatigue_state, is_fatigued, is_warmup` |
| `profile` | profile dict (step 10) |
| `annotations` | `mne.Annotations`, ready for `raw.set_annotations(raw.annotations + rec.annotations)` |
| `events` | same spans as a DataFrame `onset, duration, trial_type`, onsets relative to the first sample so they match `time` and BIDS `events.tsv` (`main.py:38`) |
| `trace`, `trace_channel` | 100 Hz µV trace for the dashboard |
| `error`, `ok` | set when the recording failed |
| `add_metadata(epochs, raw)` | `add_fatigue_metadata` with this recording's trajectory |

Cohort (`Results`):
- `results[i]` or `results["sub-01_task-sart"]`, `len`, iteration.
- `.summary`: DataFrame indexed by recording — `subject`, BIDS entities, `duration_s`, IAF, valid %, baseline windows, n episodes, onset, warmup end, fatigued %, recovered, slope check passed/p, `error`. Renders as an HTML table in Jupyter (`_repr_html_`).
- `.trajectories`: every window of every successful recording in long format, with `recording` and `subject` columns, for group statistics.
- `.failed`: the `RecordingResult`s with an error.

## 12. Saving — `Results.save` → `export/files.py:27`

Output folder = the argument (`output` in the profile, `-o` on the CLI), or `data/03_primary/<BIDS folder name>` relative to the working directory for BIDS sources. Raises `ValueError` when the source wasn't a BIDS folder and no path is given.

1. `dataset_description.json` (BIDS derivative, with package version).
2. `config.yaml`: a complete run profile with input, output, filters and every resolved parameter, so `fatigue-baseline -c <out>/config.yaml` reproduces the run.
3. Per successful recording, `files._write_recording` (`export/files.py:45`), in `<out>/sub-XX/` (or `<out>/` when there's no subject):

| File | Content |
|---|---|
| `<id>_desc-fatigue_trajectory.tsv` | `rec.trajectory` (`n/a` for NaN) |
| `<id>_desc-fatigue_profile.json` | `rec.profile` |
| `<id>_desc-fatigue_annot.tsv` | `rec.events` |
| `<id>_desc-fatigue_qc.html` | `mne.Report`: z trajectory (raw + smoothed, ±1 baseline band, threshold line, baseline ticks, shaded states, onset line) over the 1/f exponent, plus profile table (`export/report.py`). Skipped with `report=False` / `--no-report` |

4. `summary.tsv` = `results.summary`, failures included with their error.

## 13. Dashboard file — `Results.dashboard` → `export/dashboard.py:60`

Default path `<derivatives>/dashboard.html`; opens in the browser unless `open_browser=False` / `--no-open`.

- **Trace** (`export/dashboard.py:17`): one channel of the input, first of Pz, POz, Oz, P3, P4 in the ROI, else the first ROI channel; resampled to 100 Hz, in µV. Quantised to little-endian int16 at 0.05 µV/unit and base64-encoded (`export/dashboard.py:27`).
- **Entry per recording:** id, subject, label (BIDS entities), duration, trace channel, trace, IAF, bands, and per-window `t, theta, alpha, beta, exponent, ptp` (NaN → null). **States are not stored**; the browser recomputes them.
- **Payload:** dataset name (`dataset_description.json` `Name`, else the folder name, `export/dashboard.py:49`), version, window/step, trace scaling, config (reject µV, smoothing, min segment, penalty, baseline %, slope α, z threshold), entries, and `failed` (id + error).
- **Single file:** `dashboard/index.html` with `dashboard/core.js` inlined in a `<script>` and the payload in `<script id="cohort" type="application/json">`. The JSON is escaped for `<`, `>`, `&`, U+2028/9 so BIDS labels can't break out of the script tag. No server, no external requests; about 0.8 MB per 50 min recording.

## 14. Viewing the dashboard

- Opens on the **cohort overview** (`index.html:595`): dataset name, recording/subject counts, stats (how many became tired, median and range of onset, IAF median and range, 1/f checks passed), a state-over-time timeline per recording with onset ticks (`index.html:616`), and a sortable summary table (`index.html:656`). Clicking a row or a timeline opens that recording. Failed recordings are listed in the sidebar with their error.
- **Recording view:** header with BIDS entities, length, IAF and bands; stat cards; fatigue score with threshold, 1/f exponent with baseline median, trial-state strip; trial inspector with that 10 s window's EEG next to a typical baseline window.
- `core.js:analyzeSubject` (`core.js:84`) is a JS port of steps 7 and 9–10 operating on the stored band powers: validity from `ptp`, log index, rolling median, PELT (L2, `jump=5` to match ruptures, `core.js:24`), segment-based baseline, MAD z, warmup/fatigued classification, episodes, Mann-Whitney 1/f check (normal approximation).
- The threshold slider re-runs `analyzeSubject` for every recording; overview and recording view both update. **Download summary.tsv** (`index.html:683`) exports the table at the current threshold. Files from `save()` always reflect the threshold the run used. IAF/bands are **not** recomputed in the browser.
- `#<recording-id>` in the URL opens a recording; ↑/↓ switch recordings, ←/→ step through trials, Esc returns to the overview; recordings with a failed 1/f check are flagged `!`.

## 15. Using results in an MNE analysis

```python
import fatigue_baseline as fb

results = fb.run("/data/my-bids")
rec = results["sub-01_task-sart"]
raw.set_annotations(raw.annotations + rec.annotations)
epochs = mne.Epochs(raw, events, reject_by_annotation=True)   # drops trials in BAD_fatigue/BAD_warmup
epochs = rec.add_metadata(epochs, raw)                        # or keep them with covariates
```

`add_fatigue_metadata` (`export/mne.py:29`): per epoch event time, `fatigue_z` = linear interpolation of `smoothed_z` over valid windows; `fatigue_state` / `is_fatigued` from the nearest valid window.

## 16. Verification

- `fatigue_baseline/simulate.py` (also used by `scripts/make_sim_dataset.py`) generates synthetic EEG with known ground truth: drowsiness level drives steeper 1/f, more θ/α, less β; optional warm-up, transient episodes, final ramp, artifacts, custom alpha frequency.
- One test file per step, `tests/test_s1_input_check.py` … `test_s7_validate.py`: each step on small, hand-built inputs with known answers (ROI/bads, each input warning, input left unmodified, window grid and annotation drops, band arithmetic, a planted change point, segment-based baseline coverage, warm-up vs. fatigue ordering, 1/f check direction).
- `tests/test_simulate.py`: sanity checks on the simulator: shape and sampling rate, same seed → same output, µV-scale amplitudes, drowsiness profile, 1/f slope of the coloured noise, drowsy data has a higher (θ+α)/β.
- `scripts/evaluate_sim.py`: reads a run's derivative files from `data/03_primary/sim` and compares each recording with `data/01_raw/sim_ground_truth.tsv`: true vs found episode count, onset and its error, warm-up end, and % of windows whose fatigued/not-fatigued label matches the truth. Episodes in the truth are the transient spans plus `[onset, end of recording)`.
- `scripts/sensitivity.py`: loads the 8 recordings once, then re-runs `fb.run` with one parameter changed at a time (`z_threshold`, `baseline_percentile`, `penalty_scale`, `min_segment_s`, `window_s` with step = window/2) and scores each run with `evaluate_sim.evaluate`. Output of both is in `scripts/results.txt`.
- `tests/test_runner.py`: whole pipeline on simulated sessions. Covers onset detection, warm-up ≠ baseline, null sessions flag nothing, scale invariance, recovery → multiple episodes, bands follow IAF, fixed bands.
- `tests/test_cli.py`: writes a temp BIDS dataset and runs `fb.run`. Checks:
  - the `Results` API (summary, lookup, trajectories, onset within 90 s of truth) and that `events` onsets match the profile onset
  - the derivative files
  - the dashboard: a single file with no external `src`/`fetch`, hostile labels escaped
  - `Raw`-object inputs, and that a failing recording is reported rather than fatal
  - the CLI with a YAML profile plus flag overrides, the saved `config.yaml`, and the default `data/03_primary` output
  - that `core.js` agrees with Python states on > 98 % of windows (requires `node`)
- `data/01_raw/sim/` is a larger 8-recording BIDS dataset (ground truth in `data/01_raw/sim_ground_truth.tsv`, regenerated by `scripts/make_sim_dataset.py`). Recordings are written already cleaned (1–40 Hz, average reference, recorded in the BIDS sidecars). It covers warm-up, transient episodes, 500 Hz recordings, bad channels and `BAD_movement` annotations. It is a test fixture for `scripts/evaluate_sim.py` / `sensitivity.py`, not a default input.

```bash
.venv/bin/pytest -q
python scripts/make_sim_dataset.py && fatigue-baseline data/01_raw/sim   # → data/03_primary/sim, opens dashboard.html
```
