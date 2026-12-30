import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fatigue_baseline as fb
from evaluate_sim import OUTPUT_DIR, load_ground_truth, recording_id, true_episodes
from make_sim_dataset import BIDS_ROOT
from fatigue_baseline import bids
from fatigue_baseline.pipeline.runner import run_pipeline
from fatigue_baseline.steps import s2_spectra

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
GREY = "#888888"
STATE_COLORS = {"alert": BLUE, "warmup": GREEN, "fatigued": ORANGE}
SNIPPET_S = 10.0
MAX_FREQ_HZ = 40.0


def find_raw(rec_id):
    for path in bids.find_recordings(BIDS_ROOT):
        if bids.recording_id(path) == rec_id:
            raw = bids.read_recording(path)
            raw.load_data(verbose=False)
            return raw
    raise SystemExit(f"{rec_id} not found in {BIDS_ROOT}")


def shade_truth(ax, truth):
    for a, b in truth:
        ax.axvspan(a / 60, b / 60, color=ORANGE, alpha=0.12, lw=0)


def main():
    parser = argparse.ArgumentParser(description="Input and output of each pipeline step for one simulated recording.")
    parser.add_argument("--recording", default="sub-03_task-sart")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    warnings.simplefilter("ignore")
    cfg = fb.FatigueConfig()
    raw = find_raw(args.recording)
    roi, traj, profile = run_pipeline(raw, cfg)
    epochs, centers, ptp = s2_spectra.make_windows(raw, roi, cfg)
    freqs, psd = s2_spectra.window_psd(epochs, cfg)
    kept = ~np.isnan(ptp)

    truth_rows = load_ground_truth()
    truth_row = truth_rows[truth_rows.apply(recording_id, axis=1) == args.recording].iloc[0]
    truth = true_episodes(truth_row)

    t_min = traj["time_s"].to_numpy() / 60
    valid = traj["valid"].to_numpy()
    log_index = np.log(traj["raw_fatigue_index"].to_numpy())
    z = traj["personalized_z_score"].to_numpy()
    segment = traj["segment"].to_numpy()
    is_base = traj["is_baseline"].to_numpy()
    exponent = traj["aperiodic_exponent"].to_numpy()

    fig, axes = plt.subplots(7, 2, figsize=(15, 26), constrained_layout=True)
    fig.suptitle(f"fatigue-baseline pipeline, step by step: {args.recording} (orange shading = true fatigue)", fontsize=14)

    # 1 input check: all channels → ROI channels + warnings (data itself is not modified)
    t0 = truth[0][0] + 60 if truth else raw.times[-1] / 2
    snippet = raw.copy().crop(t0, t0 + SNIPPET_S)
    ax = axes[0, 0]
    for i, ch in enumerate(raw.ch_names):
        color = BLUE if ch in roi else GREY
        ax.plot(snippet.times, snippet.get_data(picks=[ch])[0] * 1e6 - i * 100, color=color, lw=0.5)
    ax.set_yticks([-i * 100 for i in range(len(raw.ch_names))], raw.ch_names, fontsize=6)
    ax.set(xlabel=f"time from {t0:.0f} s (s)", ylabel="channel (100 µV spacing)")
    ax.set_title(f"INPUT\n1. input check — {len(raw.ch_names)} channels @ {raw.info['sfreq']:.0f} Hz, "
                 f"bads: {raw.info['bads'] or 'none'}", fontsize=10)
    ax = axes[0, 1]
    for i, ch in enumerate(roi):
        ax.plot(snippet.times, snippet.get_data(picks=[ch])[0] * 1e6 - i * 100, color=BLUE, lw=0.6)
    ax.set_yticks([-i * 100 for i in range(len(roi))], roi, fontsize=8)
    ax.set(xlabel=f"time from {t0:.0f} s (s)", ylabel="ROI channel (100 µV spacing)")
    warn_text = "\n".join(f"⚠ {w}" for w in profile["input_warnings"]) or "no warnings"
    ax.set_title(f"OUTPUT\n{len(roi)} ROI channels kept (signal unchanged)", fontsize=10)
    ax.set_ylim(-len(roi) * 100 - 250, 100)
    ax.text(0.01, 0.02, warn_text, transform=ax.transAxes, va="bottom", fontsize=7)

    # 2 spectra: continuous ROI signal → per-window PSD (spectrogram)
    ax = axes[1, 0]
    sig = raw.get_data(picks=roi).mean(axis=0) * 1e6
    step = int(raw.info["sfreq"])
    ax.plot(raw.times[::step] / 60, sig[::step], color=BLUE, lw=0.4)
    shade_truth(ax, truth)
    ax.set(xlabel="time (min)", ylabel="ROI mean (µV, 1 sample/s)")
    ax.text(0.01, 0.97, "2. windows + spectra\nROI-mean continuous signal", transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[1, 1]
    spec = np.full((len(centers), len(freqs)), np.nan)
    spec[kept] = psd
    fmask = freqs <= MAX_FREQ_HZ
    im = ax.pcolormesh(centers / 60, freqs[fmask], np.log10(spec[:, fmask].T), shading="nearest", cmap="viridis")
    fig.colorbar(im, ax=ax, label="log10 PSD (V²/Hz)")
    ax.set(xlabel="time (min)", ylabel="frequency (Hz)")
    ax.text(0.01, 0.97, f"{len(centers)} windows of {cfg.window_s:g} s, step {cfg.step_s:g} s\n"
            f"{(~valid).sum()} rejected (> {cfg.reject_ptp_v * 1e6:.0f} µV p-p or BAD_*)",
            transform=ax.transAxes, va="top", fontsize=9, color="white")

    # 3 features: baseline PSD with individual bands → log index over time
    ax = axes[2, 0]
    base_psd = np.median(psd[is_base[kept]], axis=0)
    rest_psd = np.median(psd[~is_base[kept]], axis=0)
    ax.semilogy(freqs[fmask], base_psd[fmask], color=BLUE, lw=2, label="baseline windows (median)")
    ax.semilogy(freqs[fmask], rest_psd[fmask], color=ORANGE, lw=2, label="other windows (median)")
    for (name, (lo, hi)), shade in zip(profile["bands"].items(), [0.08, 0.16, 0.08]):
        ax.axvspan(lo, hi, color=GREY, alpha=shade, lw=0)
        ax.text((lo + hi) / 2, 0.02, name, transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    if profile["individual_alpha_frequency_hz"]:
        ax.axvline(profile["individual_alpha_frequency_hz"], color="black", ls="--", lw=1)
    ax.set(xlabel="frequency (Hz)", ylabel="PSD (V²/Hz)")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.01, 0.97, f"3. features\nIAF = {profile['individual_alpha_frequency_hz']} Hz (dashed)",
            transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[2, 1]
    ax.plot(t_min[valid], log_index[valid], color=BLUE, lw=1)
    shade_truth(ax, truth)
    ax.set(xlabel="time (min)", ylabel="log((θ+α)/β)")
    ax.text(0.01, 0.97, "fatigue index per window", transform=ax.transAxes, va="top", fontsize=9)

    # 4 segment: log index → stationary segments
    ax = axes[3, 0]
    ax.plot(t_min[valid], log_index[valid], color=BLUE, lw=1)
    ax.set(xlabel="time (min)", ylabel="log((θ+α)/β)")
    ax.text(0.01, 0.97, "4. segment\nlog index (valid windows)", transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[3, 1]
    ax.plot(t_min[valid], log_index[valid], color=GREY, lw=0.8, alpha=0.6)
    for s in np.unique(segment[valid]):
        m = valid & (segment == s)
        ax.hlines(np.median(log_index[m]), t_min[m][0], t_min[m][-1], color=BLUE, lw=3)
    for cp in t_min[1:][np.diff(segment) > 0]:
        ax.axvline(cp, color="black", ls=":", lw=1)
    shade_truth(ax, truth)
    ax.set(xlabel="time (min)", ylabel="log((θ+α)/β)")
    ax.text(0.01, 0.97, f"PELT: {profile['n_change_points']} change points (dotted), segment medians",
            transform=ax.transAxes, va="top", fontsize=9)

    # 5 baseline: segments → robust z against alert baseline
    ax = axes[4, 0]
    ax.plot(t_min[valid], log_index[valid], color=GREY, lw=0.8)
    ax.scatter(t_min[valid & is_base], log_index[valid & is_base], color=GREEN, s=10, zorder=3, label="baseline windows")
    ax.axhline(profile["baseline_log_median"], color=GREEN, ls="--", lw=1)
    ax.set(xlabel="time (min)", ylabel="log((θ+α)/β)")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.01, 0.97, f"5. baseline\nlowest segments ≥ {cfg.baseline_percentile:g} % of session\n"
            f"median {profile['baseline_log_median']:.3f}, MAD {profile['baseline_log_mad']:.3f}",
            transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[4, 1]
    ax.plot(t_min[valid], z[valid], color=GREY, lw=0.8, label="z per window")
    ax.plot(t_min, traj["smoothed_z"], color=BLUE, lw=2, label=f"rolling median ({cfg.smooth_windows} windows)")
    ax.axhline(cfg.z_threshold, color=ORANGE, ls="--", lw=1, label=f"z threshold = {cfg.z_threshold:g}")
    shade_truth(ax, truth)
    ax.set_yscale("symlog", linthresh=5)
    ax.set(xlabel="time (min)", ylabel="robust z (symlog)")
    ax.legend(loc="upper left", fontsize=8)

    # 6 classify: z + segments → states and episodes
    ax = axes[5, 0]
    for s in np.unique(segment[valid]):
        m = valid & (segment == s)
        med = np.median(z[m])
        ax.hlines(med, t_min[m][0], t_min[m][-1], color=ORANGE if med > cfg.z_threshold else BLUE, lw=3)
    ax.axhline(cfg.z_threshold, color=ORANGE, ls="--", lw=1)
    ax.set_yscale("symlog", linthresh=5)
    ax.set(xlabel="time (min)", ylabel="segment median z (symlog)")
    ax.text(0.01, 0.97, "6. classify\nsegment median z vs threshold", transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[5, 1]
    states = traj["fatigue_state"].to_numpy()
    for name, color in STATE_COLORS.items():
        m = states == name
        ax.bar(t_min[m], 1, width=cfg.step_s / 60, bottom=1, color=color, label=name, lw=0)
    for a, b in truth:
        ax.barh(0.5, (b - a) / 60, left=a / 60, height=0.8, color=ORANGE, lw=0)
    if pd.notna(truth_row["warmup_end_s"]):
        ax.barh(0.5, float(truth_row["warmup_end_s"]) / 60, left=0, height=0.8, color=GREEN, lw=0)
    ax.set_yticks([0.5, 1.5], ["truth", "found"])
    ax.set_ylim(0, 2.1)
    ax.set_xlabel("time (min)")
    ax.legend(loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.12))
    ax.text(0.01, -0.28, f"found episodes (s): {[(round(a), round(b)) for a, b in profile['fatigue_episodes_s']]}   "
            f"warm-up end: {profile['warmup_end_s']}", transform=ax.transAxes, fontsize=9)

    # 7 validate: 1/f exponent → baseline vs rest test
    ax = axes[6, 0]
    ax.plot(t_min[valid], exponent[valid], color=GREY, lw=0.8)
    ax.scatter(t_min[valid & is_base], exponent[valid & is_base], color=GREEN, s=10, zorder=3, label="baseline windows")
    shade_truth(ax, truth)
    ax.set(xlabel="time (min)", ylabel="aperiodic exponent χ")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(0.01, 0.97, "7. validate\n1/f exponent per window", transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[6, 1]
    data = [exponent[valid & is_base], exponent[valid & ~is_base]]
    bp = ax.boxplot(data, tick_labels=["baseline", "rest"], patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], [GREEN, ORANGE]):
        patch.set(facecolor=color, alpha=0.5)
    ax.set_ylabel("aperiodic exponent χ")
    passed = profile["slope_check_passed"]
    ax.text(0.01, 0.97, f"Mann-Whitney (baseline < rest): p = {profile['slope_check_p']}\n"
            f"check {'passed' if passed else 'FAILED' if passed is False else 'n/a'}",
            transform=ax.transAxes, va="top", fontsize=9)

    out = args.output or OUTPUT_DIR / f"{args.recording}_pipeline_steps.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
