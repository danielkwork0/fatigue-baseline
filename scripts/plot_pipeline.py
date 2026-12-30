import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from evaluate_sim import OUTPUT_DIR

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#222222", "#555555"
NODE_W, NODE_H, GAP = 8.6, 1.25, 0.55
X0 = 0.7

NODES = [
    ("Recording", "input", None,
     "mne.io.Raw, already cleaned (filtered, re-referenced, eye artifacts removed)\n+ FatigueConfig from defaults.yaml"),
    ("1. Input check", "s1_input_check.check_input",
     "Raw + ROI list + warn thresholds (highpass < 0.5 Hz, lowpass > 45 Hz)",
     "ROI channel names (good parieto-occipital) + list of warnings; data not changed"),
    ("2. Windows + spectra", "s2_spectra.make_windows / window_psd / aperiodic_exponent",
     "Raw, ROI channels only",
     "10 s windows every 5 s; peak-to-peak (valid if ≤ 150 µV, NaN if BAD_*);\n"
     "Welch PSD per window (V²/Hz, ROI mean); 1/f exponent χ per window"),
    ("3. Features", "s3_features.band_powers / fatigue_index",
     "PSD per window + bands (pass 1: 4–8 / 8–13 / 13–30 Hz, pass 2: around IAF)",
     "θ, α, β power per window (V²) and log((θ+α)/β) per valid window"),
    ("4. Segment", "s4_segment.detect_change_points",
     "log index of valid windows",
     "segment id per window (PELT change points, segments ≥ 60 s)"),
    ("5. Baseline", "s5_baseline.select_alert_segments / robust_baseline / personalized_z",
     "log index + segment ids",
     "baseline mask (lowest-index segments covering ≥ 20 %), median + MAD,\nrobust z and smoothed z per window"),
    ("6. Classify", "s6_classify.classify_segments / fatigue_episodes",
     "z + segment ids + z threshold (2.0)",
     "state per window (alert / warmup / fatigued), fatigue episodes as (start, end) s"),
    ("7. Validate", "s7_validate.slope_sanity_check",
     "1/f exponent + baseline mask",
     "baseline vs rest exponent medians, one-sided Mann-Whitney p, slope_check_passed"),
    ("Results", "output", None,
     "trajectory (one row per window) + profile (IAF, bands, baseline, onset, episodes, checks)\n"
     "→ export: BIDS derivatives, summary.tsv, dashboard.html, QC report"),
]


def node_y(i):
    return -i * (NODE_H + GAP)


def draw_node(ax, i, title, func, inp, out):
    y = node_y(i)
    ax.add_patch(FancyBboxPatch((X0, y - NODE_H), NODE_W, NODE_H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=GREEN if inp is None else BLUE, lw=2))
    ax.text(X0 + 0.15, y - 0.18, title, fontsize=12, fontweight="bold", color=INK, va="top")
    ax.text(X0 + NODE_W - 0.15, y - 0.22, func, fontsize=8, color=MUTED, va="top", ha="right", family="monospace")
    if inp is None:
        ax.text(X0 + 0.15, y - 0.6, out, fontsize=9, color=INK, va="top")
        return
    ax.text(X0 + 0.15, y - 0.55, "in:", fontsize=9, color=BLUE, fontweight="bold", va="top")
    ax.text(X0 + 0.65, y - 0.55, inp, fontsize=9, color=INK, va="top")
    ax.text(X0 + 0.15, y - 0.82, "out:", fontsize=9, color=ORANGE, fontweight="bold", va="top")
    ax.text(X0 + 0.65, y - 0.82, out, fontsize=9, color=INK, va="top")


def arrow(ax, start, end, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.5, **kw))


def main():
    parser = argparse.ArgumentParser(description="Diagram of the pipeline steps with what goes in and out of each.")
    parser.add_argument("-o", "--output", default=OUTPUT_DIR / "pipeline_graph.png")
    args = parser.parse_args()

    height = len(NODES) * (NODE_H + GAP)
    fig, ax = plt.subplots(figsize=(12, height * 0.95))
    ax.set_xlim(0, X0 + NODE_W + 2.4)
    ax.set_ylim(-height, 0.4)
    ax.axis("off")
    ax.set_title("fateeg pipeline: run_pipeline(raw, cfg), one recording", fontsize=14, color=INK)

    for i, node in enumerate(NODES):
        draw_node(ax, i, *node)
        if i:
            cx = X0 + NODE_W / 2
            arrow(ax, (cx, node_y(i - 1) - NODE_H), (cx, node_y(i)))

    # Steps 3-5 run twice: the IAF is read from the pass-1 baseline, then the bands are re-centred on it.
    right = X0 + NODE_W
    arrow(ax, (right, node_y(5) - NODE_H / 2), (right, node_y(3) - NODE_H / 2),
          connectionstyle="arc3,rad=0.55", linestyle="--")
    ax.text(right + 0.95, (node_y(3) + node_y(5)) / 2 - NODE_H / 2,
            "pass 2:\nIAF = strongest\npeak 7–14 Hz in\nbaseline PSD\n→ θ, α, β around\nIAF, redo 3–5",
            fontsize=8.5, color=MUTED, va="center")

    fig.savefig(args.output, dpi=120, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
