import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import pandas as pd

from ..steps.s6_classify import FATIGUED, WARMUP

STATE_COLORS = {FATIGUED: "#d1495b", WARMUP: "#edae49"}


def trajectory_figure(trajectory, profile, cfg):
    minutes = trajectory["time_s"] / 60
    fig, (ax_z, ax_exp) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    for state, color in STATE_COLORS.items():
        ax_z.fill_between(minutes, 0, 1, where=trajectory["fatigue_state"] == state, color=color, alpha=0.2,
                          transform=ax_z.get_xaxis_transform(), label=f"BAD_{state}")
    ax_z.plot(minutes, trajectory["personalized_z_score"], color="0.7", lw=0.6, label="z (per window)")
    ax_z.plot(minutes, trajectory["smoothed_z"], color="k", lw=1.4, label="z (smoothed)")
    ax_z.axhspan(-1, 1, color="#00798c", alpha=0.12, label="personal baseline ±1")
    ax_z.axhline(cfg.z_threshold, color="#d1495b", ls="--", lw=1, label=f"threshold z={cfg.z_threshold}")
    ax_z.scatter(minutes[trajectory["is_baseline"]], [ax_z.get_ylim()[0]] * trajectory["is_baseline"].sum(),
                 marker="|", color="#00798c", label="baseline windows")
    if profile["fatigue_onset_s"] is not None:
        ax_z.axvline(profile["fatigue_onset_s"] / 60, color="#d1495b", lw=2)
    ax_z.set_title(f"Personalized fatigue index (z vs alert baseline) and 1/f exponent per {cfg.window_s:g} s window")
    ax_z.set_ylabel("personalized z of log((θ+α)/β)")
    ax_z.legend(loc="upper left", fontsize=8, ncol=3)
    ax_exp.plot(minutes, trajectory["aperiodic_exponent"], color="#30638e", lw=0.8)
    ax_exp.set_ylabel("1/f exponent (unitless)")
    ax_exp.set_xlabel("time (min)")
    return fig


def build_report(trajectory, profile, cfg, path, raw=None):
    report = mne.Report(title="Personal fatigue baseline QC", verbose=False)
    report.add_figure(trajectory_figure(trajectory, profile, cfg), title="Fatigue trajectory")
    report.add_html(pd.Series(profile, name="value").to_frame().to_html(), title="Subject profile")
    if raw is not None:
        report.add_raw(raw, title="Raw", psd=True)
    report.save(path, overwrite=True, open_browser=False, verbose=False)
    return report
