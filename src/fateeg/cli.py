import argparse
import sys
from dataclasses import replace

from .config import load_profile
from .main import run_experiment


def _profile(args):
    profile = load_profile(args.config)
    for key, value in (("input", args.folder), ("basename", args.basename), ("output", args.output), ("subjects", args.subject)):
        if value is not None:
            profile[key] = value
    overrides = {"z_threshold": args.z_threshold, "window_s": args.window, "step_s": args.step,
                 "baseline_percentile": args.baseline_percentile}
    if args.reject_uv is not None:
        overrides["reject_ptp_v"] = args.reject_uv * 1e-6
    if args.roi:
        overrides["roi"] = tuple(args.roi.split(","))
    if args.fixed_bands:
        overrides["individual_alpha"] = False
    profile["params"] = replace(profile["params"], **{k: v for k, v in overrides.items() if v is not None})
    return profile


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fateeg", description="Personal EEG fatigue baseline for a folder of already-cleaned, continuous EEG files (1–40 Hz band-pass, re-referenced, eye artifacts removed). The data is not modified; violations are warned about.")
    parser.add_argument("folder", nargs="?", help="folder searched recursively for recordings (required unless the -c config sets `input`)")
    parser.add_argument("-b", "--basename", help="file name pattern with {subject} and * wildcards, e.g. '{subject}_N2pc_*.set'")
    parser.add_argument("-c", "--config", help="run profile YAML, see configs/example.yaml")
    parser.add_argument("-o", "--output", help="overrides `output` in the config (default: data/03_primary/<dataset>)")
    parser.add_argument("--subject", nargs="+", help="only these {subject} values")
    parser.add_argument("--z-threshold", type=float)
    parser.add_argument("--reject-uv", type=float, help="peak-to-peak rejection threshold in µV")
    parser.add_argument("--window", type=float, help="window length in s")
    parser.add_argument("--step", type=float, help="window step in s")
    parser.add_argument("--baseline-percentile", type=float, help="share of the session the baseline must cover")
    parser.add_argument("--roi", help="comma-separated channel names")
    parser.add_argument("--fixed-bands", action="store_true", help="use 4–8 / 8–13 / 13–30 Hz instead of bands around each recording's alpha peak")
    parser.add_argument("--no-report", action="store_true", help="skip per-recording QC HTML reports")
    parser.add_argument("--no-open", action="store_true", help="don't open the dashboard in the browser")
    args = parser.parse_args(argv)

    profile = _profile(args)
    if not profile.get("input"):
        parser.error("pass a folder, or -c a config that sets `input`")
    try:
        results, out, path = run_experiment(profile, report=not args.no_report, open_browser=not args.no_open)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    print(f"{len(results) - len(results.failed)}/{len(results)} recordings processed → {out}")
    if path is None:
        sys.exit(1)
    print(f"dashboard: {path}")


if __name__ == "__main__":
    main()
