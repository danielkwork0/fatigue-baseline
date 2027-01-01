import argparse
import sys

from .main import run


def _params(args):
    params = {"z_threshold": args.z_threshold, "window_s": args.window, "step_s": args.step, "baseline_percentile": args.baseline_percentile,
              "min_segment_s": args.min_segment, "penalty_scale": args.penalty_scale, "smooth_windows": args.smooth}
    if args.reject_uv is not None:
        params["reject_ptp_v"] = args.reject_uv * 1e-6
    if args.roi:
        params["roi"] = tuple(args.roi.split(","))
    if args.fixed_bands:
        params["individual_alpha"] = False
    return {k: v for k, v in params.items() if v is not None}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fateeg", description="Personal EEG fatigue baseline for a folder of already-cleaned, continuous EEG files (1–40 Hz band-pass, re-referenced, eye artifacts removed). The data is not modified; violations are warned about.")
    parser.add_argument("folder", help="folder searched recursively for recordings")
    parser.add_argument("-b", "--basename", required=True, help="file name pattern with {subject} and * wildcards, e.g. '{subject}_N2pc_*.set'")
    parser.add_argument("-o", "--output", help="output folder (default: data/03_primary/<dataset>)")
    parser.add_argument("--subject", nargs="+", help="only these {subject} values")
    parser.add_argument("--z-threshold", type=float)
    parser.add_argument("--reject-uv", type=float, help="peak-to-peak rejection threshold in µV")
    parser.add_argument("--window", type=float, help="window length in s")
    parser.add_argument("--step", type=float, help="window step in s")
    parser.add_argument("--baseline-percentile", type=float, help="share of the session the baseline must cover")
    parser.add_argument("--min-segment", type=float, help="minimum change-point segment length in s")
    parser.add_argument("--penalty-scale", type=float, help="change-point penalty multiplier")
    parser.add_argument("--smooth", type=int, help="score smoothing, in windows")
    parser.add_argument("--roi", help="comma-separated channel names")
    parser.add_argument("--fixed-bands", action="store_true", help="use 4–8 / 8–12 / 12–30 Hz instead of bands around each recording's alpha peak")
    parser.add_argument("--no-report", action="store_true", help="skip per-recording QC HTML reports")
    parser.add_argument("--no-open", action="store_true", help="don't open the dashboard in the browser")
    args = parser.parse_args(argv)

    try:
        results = run(args.folder, args.basename, args.subject, **_params(args))
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    out = results.save(args.output, report=not args.no_report)
    print(f"{len(results) - len(results.failed)}/{len(results)} recordings processed → {out}")
    if len(results.failed) == len(results):
        sys.exit(1)
    print(f"dashboard: {results.dashboard(out / 'dashboard.html', open_browser=not args.no_open)}")


if __name__ == "__main__":
    main()
