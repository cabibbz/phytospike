"""Command line interface: ``phytospike <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, datasets, io
from .detect import classify_events, detect_events
from .features import windowed_features
from .propagation import propagation_velocity
from .recording import Recording
from .simulate import simulate_recording


def _load(args) -> Recording:
    if args.file.startswith("sample:"):
        rec = datasets.load_sample(args.file.split(":", 1)[1])
    else:
        kwargs = {"fs": args.fs} if getattr(args, "fs", None) and args.file.endswith(
            (".csv", ".tsv", ".txt")
        ) else {}
        rec = io.read(args.file, **kwargs)
    if getattr(args, "trim", 0) and rec.duration > 2 * args.trim + 1:
        rec = rec.trim_edges(args.trim)
    target = getattr(args, "resample", None)
    if target and rec.fs > target:
        rec = rec.resample(target)
    return rec


def _add_input(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="a .wav or .csv recording, or sample:NAME for a bundled one")
    p.add_argument("--fs", type=float, help="sampling rate for CSV files with no time column")
    p.add_argument("--resample", type=float, default=100.0, metavar="HZ",
                   help="downsample to this rate before analysis (default 100; 0 keeps the rate)")
    p.add_argument("--trim", type=float, default=0.5, metavar="S",
                   help="seconds to drop at each end, where recorders click (default 0.5)")


def _detect(args):
    rec = _load(args)
    events = detect_events(
        rec, species=args.species, threshold=args.threshold,
        baseline_window_s=args.window, min_amplitude=args.min_amplitude,
    )
    return rec, classify_events(events, species=args.species)


def cmd_info(args) -> int:
    rec = _load(args)
    print(rec)
    print(f"channels : {', '.join(rec.ch_names)}")
    for ch in range(rec.n_channels):
        x = rec.data[ch]
        print(f"  {rec.ch_names[ch]}: min {x.min():.4g}  max {x.max():.4g}  mean {x.mean():.4g}")
    if rec.markers:
        shown = ", ".join(f"{m.label}@{m.time:.1f}s" for m in rec.markers[:12])
        more = f" (+{len(rec.markers) - 12} more)" if len(rec.markers) > 12 else ""
        print(f"markers  : {shown}{more}")
    return 0


def cmd_detect(args) -> int:
    rec, events = _detect(args)
    if args.json:
        json.dump(events.to_dicts(), sys.stdout, indent=1)
        print()
    else:
        sig = ", ".join(f"{s:.4g}" for s in events.noise_sigma)
        print(f"{rec}\nnoise sigma per channel: {sig}\n{len(events)} events")
        print(events.summary())
    if args.csv:
        events.to_csv(args.csv)
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        from .viz import plot_recording

        plot_recording(rec, events, title=args.file).savefig(args.plot, dpi=130)
        print(f"plot written to {args.plot}", file=sys.stderr)
    return 0


def cmd_features(args) -> int:
    rec = _load(args)
    rows = windowed_features(rec, window_s=args.window, channel=args.channel,
                             entropy=not args.fast)
    if not rows:
        print(f"recording is shorter than one {args.window:g} s window", file=sys.stderr)
        return 1
    keys = list(rows[0])
    out = open(args.csv, "w", encoding="utf-8") if args.csv else sys.stdout
    try:
        print(",".join(keys), file=out)
        for row in rows:
            print(",".join(f"{row[k]:.6g}" for k in keys), file=out)
    finally:
        if args.csv:
            out.close()
    return 0


def cmd_velocity(args) -> int:
    rec = _load(args)
    window = tuple(args.window) if args.window else None
    res = propagation_velocity(rec, args.distance_mm, window=window, method=args.method)
    print(f"lag             : {res['lag_s']:+.3f} s ({res['direction']})")
    print(f"velocity        : {res['velocity_mm_s']:.2f} mm/s over {res['distance_mm']:g} mm")
    print(f"amplitude ratio : {res['amplitude_ratio']:.2f} (downstream / upstream)")
    return 0


def cmd_simulate(args) -> int:
    rec, truth = simulate_recording(
        args.duration, args.fs, events=args.events, species=args.species,
        n_channels=args.channels, noise_rms=args.noise, seed=args.seed,
    )
    if args.out.lower().endswith(".wav"):
        io.write_wav(rec, args.out)
    else:
        io.write_csv(rec, args.out)
    print(f"wrote {args.out}: {rec}")
    for tr in truth:
        print(f"  ch{tr['channel']} {tr['kind']} onset {tr['onset_s']:.2f} s amplitude "
              f"{tr['amplitude']:.3g}")
    return 0


def cmd_demo(args) -> int:
    rec = datasets.load_sample("mimosa_tap")
    events = classify_events(detect_events(rec, species="mimosa"), species="mimosa")
    stim = rec.marker_times()
    print("A real Mimosa pudica recording: the leaf is tapped at "
          f"{stim[0]:.1f} s (Madariaga et al. 2024, CC BY 4.0).\n")
    print(events.summary())
    first = next(
        (e for e in events.where(channel=0) if e.onset_s >= stim[0] and e.label != "artifact"),
        None,
    )
    if first is not None:
        print(f"\nThe plant answered {first.onset_s - stim[0]:.2f} s after the tap with an "
              f"event {first.duration_s:.1f} s long, {first.snr:.0f} times the noise.")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        from .viz import plot_recording

        plot_recording(rec, events, title="Mimosa pudica, tap").savefig(args.plot, dpi=130)
        print(f"plot written to {args.plot}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="phytospike", description="Electrophysiology toolkit for plants."
    )
    ap.add_argument("--version", action="version", version=f"phytospike {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="summarise a recording")
    _add_input(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("detect", help="detect and measure events")
    _add_input(p)
    p.add_argument("--species", help="dionaea, mimosa or generic: sets time scales")
    p.add_argument("--threshold", type=float, default=5.0, help="noise sigmas (default 5)")
    p.add_argument("--window", type=float, help="baseline window in seconds")
    p.add_argument("--min-amplitude", type=float, default=0.0)
    p.add_argument("--json", action="store_true", help="print events as JSON")
    p.add_argument("--csv", help="also write the event table to this file")
    p.add_argument("--plot", help="also write a PNG of the recording with events")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("features", help="windowed electrome features as CSV")
    _add_input(p)
    p.add_argument("--window", type=float, default=60.0, help="window length in seconds")
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--fast", action="store_true", help="skip the slow entropy measures")
    p.add_argument("--csv", help="write to this file instead of standard output")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("velocity", help="conduction velocity between two electrodes")
    _add_input(p)
    p.add_argument("--distance-mm", type=float, help="electrode spacing")
    p.add_argument("--window", type=float, nargs=2, metavar=("T0", "T1"))
    p.add_argument("--method", choices=["halfmax", "xcorr"], default="halfmax")
    p.set_defaults(func=cmd_velocity)

    p = sub.add_parser("simulate", help="write a synthetic recording with known events")
    p.add_argument("out", help="output .wav or .csv")
    p.add_argument("--species", default="generic")
    p.add_argument("--duration", type=float, default=120.0)
    p.add_argument("--fs", type=float, default=100.0)
    p.add_argument("--events", type=int, default=3)
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("demo", help="analyse a bundled real Mimosa recording")
    p.add_argument("--plot", help="write a PNG")
    p.set_defaults(func=cmd_demo)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"phytospike: error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:  # e.g. piping into head
        return 0


if __name__ == "__main__":
    sys.exit(main())


