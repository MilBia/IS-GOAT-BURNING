"""Command line interface for the fire-rule evaluation harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from is_goat_burning.config import IgnoreRegion
from is_goat_burning.config import Settings
from tools.fire_rule_eval.features import ExtractOptions
from tools.fire_rule_eval.features import extract_features
from tools.fire_rule_eval.features import iter_check_frames
from tools.fire_rule_eval.flicker import extract_flicker_features
from tools.fire_rule_eval.flicker import iter_frames_30fps
from tools.fire_rule_eval.record import add_parser as add_record_parser
from tools.fire_rule_eval.report import load_clips
from tools.fire_rule_eval.report import render_markdown
from tools.fire_rule_eval.rules import FLICKER_RULES
from tools.fire_rule_eval.rules import RULES
from tools.fire_rule_eval.synth import SynthOptions
from tools.fire_rule_eval.synth import composite_video

VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".avi", ".mov", ".ogv"}


def _cmd_scan(args: argparse.Namespace) -> int:
    """Appends every video in a directory to a manifest (creating it if needed)."""
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"clips": []}
    known = {entry["path"] for entry in manifest["clips"]}
    added = 0
    for path in sorted(Path(args.dir).rglob("*")):
        if path.suffix.lower() not in VIDEO_SUFFIXES or str(path) in known:
            continue
        name = f"{args.group}__{path.stem}"
        manifest["clips"].append({"name": name, "path": str(path), "label": args.label, "group": args.group})
        added += 1
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"added {added} clips to {manifest_path}")
    return 0


def _parse_ignore_regions(raw: str | None) -> list[IgnoreRegion]:
    """Parses and validates ``--ignore-regions`` JSON using ``Settings.check_ignore_regions``."""
    if not raw:
        return []
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("--ignore-regions must be a JSON list of [x1, y1, x2, y2] rectangles")
    regions: list[IgnoreRegion] = []
    for idx, rect in enumerate(parsed):
        if not isinstance(rect, list | tuple) or len(rect) != 4:
            raise ValueError(f"--ignore-regions[{idx}] must have 4 coordinates [x1, y1, x2, y2]")
        regions.append((float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])))
    return Settings.check_ignore_regions(regions)


def _cmd_extract(args: argparse.Namespace) -> int:
    """Extracts per-check features for every clip in the manifest."""
    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    options = ExtractOptions(args.interval, args.start, args.max_checks, args.scale)
    ignore_regions = _parse_ignore_regions(args.ignore_regions)
    for entry in manifest["clips"]:
        if args.only and entry["name"] not in args.only:
            continue
        target = out_dir / f"{entry['name']}.npz"
        if args.skip_existing and target.exists():
            continue
        if not Path(entry["path"]).exists():  # e.g. `record --delete-video`: keep the stored features
            print(f"{entry['name']}: video missing, skipped", flush=True)
            continue
        started = time.time()
        features = extract_features(iter_check_frames(Path(entry["path"]), options), ignore_regions=ignore_regions)
        np.savez_compressed(target, **features)
        print(f"{entry['name']}: {len(features['t'])} checks in {time.time() - started:.0f}s", flush=True)
    return 0


def _extract_flicker_one(job: tuple[str, str, str, bool]) -> str:
    name, path, out, windowed = job
    cv2.setNumThreads(1)
    started = time.time()
    features = extract_flicker_features(iter_frames_30fps(Path(path)), windowed=windowed)
    if not len(features["t"]):
        raise ValueError(f"{name}: fewer than 31 frames decoded, nothing to store")
    target = Path(out) / f"{name}.npz"
    temporary = target.with_suffix(".tmp.npz")  # written aside and renamed: an interrupted run leaves no corrupt file
    np.savez_compressed(temporary, **features)
    temporary.replace(target)
    return f"{name}: {len(features['t'])} rows in {time.time() - started:.0f}s"


def _cmd_flicker(args: argparse.Namespace) -> int:
    """Extracts per-second flicker features (windowed reference and incremental) for manifest clips."""
    import multiprocessing

    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for entry in manifest["clips"]:
        if (args.only and entry["name"] not in args.only) or (
            args.skip_existing and (out_dir / f"{entry['name']}.npz").exists()
        ):
            continue
        if not Path(entry["path"]).exists():  # e.g. `record --delete-video`: keep the stored features
            print(f"{entry['name']}: video missing, skipped", flush=True)
            continue
        jobs.append((entry["name"], entry["path"], str(out_dir), not args.no_windowed))
    if not jobs:
        return 0  # an empty Pool still forks its workers (DeprecationWarning in a threaded process)
    # `fork`: the default start method on Python 3.14 (forkserver) hangs when run through `python -m`.
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for line in pool.imap_unordered(_extract_flicker_one, jobs):
            print(line, flush=True)
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    """Writes a synthetic positive clip."""
    options = SynthOptions(args.fraction, args.anchor_x, args.anchor_y, args.seconds, args.fire_start, args.onset)
    written = composite_video(Path(args.background), Path(args.fire), Path(args.out), options)
    print(f"wrote {written} frames to {args.out}")
    return 0


def _non_negative_float(raw: str) -> float:
    """Argparse type parser requiring a finite non-negative float."""
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not np.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"must be a finite non-negative number: {raw!r}")
    return value


def _cmd_report(args: argparse.Namespace) -> int:
    """Prints the Markdown report."""
    flicker_dir = Path(args.flicker) if args.flicker else None
    clips = load_clips(Path(args.manifest), Path(args.features), flicker_dir)
    if not clips:
        print("no clips with features found", file=sys.stderr)
        return 1
    print(
        render_markdown(
            clips,
            (*RULES, *FLICKER_RULES) if flicker_dir else RULES,
            detected_debounce_s=args.debounce,
            extinguished_debounce_s=args.extinguish_debounce,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser."""
    parser = argparse.ArgumentParser(prog="python -m tools.fire_rule_eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="add videos from a directory to a manifest")
    scan.add_argument("--dir", required=True)
    scan.add_argument("--label", required=True, choices=["pos", "neg", "neg_hard"])
    scan.add_argument("--group", required=True)
    scan.add_argument("--manifest", required=True)
    scan.set_defaults(func=_cmd_scan)

    extract = sub.add_parser("extract", help="compute per-check features for manifest clips")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--out", required=True)
    extract.add_argument("--interval", type=float, default=1.0, help="seconds between checks (default 1.0)")
    extract.add_argument("--start", type=float, default=0.0)
    extract.add_argument("--max-checks", type=int, default=None)
    extract.add_argument("--scale", type=float, default=1.0, help="resize factor; 1.0 keeps production parity")
    extract.add_argument(
        "--ignore-regions",
        default=None,
        help="JSON list of normalized [x1, y1, x2, y2] rectangles excluded from colour matching (#148)",
    )
    extract.add_argument("--only", nargs="*")
    extract.add_argument("--skip-existing", action="store_true")
    extract.set_defaults(func=_cmd_extract)

    flicker = sub.add_parser("flicker", help="compute per-second flicker features (30 fps, 480x270) for manifest clips")
    flicker.add_argument("--manifest", required=True)
    flicker.add_argument("--out", required=True)
    flicker.add_argument("--jobs", type=int, default=4)
    flicker.add_argument("--no-windowed", action="store_true", help="skip the slow windowed reference")
    flicker.add_argument("--only", nargs="*")
    flicker.add_argument("--skip-existing", action="store_true")
    flicker.set_defaults(func=_cmd_flicker)

    synth = sub.add_parser("synth", help="composite real flames onto a fire-free background (synthetic positive)")
    synth.add_argument("--background", required=True)
    synth.add_argument("--fire", required=True)
    synth.add_argument("--out", required=True)
    synth.add_argument("--fraction", type=float, default=0.01, help="flame area as a fraction of the frame")
    synth.add_argument("--anchor-x", type=float, default=0.52)
    synth.add_argument("--anchor-y", type=float, default=0.76)
    synth.add_argument("--seconds", type=float, default=20.0)
    synth.add_argument("--fire-start", type=float, default=0.0)
    synth.add_argument("--onset", type=float, default=0.0)
    synth.set_defaults(func=_cmd_synth)

    report = sub.add_parser("report", help="print recall / false-positive tables")
    report.add_argument("--manifest", required=True)
    report.add_argument("--features", required=True)
    report.add_argument("--flicker", help="directory from the `flicker` command; adds the flicker rules")
    report.add_argument(
        "--debounce",
        type=_non_negative_float,
        default=0.0,
        help="FIRE_DETECTED_DEBOUNCE_SECONDS to replay over steady checks (default 0.0)",
    )
    report.add_argument(
        "--extinguish-debounce",
        type=_non_negative_float,
        default=0.0,
        help="FIRE_EXTINGUISHED_DEBOUNCE_SECONDS to replay over steady checks (default 0.0)",
    )
    report.set_defaults(func=_cmd_report)

    add_record_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
