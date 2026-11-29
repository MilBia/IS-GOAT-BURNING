"""Tests for the fire-rule evaluation harness (issue #104)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from is_goat_burning.fire_detection.detector_core import DEFAULT_LOWER_HSV_FIRE
from is_goat_burning.fire_detection.detector_core import DEFAULT_UPPER_HSV_FIRE
from is_goat_burning.fire_detection.detectors import CPUFireDetector
from tools.fire_rule_eval.__main__ import main
from tools.fire_rule_eval.features import ExtractOptions
from tools.fire_rule_eval.features import extract_features
from tools.fire_rule_eval.features import iter_check_frames
from tools.fire_rule_eval.report import Clip
from tools.fire_rule_eval.report import best_safe_point
from tools.fire_rule_eval.report import evaluate
from tools.fire_rule_eval.report import load_clips
from tools.fire_rule_eval.report import render_markdown
from tools.fire_rule_eval.report import sweep
from tools.fire_rule_eval.rules import RULES
from tools.fire_rule_eval.rules import RULES_BY_NAME

HEIGHT, WIDTH = 240, 320
FIRE_BGR = (0, 200, 255)


def _frame(x: int, width: int = 80, colour: tuple[int, int, int] = FIRE_BGR) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), 20, dtype=np.uint8)
    frame[60:180, x : x + width] = colour
    return frame


def _detector(margin: int) -> CPUFireDetector:
    return CPUFireDetector(margin=margin, lower=DEFAULT_LOWER_HSV_FIRE, upper=DEFAULT_UPPER_HSV_FIRE, motion_threshold=25)


def test_features_match_production_detector() -> None:
    """Extracted features must agree with ``CPUFireDetector`` pixel-for-pixel.

    The first check is excluded: production no longer alarms on it (``skip_first`` rule), while the
    ``deployed`` rule keeps the earlier colour-only behaviour so old results stay reproducible.
    """
    frames = [_frame(20), _frame(60), _frame(100)]
    feats = extract_features(iter(enumerate(frames)))

    assert bool(_detector(0)._detect_logic(frames[0])[0]) is False  # no baseline, no alarm

    for index, frame in enumerate(frames):
        if index == 0:
            continue
        count = feats["wm25"][index]
        assert count > 0
        for margin, expected in ((count - 1, True), (count, False)):
            detector = _detector(margin)
            for earlier in frames[:index]:
                detector._detect_logic(earlier)
            fire, _ = detector._detect_logic(frame)
            assert bool(fire) is expected, (index, margin)


def test_first_check_is_colour_only_and_flagged() -> None:
    feats = extract_features(iter(enumerate([_frame(20), _frame(20)])))
    assert feats["first"].tolist() == [1, 0]
    assert feats["wm25"][0] == feats["warm"][0] > 0
    assert feats["wm25"][1] == 0  # static scene: no motion on the second check


def test_deployed_rule_alarms_on_first_check_but_skip_first_does_not() -> None:
    feats = extract_features(iter(enumerate([_frame(20), _frame(20)])))
    fraction = 0.1  # the fire block covers ~25 % of the frame
    assert RULES_BY_NAME["deployed"].decide(feats, fraction).tolist() == [True, False]
    assert RULES_BY_NAME["skip_first"].decide(feats, fraction).tolist() == [False, False]


def test_moving_fire_is_detected_by_every_non_deployed_rule() -> None:
    frames = [_frame(20 + 40 * i, width=60) for i in range(4)]
    feats = extract_features(iter(enumerate(frames)))
    for name in ("skip_first", "motion15", "motion40", "avg_motion", "area_relative", "tiled", "component", "component_closed"):
        rule = RULES_BY_NAME[name]
        alarms = rule.decide(feats, rule.grid[0])
        assert not alarms[0], name
        assert alarms[1:].any(), name


def test_static_scene_never_alarms_after_first_check() -> None:
    feats = extract_features(iter(enumerate([_frame(20)] * 5)))
    for rule in RULES:
        if rule.name == "deployed":
            continue
        assert not rule.decide(feats, rule.grid[0]).any(), rule.name


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 5.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    for frame in frames:
        writer.write(frame)
    writer.release()


def test_iter_check_frames_samples_at_interval(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _write_video(video, [_frame(20 + i) for i in range(20)], fps=5.0)  # 4 s
    times = [t for t, _ in iter_check_frames(video, ExtractOptions(check_interval_s=1.0))]
    assert times == pytest.approx([0.0, 1.0, 2.0, 3.0])


def test_best_safe_point_prefers_zero_false_alarms() -> None:
    static = extract_features(iter(enumerate([_frame(20)] * 6)))
    moving = extract_features(iter(enumerate([_frame(10 + 30 * i, width=60) for i in range(6)])))
    clips = [Clip("neg", "neg", "g", static), Clip("pos", "pos", "g", {k: v[1:] for k, v in moving.items()})]
    rule = RULES_BY_NAME["skip_first"]
    best = best_safe_point(sweep(rule, clips))
    assert best is not None
    assert best.neg_alarm_checks == 0
    assert best.pos_recall > 0
    assert evaluate(rule, rule.grid[0], clips).pos_clips == 1


def test_report_without_positive_clips() -> None:
    """A negatives-only manifest (#205) picks the most sensitive zero-alarm point and shows recall as n/a."""
    static = extract_features(iter(enumerate([_frame(20)] * 6)))
    moving = extract_features(iter(enumerate([_frame(10 + 30 * i, width=60) for i in range(6)])))
    clips = [Clip("static", "neg", "g", static), Clip("moving", "neg", "g", moving)]
    rule = RULES_BY_NAME["skip_first"]
    points = sweep(rule, clips)
    best = best_safe_point(points)
    assert best is not None
    assert best.neg_alarm_checks == 0
    assert best.param == min(p.param for p in points if p.neg_alarm_checks == 0)
    assert best.param > rule.grid[0]  # the moving negative alarms at the sensitive end of the grid

    report = render_markdown(clips)
    assert "Clips: 0 positive, 2 negative" in report
    assert f"| skip_first | {best.param:.4g} | n/a | 0/0 |" in report
    assert "Positive recall n/a (0/0 clips detected)" in report
    assert "nan" not in report


def test_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    neg_dir, pos_dir = tmp_path / "neg", tmp_path / "pos"
    neg_dir.mkdir()
    pos_dir.mkdir()
    _write_video(neg_dir / "static.mp4", [_frame(20)] * 20)
    _write_video(pos_dir / "moving.mp4", [_frame(10 + 6 * i, width=60) for i in range(20)])
    manifest, feats = tmp_path / "manifest.json", tmp_path / "feats"

    assert main(["scan", "--dir", str(neg_dir), "--label", "neg", "--group", "static", "--manifest", str(manifest)]) == 0
    assert main(["scan", "--dir", str(pos_dir), "--label", "pos", "--group", "moving", "--manifest", str(manifest)]) == 0
    assert len(json.loads(manifest.read_text())["clips"]) == 2
    assert main(["extract", "--manifest", str(manifest), "--out", str(feats)]) == 0
    assert main(["report", "--manifest", str(manifest), "--features", str(feats)]) == 0

    output = capsys.readouterr().out
    assert "Best operating point per rule" in output
    assert "Production default" in output
    clips = load_clips(manifest, feats)
    assert {c.label for c in clips} == {"neg", "pos"}
    assert "static__static" in render_markdown(clips)


def test_synth_composite_adds_flame_area(tmp_path: Path) -> None:
    from tools.fire_rule_eval.synth import SynthOptions
    from tools.fire_rule_eval.synth import composite_video

    background, fire, out = tmp_path / "bg.mp4", tmp_path / "fire.mp4", tmp_path / "out.mp4"
    _write_video(background, [np.full((HEIGHT, WIDTH, 3), 40, dtype=np.uint8)] * 15, fps=5.0)
    flame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    flame[40:200, 100:220] = FIRE_BGR
    _write_video(fire, [flame] * 15, fps=5.0)

    written = composite_video(background, fire, out, SynthOptions(fraction=0.05, seconds=3.0, anchor_x=0.5, anchor_y=0.9))
    assert written == 15
    feats = extract_features(iter_check_frames(out, ExtractOptions(check_interval_s=1.0)))
    share = feats["warm"] / feats["area"]
    assert 0.02 < float(share.mean()) < 0.1  # close to the requested 5 % (lossy codec, soft edges)


def test_extract_features_with_ignore_regions_matches_detector(tmp_path: Path) -> None:
    """``extract_features`` and ``CPUFireDetector`` must agree when ignore regions are set."""
    frames = [_frame(20), _frame(200), _frame(20)]  # x=200..280 falls inside [0.5, 0, 1, 1]
    regions = [(0.5, 0.0, 1.0, 1.0)]
    feats = extract_features(iter(enumerate(frames)), ignore_regions=regions)

    assert feats["warm"][1] == 0
    assert feats["wm25"][1] == 0

    detector = CPUFireDetector(
        margin=0,
        lower=DEFAULT_LOWER_HSV_FIRE,
        upper=DEFAULT_UPPER_HSV_FIRE,
        motion_threshold=25,
        relative_threshold=0.23,
        ignore_regions=regions,
    )
    detector_results = [bool((detector._detect_logic(f))[0]) for f in frames]
    rule_results = RULES_BY_NAME["area_relative"].decide(feats, 0.23).tolist()
    assert detector_results == [False, False, True]
    assert rule_results == detector_results

    # Also verify CLI --ignore-regions parses, validates, and writes masked features.
    vid_dir = tmp_path / "vids"
    vid_dir.mkdir()
    _write_video(vid_dir / "right_only.mp4", [_frame(200, width=60) for _ in range(10)])
    manifest, feats_dir = tmp_path / "manifest.json", tmp_path / "feats"
    assert main(["scan", "--dir", str(vid_dir), "--label", "neg", "--group", "g", "--manifest", str(manifest)]) == 0
    assert (
        main(
            [
                "extract",
                "--manifest",
                str(manifest),
                "--out",
                str(feats_dir),
                "--ignore-regions",
                "[[0.5, 0.0, 1.0, 1.0]]",
            ]
        )
        == 0
    )
    stored = np.load(feats_dir / "g__right_only.npz")
    assert (stored["warm"] == 0).all()


@pytest.mark.asyncio
async def test_apply_debounce_matches_stream_fire_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    """``apply_debounce`` must match ``StreamFireDetector._handle_fire_detection`` state-for-state."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from is_goat_burning.fire_detection.detector_core import StreamFireDetector
    from tools.fire_rule_eval.report import apply_debounce

    times = np.arange(15, dtype=np.float64)
    # 1s spike (ignored at D=1), 3s burn (enters at t=4), 1s gap (<E=2, held), 2s clear (>=E=2, exits), re-entry (t=12)
    alarms = np.array([False, True, False, True, True, True, False, True, False, False, False, True, True, True, False])
    now = [0.0]

    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr("is_goat_burning.fire_detection.detector_core.settings.fire_detected_debounce_seconds", 1.0)
    monkeypatch.setattr("is_goat_burning.fire_detection.detector_core.settings.fire_extinguished_debounce_seconds", 2.0)

    on_fire = AsyncMock()
    on_ext = AsyncMock()
    detector = StreamFireDetector(on_fire, video_output=False, checks_per_second=1.0, on_extinguished_action=on_ext)
    detector.fire_detector = SimpleNamespace(last_result_inconclusive=False, last_result_unverified=False)

    prod_states = []
    for t_val, fired in zip(times, alarms, strict=True):
        now[0] = float(t_val)
        await detector._handle_fire_detection(bool(fired))
        prod_states.append(detector.fire_is_currently_detected)

    eval_states, events, first_t = apply_debounce(times, alarms, detected_debounce_s=1.0, extinguished_debounce_s=2.0)
    assert eval_states.tolist() == prod_states
    assert events == on_fire.await_count == 2
    assert first_t == 4.0


def test_apply_debounce_rejects_negative_durations() -> None:
    from tools.fire_rule_eval.report import apply_debounce

    with pytest.raises(ValueError, match="non-negative"):
        apply_debounce(np.array([0.0]), np.array([True]), detected_debounce_s=-0.5)
    with pytest.raises(ValueError, match="non-negative"):
        apply_debounce(np.array([0.0]), np.array([True]), extinguished_debounce_s=-1.0)


def test_report_with_debounce_filters_single_check_negatives_and_tracks_tta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--debounce`` drops isolated 1-check false alarms, preserves sustained fires, and reports Median TTA."""
    n = 8
    area = HEIGHT * WIDTH
    warm = np.full(n, int(0.05 * area), dtype=np.int64)
    first = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    t = np.arange(n, dtype=np.float64)

    # Neg clip has an isolated single-check burst at t=3 (AR=0.40) and another isolated spike at t=6 (AR=0.35).
    neg_wm25 = np.zeros(n, dtype=np.int64)
    neg_wm25[3] = int(0.40 * warm[3])
    neg_wm25[6] = int(0.35 * warm[6])
    neg_feats = {
        "t": t,
        "area": np.full(n, area, dtype=np.int64),
        "first": first,
        "warm": warm,
        "wm15": neg_wm25,
        "wm25": neg_wm25,
        "wm40": neg_wm25,
        "tile_warm": np.zeros((n, 32), dtype=np.float32),
        "tile_wm25": np.zeros((n, 32), dtype=np.float32),
        "cc_max": np.zeros(n, dtype=np.int64),
        "cc_close_max": np.zeros(n, dtype=np.int64),
        "wm_avg25": neg_wm25,
        "white_wm25": np.zeros(n, dtype=np.int64),
    }

    # Pos clip (stored post-first, matching load_clips behavior) starts burning continuously from index 2 (t=3.0).
    pos_t = np.arange(1, n, dtype=np.float64)
    pos_wm25 = np.zeros(n - 1, dtype=np.int64)
    pos_wm25[2:] = int(0.40 * warm[0])
    pos_feats = {
        "t": pos_t,
        "area": np.full(n - 1, area, dtype=np.int64),
        "first": np.zeros(n - 1, dtype=np.int64),
        "warm": warm[1:],
        "wm15": pos_wm25,
        "wm25": pos_wm25,
        "wm40": pos_wm25,
        "tile_warm": np.zeros((n - 1, 32), dtype=np.float32),
        "tile_wm25": np.zeros((n - 1, 32), dtype=np.float32),
        "cc_max": np.zeros(n - 1, dtype=np.int64),
        "cc_close_max": np.zeros(n - 1, dtype=np.int64),
        "wm_avg25": pos_wm25,
        "white_wm25": np.zeros(n - 1, dtype=np.int64),
    }

    feats_dir = tmp_path / "feats"
    feats_dir.mkdir()
    np.savez_compressed(feats_dir / "neg_spike.npz", **neg_feats)
    np.savez_compressed(feats_dir / "pos_burn.npz", **pos_feats)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "clips": [
                    {"name": "neg_spike", "path": str(tmp_path / "neg.mp4"), "label": "neg", "group": "g"},
                    {"name": "pos_burn", "path": str(tmp_path / "pos.mp4"), "label": "pos", "group": "g"},
                ]
            }
        )
    )

    clips = load_clips(manifest, feats_dir)
    ar_rule = RULES_BY_NAME["area_relative"]
    raw_pt = evaluate(ar_rule, 0.23, clips, detected_debounce_s=0.0)
    deb_pt = evaluate(ar_rule, 0.23, clips, detected_debounce_s=1.0, extinguished_debounce_s=5.0)
    assert raw_pt.neg_alarm_checks == 2
    assert deb_pt.neg_alarm_checks == 0
    assert deb_pt.neg_events == 0
    assert deb_pt.pos_clips_detected == 1
    assert deb_pt.pos_events == 1
    assert deb_pt.median_time_to_alert_s == pytest.approx(3.0)  # alerted at t=4.0, 3.0 s after steady start t=1.0

    rc = main(
        [
            "report",
            "--manifest",
            str(manifest),
            "--features",
            str(feats_dir),
            "--debounce",
            "1.0",
            "--extinguish-debounce",
            "5.0",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Debounce: detected=1s, extinguished=5s" in out
    assert "Recall (in-fire)" in out
    assert "Neg in-fire" in out
    assert "Median TTA" in out
    assert "| neg_spike | neg | g |" in out
    assert "0/7" in out

    # Non-debounced per-clip negative counts must also use the steady-check denominator (7, not 8).
    raw_report = render_markdown(clips)
    raw_neg_row = next(line for line in raw_report.splitlines() if "| neg_spike |" in line)
    assert "0/7" in raw_neg_row or "2/7" in raw_neg_row
    assert "/8" not in raw_neg_row


def test_report_cli_rejects_negative_debounce() -> None:
    """Negative --debounce or --extinguish-debounce fails cleanly via argparse (SystemExit)."""
    with pytest.raises(SystemExit) as exc_info:
        main(["report", "--manifest", "m.json", "--features", "f", "--debounce", "-0.5"])
    assert exc_info.value.code != 0
    with pytest.raises(SystemExit) as exc_info_ext:
        main(["report", "--manifest", "m.json", "--features", "f", "--extinguish-debounce", "nan"])
    assert exc_info_ext.value.code != 0
