"""Evaluation of rules against labelled clips (recall and false-positive tables)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from tools.fire_rule_eval.rules import RULES
from tools.fire_rule_eval.rules import Features
from tools.fire_rule_eval.rules import Rule

POSITIVE = "pos"
HARD_NEGATIVE = "neg_hard"
NEGATIVE_LABELS = ("neg", HARD_NEGATIVE)


@dataclass(frozen=True)
class Clip:
    """A labelled clip with its stored features."""

    name: str
    label: str
    group: str
    features: Features

    @property
    def is_positive(self) -> bool:
        """Whether the clip contains fire."""
        return self.label == POSITIVE


FLICKER_SETTLE_S = 3.0  # the incremental filters need a few seconds to settle


def _merge_flicker(feats: Features, flicker: Features) -> Features | None:
    """Adds flicker columns to the colour + motion features.

    Check ``k`` of the colour + motion features (frame ``k * fps``) matches flicker row ``k - 1`` (flicker
    rows start at 1 s). Matching by index rather than by time keeps NTSC clips (29.97 fps) aligned.
    """
    if not len(feats["t"]) or not len(flicker["t"]):
        return None  # an undecodable clip stores an empty file
    spacing = np.diff(feats["t"])
    if abs(float(feats["t"][0])) > 0.05 or (len(spacing) and np.abs(spacing - 1.0).max() > 0.05):
        raise ValueError("flicker merging needs colour + motion features extracted with --interval 1 --start 0")
    count = min(len(feats["t"]) - 1, len(flicker["t"]))
    if count < 1:
        return None
    checks = np.arange(1, count + 1)
    wanted = checks >= FLICKER_SETTLE_S
    if not wanted.any():
        return None
    checks = checks[wanted]
    rows = {key: value[checks] for key, value in feats.items()}
    for key in ("flick_win", "flick_inc"):
        rows[key] = flicker[key][checks - 1]
    rows["fwarm"] = flicker["warm"][checks - 1]
    # The flicker counts are at 480x270 while ``area`` is at the extraction resolution: keep both.
    rows["flick_area"] = flicker["area"][checks - 1]
    return rows


def load_clips(manifest_path: Path, features_dir: Path, flicker_dir: Path | None = None) -> list[Clip]:
    """Loads clips listed in a manifest that have stored features.

    Positive clips are restricted to the ``fire_from_s`` / ``fire_to_s`` window when given and always
    drop their first check (no motion information), so recall reflects the steady state.

    Args:
        manifest_path: JSON manifest with a ``clips`` list.
        features_dir: Directory holding ``<name>.npz`` files from ``extract``.
        flicker_dir: Optional directory with ``<name>.npz`` files from ``flicker``; when given, only clips
            present there are loaded, the first seconds are dropped and flicker columns are added.

    Returns:
        Loaded clips (clips without features are skipped).
    """
    manifest = json.loads(manifest_path.read_text())
    clips: list[Clip] = []
    for entry in manifest["clips"]:
        npz = features_dir / f"{entry['name']}.npz"
        if not npz.exists():
            continue
        with np.load(npz) as data:
            feats = {key: data[key] for key in data.files}
        if flicker_dir is not None:
            flicker_npz = flicker_dir / f"{entry['name']}.npz"
            if not flicker_npz.exists():
                continue
            with np.load(flicker_npz) as data:
                merged = _merge_flicker(feats, {key: data[key] for key in data.files})
            if merged is None:
                continue
            feats = merged
        keep = np.ones(len(feats["t"]), dtype=bool)
        if entry["label"] == POSITIVE:
            keep &= feats["first"] == 0
            keep &= feats["t"] >= entry.get("fire_from_s", 0.0)
            keep &= feats["t"] <= entry.get("fire_to_s", float("inf"))
            feats = {key: value[keep] for key, value in feats.items()}
        if len(feats["t"]):
            clips.append(Clip(entry["name"], entry["label"], entry.get("group", entry["label"]), feats))
    return clips


@dataclass(frozen=True)
class Point:
    """Result of one rule at one parameter value."""

    param: float
    neg_alarm_checks: int
    neg_first_alarms: int
    hard_clips_alarmed: int
    hard_clips: int
    neg_checks: int
    neg_clips_alarmed: int
    neg_clips: int
    pos_recall: float
    pos_clips_detected: int
    pos_clips: int
    neg_events: int = 0
    pos_events: int = 0
    median_time_to_alert_s: float | None = None


def _step_debounce(
    t: float,
    fired: bool,
    in_fire: bool,
    start_t: float | None,
    end_t: float | None,
    detected_debounce_s: float,
    extinguished_debounce_s: float,
) -> tuple[bool, float | None, float | None, bool]:
    """Advances the single-step debounce state machine 1:1 with ``StreamFireDetector._handle_fire_detection``."""
    if fired:
        if in_fire:
            return True, None, None, False
        start_t = t if start_t is None else start_t
        if t - start_t >= detected_debounce_s - 1e-9:
            return True, None, None, True
        return False, start_t, None, False
    if not in_fire:
        return False, None, None, False
    end_t = t if end_t is None else end_t
    if t - end_t >= extinguished_debounce_s - 1e-9:
        return False, None, None, False
    return True, None, end_t, False


def apply_debounce(
    times: np.ndarray,
    alarms: np.ndarray,
    detected_debounce_s: float = 0.0,
    extinguished_debounce_s: float = 0.0,
) -> tuple[np.ndarray, int, float | None]:
    """Replays the ``StreamFireDetector`` debounce state machine over ordered check timestamps.

    Mirrors ``StreamFireDetector._handle_fire_detection``: the fire state begins once consecutive
    alarmed checks span at least ``detected_debounce_s`` and clears once consecutive non-alarmed
    checks span at least ``extinguished_debounce_s``.

    Args:
        times: Ordered check timestamps in seconds.
        alarms: Boolean per-check alarm decisions matching ``times``.
        detected_debounce_s: Minimum consecutive detection duration in seconds.
        extinguished_debounce_s: Minimum consecutive clear duration in seconds.

    Returns:
        ``(in_fire, events, first_alert_t)`` where ``in_fire`` is the boolean state per check,
        ``events`` counts fire-state entries, and ``first_alert_t`` is the first entry timestamp.
    """
    if detected_debounce_s < 0 or extinguished_debounce_s < 0:
        raise ValueError("debounce durations must be non-negative")
    if len(times) != len(alarms):
        raise ValueError("times and alarms must have equal length")

    states = np.zeros(len(alarms), dtype=bool)
    in_fire = False
    start_t: float | None = None
    end_t: float | None = None
    events = 0
    first_alert_t: float | None = None

    for idx, (t_val, fired) in enumerate(zip(times, alarms, strict=True)):
        t = float(t_val)
        in_fire, start_t, end_t, entered = _step_debounce(
            t,
            bool(fired),
            in_fire,
            start_t,
            end_t,
            detected_debounce_s,
            extinguished_debounce_s,
        )
        if entered:
            events += 1
            first_alert_t = t if first_alert_t is None else first_alert_t
        states[idx] = in_fire
    return states, events, first_alert_t


def _clip_alarm_states(
    clip: Clip,
    rule: Rule,
    param: float,
    detected_debounce_s: float = 0.0,
    extinguished_debounce_s: float = 0.0,
) -> tuple[np.ndarray, int, float | None]:
    """Returns steady-check states (full fire window for positives), event count, and first alert timestamp."""
    alarm = rule.decide(clip.features, param)
    if clip.is_positive:
        return apply_debounce(clip.features["t"], alarm, detected_debounce_s, extinguished_debounce_s)
    steady = clip.features["first"] == 0
    if not steady.any():
        return np.zeros(0, dtype=bool), 0, None
    return apply_debounce(clip.features["t"][steady], alarm[steady], detected_debounce_s, extinguished_debounce_s)


def evaluate(
    rule: Rule,
    param: float,
    clips: list[Clip],
    detected_debounce_s: float = 0.0,
    extinguished_debounce_s: float = 0.0,
) -> Point:
    """Evaluates one rule at one parameter value over all clips."""
    neg_alarms = neg_first = neg_checks = neg_clips_alarmed = neg_clips = neg_events = 0
    hard_alarmed = hard_clips = 0
    recalls: list[float] = []
    ttas: list[float] = []
    detected = pos_clips = pos_events = 0
    for clip in clips:
        alarm = rule.decide(clip.features, param)
        if clip.is_positive:
            pos_clips += 1
            states, events, first_t = apply_debounce(clip.features["t"], alarm, detected_debounce_s, extinguished_debounce_s)
            recalls.append(float(states.mean()))
            detected += int(states.any())
            pos_events += events
            if first_t is not None:
                ttas.append(first_t - float(clip.features["t"][0]))
        elif clip.label == HARD_NEGATIVE:
            hard_clips += 1
            steady = clip.features["first"] == 0
            if steady.any():
                states, _, _ = apply_debounce(
                    clip.features["t"][steady], alarm[steady], detected_debounce_s, extinguished_debounce_s
                )
                hard_alarmed += int(states.any())
        else:
            neg_clips += 1
            first = clip.features["first"] == 1
            steady = ~first
            neg_first += int((alarm & first).sum())
            neg_checks += int(steady.sum())
            if steady.any():
                states, events, _ = apply_debounce(
                    clip.features["t"][steady], alarm[steady], detected_debounce_s, extinguished_debounce_s
                )
                neg_alarms += int(states.sum())
                neg_clips_alarmed += int(states.any())
                neg_events += events
    recall = float(np.mean(recalls)) if recalls else float("nan")
    median_tta = float(np.median(ttas)) if ttas else None
    return Point(
        param,
        neg_alarms,
        neg_first,
        hard_alarmed,
        hard_clips,
        neg_checks,
        neg_clips_alarmed,
        neg_clips,
        recall,
        detected,
        pos_clips,
        neg_events=neg_events,
        pos_events=pos_events,
        median_time_to_alert_s=median_tta,
    )


def sweep(
    rule: Rule,
    clips: list[Clip],
    detected_debounce_s: float = 0.0,
    extinguished_debounce_s: float = 0.0,
) -> list[Point]:
    """Evaluates a rule over its whole parameter grid."""
    return [evaluate(rule, p, clips, detected_debounce_s, extinguished_debounce_s) for p in rule.grid]


def best_safe_point(points: list[Point]) -> Point | None:
    """Returns the point with the highest recall among those with zero negative alarms.

    Ties are broken towards the most conservative parameter that attains the same recall, which leaves
    the largest margin to the false-positive region. Without positive clips (recall is NaN) it returns
    the most sensitive (smallest) zero-alarm parameter, so negatives-only manifests still report.
    """
    safe = [p for p in points if p.neg_alarm_checks == 0]
    if not safe:
        return None
    if np.isnan(safe[0].pos_recall):
        return safe[0]
    best = max(p.pos_recall for p in safe)
    candidates = [p for p in safe if p.pos_recall >= best - 1e-12]
    return candidates[len(candidates) // 2]


def margin_to_first_false_alarm(point: Point, points: list[Point]) -> float | None:
    """Ratio between the parameter that first alarms on negatives and the chosen parameter.

    For rules where a larger parameter is more conservative, values above 1 mean headroom is on the
    sensitive side.
    """
    alarming = [p.param for p in points if p.neg_alarm_checks > 0]
    if not alarming:
        return None
    return point.param / max(alarming)


HEADROOM = 2.0


def _recall(value: float) -> str:
    """Formats a recall, ``n/a`` when there are no positive clips."""
    return "n/a" if np.isnan(value) else f"{value:.2f}"


def headroom_recall(points: list[Point], factor: float) -> str:
    """Recall at the first grid value at least ``factor`` times the largest value that alarms on negatives."""
    alarming = [p.param for p in points if p.neg_alarm_checks > 0]
    if not alarming:
        return "n/a"
    target = factor * max(alarming)
    robust = [p for p in points if p.param >= target and p.neg_alarm_checks == 0]
    if not robust:
        return "out of grid"
    return f"{_recall(robust[0].pos_recall)} (p={robust[0].param:.4g})"


AGREEMENT_THRESHOLDS = (0.0005, 0.001, 0.002, 0.005, 0.01)


def render_flicker_agreement(clips: list[Clip]) -> str:
    """Compares the incremental flicker feature with the windowed reference over all checks."""
    win = np.concatenate([c.features["flick_win"] / c.features["flick_area"] for c in clips])
    inc = np.concatenate([c.features["flick_inc"] / c.features["flick_area"] for c in clips])
    both = (win > 0) & (inc > 0)
    pearson = float(np.corrcoef(win, inc)[0, 1]) if win.std() > 0 and inc.std() > 0 else float("nan")
    ranks = np.corrcoef(np.argsort(np.argsort(win)), np.argsort(np.argsort(inc)))[0, 1]
    ratio = float(np.median(inc[both] / win[both])) if both.any() else float("nan")
    lines = [
        "### Incremental vs windowed flicker feature\n",
        f"Checks: {len(win)}; Pearson r = {pearson:.3f}; rank correlation = {float(ranks):.3f}; "
        f"median ratio incremental/windowed over checks where both are non-zero = {ratio:.2f}\n",
        "| Threshold (share of frame) | Both | Windowed only | Incremental only |",
        "|---|---|---|---|",
    ]
    for threshold in AGREEMENT_THRESHOLDS:
        a, b = win > threshold, inc > threshold
        lines.append(f"| {threshold:g} | {int((a & b).sum())} | {int((a & ~b).sum())} | {int((b & ~a).sum())} |")
    return "\n".join(lines) + "\n"


def _usable_rules(clips: list[Clip], rules: tuple[Rule, ...] | list[Rule]) -> list[Rule]:
    """Drops ``flicker_win`` when the windowed reference was not computed (stored as -1)."""
    no_reference = any((c.features.get("flick_win", np.zeros(1)) < 0).any() for c in clips)
    return [rule for rule in rules if not (no_reference and rule.name == "flicker_win")]


def _format_tta(value: float | None) -> str:
    """Formats median time to alert in seconds, ``n/a`` when no clip fired."""
    return "n/a" if value is None else f"{value:.1f}s"


def render_markdown(
    clips: list[Clip],
    rules: tuple[Rule, ...] | list[Rule] = RULES,
    detected_debounce_s: float = 0.0,
    extinguished_debounce_s: float = 0.0,
) -> str:
    """Builds the full Markdown report."""
    lines: list[str] = []
    pos = [c for c in clips if c.is_positive]
    neg = [c for c in clips if not c.is_positive]
    lines.append(f"Clips: {len(pos)} positive, {len(neg)} negative; checks: {sum(len(c.features['t']) for c in clips)}\n")
    debounced = detected_debounce_s > 0.0 or extinguished_debounce_s > 0.0
    if debounced:
        lines.append(f"Debounce: detected={detected_debounce_s:g}s, extinguished={extinguished_debounce_s:g}s\n")

    lines.append("### Best operating point per rule (zero steady-state alarms on target-scene negatives)\n")
    lines.append(
        "Negatives (`neg`) = target scene. Steady-state alarms exclude the first check after a (re)start, reported separately. "
        "`neg_hard` clips are warm/flickering non-fire scenes and are only counted, not used to pick the point.\n"
    )
    if debounced:
        lines.append(
            "With debounce active, `Recall (in-fire)` and `Neg in-fire` count checks in the fire state "
            "(including `--extinguish-debounce` hold time), not raw per-check alarms.\n"
        )
        lines.append(
            "| Rule | Param | Recall (in-fire) | Clips detected | Neg in-fire | First-check alarms | Margin | "
            "Recall @2x | Hard neg | Median TTA | Pos events |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    else:
        lines.append(
            "| Rule | Param | Recall | Clips detected | Neg alarms | First-check alarms | Margin | Recall @2x | Hard neg |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
    details: dict[str, tuple[Rule, Point]] = {}
    for rule in _usable_rules(clips, rules):
        points = sweep(rule, clips, detected_debounce_s, extinguished_debounce_s)
        best = best_safe_point(points)
        if best is None:
            empty_tail = " - | - |" if debounced else ""
            lines.append(f"| {rule.name} | - | no safe point | - | - | - | - | - | - |{empty_tail}")
            continue
        details[rule.name] = (rule, best)
        margin = margin_to_first_false_alarm(best, points)
        margin_text = "no false alarm in grid" if margin is None else f"x{margin:.2f}"
        row = (
            f"| {rule.name} | {best.param:.4g} | {_recall(best.pos_recall)} | {best.pos_clips_detected}/{best.pos_clips} | "
            f"{best.neg_alarm_checks}/{best.neg_checks} | {best.neg_first_alarms}/{best.neg_clips} | {margin_text} | "
            f"{headroom_recall(points, HEADROOM)} | {best.hard_clips_alarmed}/{best.hard_clips} |"
        )
        if debounced:
            row += f" {_format_tta(best.median_time_to_alert_s)} | {best.pos_events} |"
        lines.append(row)

    if all("flick_win" in c.features and (c.features["flick_win"] >= 0).all() for c in clips):
        lines.append("")
        lines.append(render_flicker_agreement(clips))

    production = next(r for r in RULES if r.name == "deployed")
    prod = evaluate(
        production,
        production.production_value or 0.1,
        clips,
        detected_debounce_s,
        extinguished_debounce_s,
    )
    events_note = f"; {prod.neg_events} debounced negative events" if debounced else ""
    lines.append(
        f"\n### Production default (`deployed`, p={production.production_value})\n\n"
        f"Positive recall {_recall(prod.pos_recall)} ({prod.pos_clips_detected}/{prod.pos_clips} clips detected); "
        f"steady-state negative alarms {prod.neg_alarm_checks}/{prod.neg_checks} checks "
        f"in {prod.neg_clips_alarmed}/{prod.neg_clips} clips{events_note}; "
        f"first-check (colour only) alarms {prod.neg_first_alarms}/{prod.neg_clips} clips; "
        f"hard negatives alarmed {prod.hard_clips_alarmed}/{prod.hard_clips} clips.\n"
    )

    per_clip_kind = "in-fire steady checks" if debounced else "steady checks alarmed"
    lines.append(
        f"### Per-clip detection ({per_clip_kind} / steady checks; "
        "full fire window for positives) at each rule's best safe point\n"
    )
    names = list(details)
    lines.append("| Clip | Label | Group | " + " | ".join(names) + " |")
    lines.append("|---|---|---|" + "---|" * len(names))
    for clip in clips:
        cells = []
        for name in names:
            rule, point = details[name]
            alarm, _, _ = _clip_alarm_states(clip, rule, point.param, detected_debounce_s, extinguished_debounce_s)
            cells.append(f"{int(alarm.sum())}/{len(alarm)}")
        lines.append(f"| {clip.name} | {clip.label} | {clip.group} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
