# fire_rule_eval

Offline harness for measuring the classical (colour + motion) fire rule on recorded video, built for
issues #104 and #105. It reuses the HSV range and blur settings of the production detector, so the numbers
describe what `CPUFireDetector` would do at the production check rate.

Videos are **not** kept in the repository. Pass directories on the command line.

## Workflow

```bash
export PYTHONPATH=.

# 1. Describe the data. Labels: pos (fire), neg (no fire), neg_hard (warm / flickering non-fire scenes).
python -m tools.fire_rule_eval scan --dir /data/events   --label neg      --group goat   --manifest manifest.json
python -m tools.fire_rule_eval scan --dir /data/fire     --label pos      --group fire   --manifest manifest.json
python -m tools.fire_rule_eval scan --dir /data/sunsets  --label neg_hard --group sunset --manifest manifest.json

# 2. (optional) synthetic positives: real flames composited onto a fire-free background.
python -m tools.fire_rule_eval synth --background bg.mp4 --fire flames.mp4 --fraction 0.01 --onset 5 --out synth_1pct.mp4

# 3. Heavy step, once per video: decode at the check rate and store per-check features (.npz).
python -m tools.fire_rule_eval extract --manifest manifest.json --out features/ --skip-existing

# 4. Cheap step, rerun freely: sweep rule parameters and print Markdown tables.
python -m tools.fire_rule_eval report --manifest manifest.json --features features/
# Optional (#130): replay production detected / extinguished debounce on top of the stored checks.
python -m tools.fire_rule_eval report --manifest manifest.json --features features/ --debounce 0.5 --extinguish-debounce 5.0
```

### Temporal flicker (#105, optional)

```bash
# 5. Per-second flicker features at 30 fps / 480x270: windowed reference and incremental version.
python -m tools.fire_rule_eval flicker --manifest manifest.json --out flicker/ --jobs 6 --skip-existing
python -m tools.fire_rule_eval report --manifest manifest.json --features features/ --flicker flicker/
```

With `--flicker`, only clips that have both feature sets are reported, the first 3 s are dropped (the incremental filters
settle) and the `flicker_*` rules plus an incremental-vs-windowed agreement table are added. The source must really be
~30 fps: clips recorded at 1 fps (frames repeat) show no flicker by construction. `--no-windowed` skips the slow reference.

### Recording negatives from the live stream (#109)

```bash
# One 10-minute clip per hour until Ctrl+C; features extracted right after each clip, video then deleted.
python -m tools.fire_rule_eval record --source "<YouTube URL of the goat stream>" \
    --out /data/live --manifest /data/live/manifest.json --features /data/live/features \
    --flicker /data/live/flicker --delete-video
```

Each clip resolves a fresh stream URL (resolved URLs expire) and is stream-copied with `ffmpeg -c copy` to
`<out>/<group>_<UTC YYYYmmddTHHMMSSZ>.mp4`, then appended to the manifest like `scan` would (`--label neg`, `--group goat`
by default). `--clip-seconds` (600) and `--interval-seconds` (3600, start to start) set the cadence; `--count N` stops after
N attempts. A failed clip (resolve, ffmpeg, feature step) is logged and skipped; a video is deleted only when every
requested feature step stored rows. Stream copy keeps the native ~30 fps: 1 fps would be enough for `extract`, but `flicker`
needs the real frame rate. `extract` / `flicker` skip manifest entries whose video is gone and keep their stored features;
`report` needs only the feature files; on a negatives-only manifest recall shows as `n/a` and the best point is the most
sensitive zero-alarm parameter.
Videos, manifests and features stay local (not in git); URLs are never logged, but the resolved (token-bearing) URL is
visible in the process list while ffmpeg runs, so record on a single-user host.

`extract` runs at native resolution (`--scale 1.0`) for parity with production; use `--scale` only for quick looks. Pass `--ignore-regions '[[x1,y1,x2,y2],...]'` to exclude normalized rectangles matching `FIRE_DETECTION_IGNORE_REGIONS` (#148).
Edit the manifest by hand to add `fire_from_s` / `fire_to_s` for positives where the fire is not visible for the whole clip.

## Rules

| Rule | Idea |
|---|---|
| `deployed` | Production before the first-check fix: warm AND motion(25) pixels > p x frame area. The first check after (re)start has no previous frame and counted colour only. |
| `skip_first` | As `deployed`, but never alarms on the first check. Equals current production. |
| `motion15`, `motion40` | `skip_first` with a different motion threshold. |
| `avg_motion` | Motion against the mean of the last 3 checks. |
| `area_relative` | Share of the warm region that moves, instead of share of the whole frame. |
| `tiled` | Maximum over an 8x4 tile grid of the warm-and-moving tile fraction. |
| `component`, `component_closed` | Largest connected warm-and-moving component. |
| `white_core` | Adds bright, desaturated moving pixels next to warm regions (white-hot flame cores). |
| `flicker_win`, `flicker_inc` | Warm pixels that flicker (std and mean crossings over 1 s) > p x frame area; windowed reference / incremental. |
| `flicker_rel` | Share of the warm region that flickers (incremental). |
| `area_or_flicker`, `area_or_flicker_rel`, `area_and_flicker` | `area_relative` combined with flicker (OR / AND). |

## Interpreting the report

* **Best operating point** = the most sensitive parameter with **zero** alarms on all negative checks.
  Recall is the mean over positive clips of the fraction of checks alarmed (steady state, first check dropped).
* The code default has `FIRE_DETECTED_DEBOUNCE_SECONDS=0`, so a single alarmed check triggers; pass `--debounce` / `--extinguish-debounce` to replay `StreamFireDetector`'s state machine (`Recall (in-fire)` and `Neg in-fire` include `--extinguish-debounce` hold time; ideal frame timestamps are used here, whereas production compares wall-clock `time.monotonic()`, so choose `D` midway between check intervals such as `0.5` s for 2 checks at 1 Hz).
* Per-clip negative counts always evaluate steady checks (`first == 0`) for consistency across modes.
* Synthetic positives are proxies. Report them separately from real footage.
* Small negative sets give optimistic false-positive estimates. Grow the negative pool before changing defaults.

## Tests

```bash
PYTHONPATH=. pytest tests/tools
```

`test_features_match_production_detector` guards parity with `CPUFireDetector`.
