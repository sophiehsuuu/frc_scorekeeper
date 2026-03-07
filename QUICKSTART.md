# FRC Scorekeeper - Quick Start

## Your Models
- `robot.pt` - Detects robots (YOLOv8m, 52MB)
- `fuels.pt` - Detects fuel balls (YOLOv8s, 22MB)

## Run the Pipeline

**Video required:** The pipeline needs a match video file. Use a path relative to the project root (e.g. `raw/week0final1.mp4`) or an absolute path to your `.mp4`.

**One line (works in PowerShell and Bash):**

```
python scripts/run_pipeline_dual_model.py --match_id week0final1 --video raw/week0final1.mp4 --cameras configs/cameras.json --layout einstein_reefscapes --rois configs/2026_field_rois.yaml --rules configs/2026_rules.yaml
```

**Multi-line (Bash/Linux/macOS only; use `` ` `` at end of line in PowerShell):**

```bash
python scripts/run_pipeline_dual_model.py \
  --match_id week0final1 \
  --video raw/week0final1.mp4 \
  --cameras configs/cameras.json \
  --layout einstein_reefscapes \
  --rois configs/2026_field_rois.yaml \
  --rules configs/2026_rules.yaml
```

- `--layout` must be a top-level key in `configs/cameras.json` (e.g. `einstein_reefscapes` or `week0_2026`).
- Models default to `robot.pt` and `fuels.pt` in the project root.
- **Step 0 (required):** The pipeline first requires the six team numbers (3 Red, 3 Blue). Enter them comma-separated (e.g. `1234,5678,9012` for Red). The lineup is saved to `outputs/identity/<match_id>_teams.json`. To provide them on the command line instead of being prompted: `--teams_red "1234,5678,9012" --teams_blue "3456,7890,1111"`. If a lineup file for this match already exists, the prompt is skipped.

**If robot detection is missing robots or has low accuracy**, try:
- `--imgsz 1280` — higher resolution (slower; helps distant/small robots).
- `--conf_robot 0.35` — lower threshold to catch more robots (may add false positives).
- `--conf_robot 0.5` or `0.55` — higher threshold if you see too many false robot boxes.

## Pipeline flows

There are two supported flows, controlled by `--flow`.

### Default: tracks-then-bind (`--flow tracks_then_bind`)

Detection + tracking → interactive bind on track IDs → events + summary.

- Press **L** during video playback to assign teams to each track ID; **Q** to quit.
- Use `--skip_tracks` to reuse existing tracks and go straight to bind.
- Use `--skip_bind` to skip binding (reuse existing `team_binding.json`) and go straight to events.
- Use `--no_with_bind` to run events+summary with no binding at all (scores will be 0).

### Detections-first (`--flow detections_first`) — maximum consistency

Guarantees every labeled robot detection gets a track ID, so no robot is ever "no track."

Flow: detection → bind on detection file → ByteTrack on same file → resolve → events + summary.

```bash
python scripts/run_pipeline_dual_model.py --match_id week1final1 --video raw/week1final1.mp4 --cameras configs/cameras.json --layout turkey --view top_fullfield --rois configs/turkey_field_rois.yaml --rules configs/2026_rules.yaml --flow detections_first
```

How it works:
1. **Detection** saved to `outputs/detections/<match_id>.jsonl`.
2. **Binding UI** loads detections from that file. Press **L** to snap to the nearest detection-file frame and label each robot box with its team. Press **Q** when done.
3. **ByteTrack** runs on the **same** detection file — every frame you labeled is in the stream, so every labeled robot gets a track ID.
4. **Resolver** (`resolve_detection_bindings.py`) matches each labeled box to the closest track by IoU and writes `team_binding.json`.
5. **Events + summary** run using the resolved `team_binding.json`.

Use `--skip_tracks` if the detection file already exists (skips step 1). Use `--skip_bind` if `detection_bindings.json` already exists (skips step 2).

## Outputs

All results saved to `outputs/`:
- `detections/` - Raw YOLO detections
- `tracks/` - Tracked objects with IDs
- `events/` - Scoring events
- `metrics/` - Team summaries
- `analytics/` - Advanced metrics

## Scripts

**Essential:**
- `run_pipeline_dual_model.py` - Run full pipeline (`--flow tracks_then_bind` or `--flow detections_first`)
- `bind_teams_checkpoints.py` - Assign team numbers to robot IDs (track or detection mode)
- `resolve_detection_bindings.py` - Resolve detection bindings to track IDs (step 4 of detections-first flow)
- `run_events_summary_only.py` - Re-run events+summary from existing tracks and binding
- `run_analytics.py` - Advanced per-robot metrics

**Utilities:**
- `draw_roi_polygons.py` - Define field regions
- `merge_robot_tracks.py` - Consolidate fragmented tracks
- `visualize_detections.py` - Preview detections

## Training

Upload `train_robot_colab.ipynb` to Google Colab to retrain the robot model.

## Regional / new field workflow

For a new venue (e.g. at regional), do **both** steps once per field; then run the full pipeline per match.

### 1. Label field: homography AND ROI

Each new field needs its own **homography** (pixel → field) and **ROI file** (hub, climb, etc.). If you only do one, scores will be wrong (e.g. balls never count as in hub).

**1a. Extract a frame** from a match or test video from that field:

```bash
python scripts/extract_frame.py --video raw/regional_match.mp4 --time_s 30 --out raw/regional_frame.png
```

**1b. Homography** – click 4 field corners in order (bottom-left, bottom-right, top-right, top-left). Writes to `configs/cameras.json` under your layout/view:

```bash
python src/field/homography_clicker.py --image raw/regional_frame.png --layout regional --view top_fullfield --out configs/cameras.json
```

**1c. ROIs** – define hub (and optional climb/starting) zones. **Drawing ROIs per field is more accurate** than the template: the template assumes a perfect 4‑point homography and standard field; at regionals, camera angle, lens distortion, or crop can make the template’s projected hubs misalign. Drawing on the same frame you used for homography matches what you see.

- **Recommended: draw ROIs per field** (best accuracy):

  ```bash
  python scripts/draw_roi_polygons.py --video raw/week1final1.mp4 --frame_time 30 --out configs/turkey_field_rois.yaml --fresh
  ```
  Use **--fresh** to start with no existing ROIs (ignore template file). If only part of the frame shows the field, add **--video_rect X Y W H** (e.g. `--video_rect 0 0 2546 906` for full turkey frame, or crop to the panel that has the field). Draw blue_hub, red_hub, then any climb/starting zones. Keys: **n** = next polygon, **u** = undo, **s** = save, **q** = quit.

- **Template (faster):** use if the field view is clean and your homography is excellent. Builds ROIs from cameras + template (same hub positions in field space). With strong camera perspective, template can be *more* consistent than drawing, because the pipeline and template both use the same homography for pixel→field.

  ```bash
  python scripts/create_field_rois_from_cameras.py --layout regional --view top_fullfield --cameras configs/cameras.json --template configs/2026_field_rois.yaml --out configs/regional_field_rois.yaml
  ```

### 2. Run full pipeline per match

Use the same `--layout`, `--view`, and `--rois` for every match at that field:

```bash
python scripts/run_pipeline_dual_model.py --match_id final1 --video raw/final1.mp4 --cameras configs/cameras.json --layout regional --view top_fullfield --rois configs/regional_field_rois.yaml --rules configs/2026_rules.yaml
```

You will be prompted for 3 Red + 3 Blue unless `outputs/identity/<match_id>_teams.json` exists. Use `--skip_tracks` to reuse existing tracks, `--skip_bind` to reuse binding.

---

## New field (e.g. Turkey) – same idea

Same as above: **homography then ROIs**, then pipeline.

**Extract frame → homography clicker → draw ROIs (recommended) or template → pipeline:**

```bash
python scripts/extract_frame.py --video raw/week1final1.mp4 --time_s 30 --out raw/week1final1_frame.png
python src/field/homography_clicker.py --image raw/week1final1_frame.png --layout turkey --view top_fullfield --out configs/cameras.json
```

Then either **draw ROIs** (recommended for accuracy) or use the template:

```bash
# Recommended: draw hubs (and climb/starting) on the same video; --fresh = start empty
python scripts/draw_roi_polygons.py --video raw/week1final1.mp4 --frame_time 30 --out configs/turkey_field_rois.yaml --fresh
# If only half the frame shows the field, add e.g. --video_rect 0 0 2546 453 (crop to that region)
# Or template only: create_field_rois_from_cameras.py --layout turkey --view top_fullfield --cameras configs/cameras.json --template configs/2026_field_rois.yaml --out configs/turkey_field_rois.yaml
```

Then run the pipeline with `--layout turkey --rois configs/turkey_field_rois.yaml`.

## Next Steps

1. Run pipeline on `week0final1.mp4`
2. Bind team IDs to robots
3. Review analytics output
