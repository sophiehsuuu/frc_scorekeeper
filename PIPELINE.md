# FRC Scorekeeper Pipeline

Clean, production-ready pipeline for FRC 2026 match analysis.

## Models

- `robot.pt` (52MB) - Robot detection model (YOLOv8m)
- `fuels.pt` (22MB) - Fuel ball detection model (YOLOv8s)

## Core Pipeline Scripts

### 1. Detection
```bash
python src/detection/dual_model_infer.py \
  --video data/videos/match.mp4 \
  --robot_model robot.pt \
  --fuel_model fuels.pt \
  --out outputs/detections/match.jsonl
```

### 2. Tracking
```bash
python src/tracking/bytetrack.py \
  --detections outputs/detections/match.jsonl \
  --out outputs/tracks/match.jsonl
```

### 3. Track Consolidation (Optional)
```bash
python scripts/merge_robot_tracks.py \
  --tracks outputs/tracks/match.jsonl \
  --out outputs/tracks/match_merged.jsonl
```

### 4. Field Coordinates
```bash
python scripts/tracks_to_field.py \
  --tracks outputs/tracks/match.jsonl \
  --cameras configs/cameras.json \
  --layout YOUR_LAYOUT \
  --view top_fullfield \
  --out outputs/tracks/match_field.jsonl
```

### 5. Zone Detection
```bash
python scripts/zone_hits.py \
  --tracks_field outputs/tracks/match_field.jsonl \
  --rois configs/2026_field_rois.yaml \
  --out outputs/zones/match_zones.csv
```

### 6. Event Building
```bash
python scripts/events_from_jsonl.py \
  --tracks outputs/tracks/match.jsonl \
  --detections outputs/detections/match.jsonl \
  --zone_hits outputs/zones/match_zones.csv \
  --out outputs/events/match.jsonl
```

### 7. Analytics
```bash
python scripts/run_analytics.py \
  --tracks outputs/tracks/match.jsonl \
  --out outputs/analytics/match_analytics.json
```

### 8. Team Binding
```bash
python scripts/bind_teams_checkpoints.py \
  --tracks_jsonl outputs/tracks/match.jsonl \
  --video data/videos/match.mp4 \
  --out outputs/tracks/match_teams.json
```

### 9. Summary
```bash
python scripts/summarize_events.py \
  --events_csv outputs/events/match.csv \
  --out_csv outputs/metrics/match_summary.csv \
  --rules configs/2026_rules.yaml
```

### 10. Visualization video
Render an MP4 with robot tracks, fuel tracks, and SCORE_hub events overlaid on the match video. Run after tracks and events exist.

**PowerShell:**
```powershell
python scripts/visualize_fuel_attribution.py `
  --video raw/week1final1.mp4 `
  --tracks outputs/tracks/week1final1.jsonl `
  --events_jsonl outputs/events/week1final1.jsonl `
  --out outputs/viz/week1final1_viz.mp4 `
  --start_s 0 `
  --duration_s 60
```

**Bash / one-line (any shell):**
```bash
python scripts/visualize_fuel_attribution.py --video raw/week1final1.mp4 --tracks outputs/tracks/week1final1.jsonl --events_jsonl outputs/events/week1final1.jsonl --out outputs/viz/week1final1_viz.mp4 --start_s 0 --duration_s 60
```
- Omit `--start_s` / `--duration_s` or set `--duration_s` to the full match length to visualize the entire video.
- Example (10s clip from 60s): `--start_s 60 --duration_s 10` → `outputs/viz/week1final1_debug_60_70.mp4`.

## All-in-One Pipeline

```bash
python scripts/run_pipeline_dual_model.py \
  --match_id week0final1 \
  --video data/videos/week0final1.mp4 \
  --cameras configs/cameras.json \
  --layout YOUR_LAYOUT \
  --rois configs/2026_field_rois.yaml \
  --rules configs/2026_rules.yaml \
  --stride 1
```
- `--stride 1` processes every frame (default is 3, i.e. every 3rd frame). Use stride 1 for higher event/scoring density; detection and tracking take about 3× longer.

## Utility Scripts

- `scripts/draw_roi_polygons.py` - Define field ROIs (hub, zones)
- `scripts/visualize_fuel_attribution.py` - Render MP4 with tracks + events overlay (see step 10)
- `scripts/visualize_detections.py` - Generate detection preview images at timestamps
- `scripts/merge_robot_tracks.py` - Consolidate fragmented tracks

## Training

Use `train_robot_colab.ipynb` in Google Colab to retrain the robot model.

## Project Structure

```
frc_scorekeeper_starter/
├── robot.pt                    # Robot detection model
├── fuels.pt                    # Fuel detection model
├── train_robot_colab.ipynb     # Colab training notebook
├── PIPELINE.md                 # This file
├── README.md                   # Project overview
├── requirements.txt            # Python dependencies
├── configs/                    # Field geometry, rules
├── data/                       # Videos, training data
├── outputs/                    # Pipeline outputs
├── scripts/                    # Pipeline scripts
└── src/                        # Core modules
    ├── detection/              # Detection inference
    ├── tracking/               # ByteTrack
    ├── events/                 # Event building
    └── analytics/              # Advanced metrics
```
