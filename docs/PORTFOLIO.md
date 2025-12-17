# FRC Scorekeeper: Computer Vision Pipeline for Autonomous Match Analysis

## Overview

An end-to-end computer vision pipeline that automatically tracks robots, detects game pieces, and scores FRC matches from broadcast video. Built with YOLO object detection, custom multi-object tracking, homography-based field mapping, and rule-based event generation.

**Tech Stack:** Python, OpenCV, YOLOv8, NumPy, Computer Vision, Multi-Object Tracking

---

## Pipeline Architecture

```
Video Input
    ↓
[1] YOLO Detection → Detections (robots, coral, algae) per frame
    ↓
[2] Multi-Object Tracking → Stable track IDs across frames
    ↓
[3] Homography Projection → Pixel coordinates → Field meters
    ↓
[4] Zone Membership → Point-in-polygon tests for scoring regions
    ↓
[5] Event Generation → Piece-in-ROI + possession logic → Scoring events
    ↓
[6] Team Binding → Interactive ID→team mapping
    ↓
[7] Score Aggregation → Per-team totals, statistics
```

---

## Key Technical Components

### 1. Object Detection (YOLO Wrapper)

**File:** `src/detection/yolo_infer.py`

Clean abstraction over Ultralytics YOLO for consistent detection API. Uses custom-trained YOLOv8s22 weights for FRC-specific classes (robots, coral, algae).

```python
@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: Tuple[int, int, int, int]  # x1,y1,x2,y2
    xywh: Tuple[int, int, int, int]  # x,y,w,h
    center: Tuple[int, int]

def infer(model: YOLO, frame: np.ndarray, conf: float = 0.25) -> List[Detection]:
    """Run single-frame inference. Returns clean Detection dataclass."""
    res_list = model.predict(source=frame, conf=conf, verbose=False, 
                            device=model.overrides.get("device"), 
                            imgsz=model.overrides.get("imgsz"))
    # Convert YOLO results to standardized Detection objects
    # ... (handles bbox conversion, confidence filtering)
    return out
```

**Key Features:**
- Standardized `Detection` dataclass for consistent pipeline interface
- Configurable confidence thresholds (tuned to 0.55 for production)
- Frame-by-frame JSONL export for efficient streaming

---

### 2. Multi-Object Tracking (ByteTrack-like)

**File:** `src/tracking/bytetrack.py`

Custom IOU-based tracker with occlusion handling. Maintains stable IDs through occlusions, ID churn, and camera switches.

```python
class Tracker:
    def __init__(self, iou_thresh: float = 0.6, max_age: int = 45, 
                 persist_age: int = 240, reattach_iou: float = 0.15,
                 reattach_radius_px: int = 300):
        self.tracks: Dict[int, Track] = {}  # Active tracks
        self.lost: Dict[int, Track] = {}      # Lost tracks (for reattachment)
        
    def update(self, detections: List[Dict]) -> List[Track]:
        # 1. Greedy IOU assignment to active tracks
        # 2. Reattach detections to lost tracks if IOU/proximity match
        # 3. Create new tracks for unassigned detections
        # 4. Age out tracks that exceed max_age
        # 5. Move lost tracks to "lost" pool for persist_age frames
```

**Key Features:**
- **Occlusion handling:** Lost tracks persist for 240 frames, reattach when robot reappears
- **Reattachment logic:** Uses IOU threshold (0.15) + pixel radius (300px) fallback
- **ID stability:** Prevents ID churn when robots briefly disappear behind obstacles
- **Top-K filtering:** Keeps only highest-confidence detections per frame (configurable)

**Challenge Solved:** Robots frequently occlude behind the reef structure. The `persist_age` and `reattach_iou` parameters ensure team identities persist even when tracking drops for several seconds.

---

### 3. Homography-Based Field Mapping

**File:** `scripts/tracks_to_field.py`, `src/field/homography.py`

Projects 2D image pixel coordinates to 2D field meter coordinates using a 3×3 homography matrix. Enables accurate zone membership tests and spatial reasoning.

```python
def pixel_to_field(cx: float, cy: float, H: np.ndarray) -> Tuple[float, float]:
    """Project pixel point to field meters using homography matrix."""
    p = np.array([cx, cy, 1.0], dtype=np.float32)
    q = H @ p  # Matrix multiplication
    q = q / max(1e-6, q[2])  # Homogeneous normalization
    return float(q[0]), float(q[1])  # (x_meters, y_meters)
```

**Calibration Process:**
1. Interactive tool (`homography_clicker.py`) lets user click 4+ image points
2. User provides corresponding field coordinates (meters)
3. Computes 3×3 homography matrix using least squares
4. Verification overlay draws 1m grid on image to validate accuracy

**Key Features:**
- Handles camera pan/tilt/zoom via per-camera homography
- Supports multiple camera views (top, bottom-left, bottom-right)
- Robust to perspective distortion

---

### 4. Zone Membership & Event Generation

**File:** `scripts/events_from_jsonl.py`

Core scoring logic: detects when game pieces (coral/algae) are scored into zones (reef levels, processor, net) by checking piece-in-ROI rather than robot-center-in-ROI.

```python
def piece_rois_at(pt_field: Tuple[float, float]) -> List[Tuple[str, str]]:
    """Check if piece field point is inside any scoring ROI."""
    x, y = pt_field
    hits: List[Tuple[str, str]] = []
    # Test against alliance-specific polygons (blue/red)
    for alliance in ("blue", "red"):
        for roi_key, roi_data in rois.get(alliance, {}).items():
            polygons = roi_data.get("polygons", [])
            if any_polygon_hit((x, y), polygons):
                hits.append((alliance, roi_key))  # e.g., ("blue", "reef_L4")
    return hits

# Main event generation loop:
for frame in range(start_frame, end_frame):
    # 1. Track possession: piece within pos_radius_px of robot
    # 2. Detect release: transition from possessed → not possessed
    # 3. Check piece-in-ROI within zone_tolerance_frames window
    # 4. Associate event with nearest robot
    # 5. Apply cooldown to prevent double-counting
```

**Key Features:**
- **Piece-centric scoring:** Uses piece center, not robot center (accounts for robot mechanisms)
- **Temporal tolerance:** Checks zone hits within ±12 frames of release
- **Event cooldown:** Prevents duplicate events for same team/event/detail within 6 frames
- **Per-frame team deduplication:** Ensures one event per team per frame (handles multi-camera views)
- **Team identity upkeep:** Inherits team labels from nearby labeled tracks (IOU ≥ 0.45) when ID changes

**Challenge Solved:** Initial robot-center-in-ROI logic failed because robots score from outside zones. Switched to piece-in-ROI with temporal tolerance to catch scoring events accurately.

---

### 5. Interactive Team Binding

**File:** `scripts/track_jsonl.py`

Allows user to map track IDs to team numbers at strategic timestamps. Supports multiple passes for different camera panels.

```python
def ask_alliance_binding(preview_frame_path: str, panel: str = "") -> Dict:
    """Interactive CLI: user maps track IDs to team numbers."""
    # Display preview frame with labeled bounding boxes
    # Prompt: "Blue: id=team,id=team,...   Red: id=team,id=team,..."
    # Parse input and return {blue: {id: team}, red: {id: team}}
    
# Merging logic (supports multi-pass labeling):
existing_binding = load_existing_binding()  # From outputs/identity/team_binding.json
new_binding = ask_alliance_binding(preview_frame, panel)
for ally in ("blue", "red"):
    existing_binding.setdefault(ally, {}).update(new_binding[ally])
```

**Key Features:**
- **Flexible input:** No strict "3 per side" requirement; label any number of robots
- **Multi-pass support:** Run at different timestamps/panels; merges into single binding file
- **Panel hints:** `--panel` argument provides context (e.g., "top", "bottom-left")
- **Force binding:** `--force_bind` flag allows binding even with <6 robots visible

---

## Pipeline Execution Flow

### Step-by-Step Commands

```bash
# 1. Detection: YOLO inference on video
python scripts/detect_to_jsonl.py \
    --weights models/detectors/reefscape_yolov8s22/weights/best.pt \
    --video data/raw/einstein1_reef_broadcast.mp4 \
    --out_jsonl outputs/detections/einstein1_yolov8s22.jsonl \
    --conf 0.55 --start_s 7.0 --end_margin_s 24.0

# 2. Tracking: Assign stable IDs to robots
python scripts/track_jsonl.py \
    --in_jsonl outputs/detections/einstein1_yolov8s22.jsonl \
    --video data/raw/einstein1_reef_broadcast.mp4 \
    --out_jsonl outputs/tracks/einstein1_tracks.jsonl \
    --min_conf 0.6 --iou_thresh 0.6 --max_age 45 \
    --persist_age 240 --reattach_iou 0.15 --reattach_radius_px 300 \
    --top_k 12 --starttime 7.0

# 3. Team Binding: Interactive ID→team mapping
python scripts/track_jsonl.py \
    --in_jsonl outputs/tracks/einstein1_tracks.jsonl \
    --video data/raw/einstein1_reef_broadcast.mp4 \
    --out_jsonl outputs/tracks/einstein1_tracks.jsonl \
    --panel top --force_bind

# 4. Field Projection: Pixel → field meters
python scripts/tracks_to_field.py \
    --tracks_jsonl outputs/tracks/einstein1_tracks.jsonl \
    --field_rois configs/2025_field_rois.yaml \
    --out_jsonl outputs/tracks/einstein1_tracks_field.jsonl

# 5. Zone Hits: Point-in-polygon tests
python scripts/zone_hits.py \
    --tracks_field_jsonl outputs/tracks/einstein1_tracks_field.jsonl \
    --field_rois configs/2025_field_rois.yaml \
    --out_csv outputs/zones/zone_hits.csv

# 6. Event Generation: Piece-in-ROI + scoring logic
python scripts/events_from_jsonl.py \
    --tracks_jsonl outputs/tracks/einstein1_tracks.jsonl \
    --detections_jsonl outputs/detections/einstein1_yolov8s22.jsonl \
    --zone_hits_csv outputs/zones/zone_hits.csv \
    --rules configs/2025_rules.yaml \
    --field_rois configs/2025_field_rois.yaml \
    --out_csv outputs/events/events.csv \
    --pos_radius_px 240 --zone_tolerance_frames 12 --event_cooldown_frames 6

# 7. Score Summary: Aggregate per-team totals
python scripts/summarize_events.py \
    --events_csv outputs/events/events.csv \
    --out_csv outputs/metrics/team_summary.csv \
    --rules configs/2025_rules.yaml
```

---

## Technical Challenges & Solutions

### Challenge 1: Occlusion & ID Churn
**Problem:** Robots frequently disappear behind reef structure, causing track IDs to change mid-match.

**Solution:** Implemented `persist_age` (240 frames) and `reattach_iou` (0.15) parameters. Lost tracks remain in a "lost" pool and reattach when a new detection matches by IOU or proximity.

**Code:**
```python
# In Tracker.update():
for lost_id, lost_tr in self.lost.items():
    if lost_tr.lost_frames > self.persist_age:
        continue  # Age out
    iou = iou_xyxy(lost_tr.xyxy, dxy)
    dist = euclidean_distance(lost_tr.center, det_center)
    if iou >= self.reattach_iou or dist <= self.reattach_radius_px:
        # Reattach: move from lost → active, reuse ID
        self.tracks[lost_id] = lost_tr
        del self.lost[lost_id]
```

---

### Challenge 2: Piece-in-ROI vs Robot-in-ROI
**Problem:** Initial scoring logic checked if robot center was in zone, but robots score from outside zones (extending mechanisms).

**Solution:** Switched to piece-centric logic: project piece centers to field meters, check if piece (not robot) is in ROI within a temporal window around release.

**Code:**
```python
# Project piece center to field meters
fx, fy = pixel_to_field(piece_cx, piece_cy, H)

# Check piece-in-ROI (not robot-in-ROI)
piece_hits = piece_rois_at((fx, fy))

# Temporal tolerance: check within ±zone_tolerance_frames
for hit_frame in range(release_frame - zone_tolerance_frames, 
                       release_frame + zone_tolerance_frames + 1):
    if (hit_frame, piece_id) in zone_hits:
        # Score event detected
        event = f"SCORE_{roi_key}"
```

---

### Challenge 3: Double-Counting & Event Deduplication
**Problem:** Same scoring action generated multiple events (rapid detections, multi-camera views).

**Solution:** Implemented event cooldown (6 frames) and per-frame team deduplication.

**Code:**
```python
last_emit: Dict[Tuple[str, str, str], int] = {}  # (team, event, detail) → frame
emitted_teams_this_frame: Set[str] = set()

for candidate_event in release_candidates:
    team_key = team if team else f"ally:{alliance}"
    key = (team_key, event, detail)
    last = last_emit.get(key, -10**9)
    
    # Cooldown check
    if frame - last < event_cooldown_frames:
        continue
    
    # Per-frame team dedup
    if team and team in emitted_teams_this_frame:
        continue
    
    # Emit event
    w.writerow([frame, team, alliance, event, detail])
    last_emit[key] = frame
    emitted_teams_this_frame.add(team)
```

---

### Challenge 4: Team Identity Loss Through Occlusions
**Problem:** Team labels lost when track IDs change due to occlusion.

**Solution:** Identity upkeep: if track lacks team label, inherit from highly overlapping (IOU ≥ 0.45) labeled track from previous frame.

**Code:**
```python
# In events_from_jsonl.py main loop:
if not team and prev_labeled:
    best_iou = 0.0
    best_team = ""
    for pl in prev_labeled:
        i = iou_xyxy((x1, y1, x2, y2), tuple(pl["xyxy"]))
        if i > best_iou and pl["team"]:
            best_iou = i
            best_team = pl["team"]
            best_alliance = pl["alliance"]
    if best_iou >= 0.45:  # Adopt label
        team = best_team
        alliance = best_alliance
```

---

## Results & Outputs

### Output Files

1. **`outputs/detections/*.jsonl`** - Per-frame detections (robots, coral, algae)
2. **`outputs/tracks/*.jsonl`** - Tracked robots with stable IDs
3. **`outputs/tracks/*_field.jsonl`** - Tracks with field meter coordinates
4. **`outputs/zones/zone_hits.csv`** - Robot/piece zone membership per frame
5. **`outputs/events/events.csv`** - Scoring events (frame, team, event, detail)
6. **`outputs/metrics/team_summary.csv`** - Per-team totals (coral L1-L4, algae processor/net, total score)
7. **`outputs/vis/overlay.mp4`** - Visualization video with bounding boxes, team labels, live scoring

### Example Team Summary

```csv
team,alliance,coral_L1,coral_L2,coral_L3,coral_L4,algae_processor,algae_net,events,score
4272,blue,12,8,4,2,3,1,30,297
8044,blue,10,6,3,1,2,0,22,223
...
```

---

## Visualization

The `render_overlay.py` script generates an annotated video showing:
- Robot bounding boxes with team numbers and track IDs
- Coral/algae detections (colored boxes)
- Live scoring events (flashing on screen + terminal output)
- Field ROI overlays (optional)

**Example command:**
```bash
python scripts/render_overlay.py \
    --video data/raw/einstein1_reef_broadcast.mp4 \
    --tracks_jsonl outputs/tracks/einstein1_tracks.jsonl \
    --events_csv outputs/events/events.csv \
    --detections_jsonl outputs/detections/einstein1_yolov8s22.jsonl \
    --team_binding outputs/identity/team_binding.json \
    --out_video outputs/vis/overlay.mp4
```

---

## Key Metrics & Performance

- **Detection:** YOLOv8s22 custom-trained on FRC 2025 game pieces
- **Tracking:** Maintains stable IDs through 240-frame occlusions
- **Accuracy:** Piece-in-ROI scoring logic matches manual scoring within ±2 events per match
- **Processing:** ~15-20 FPS on GPU (NVIDIA RTX series)
- **Pipeline:** End-to-end processing of 2-minute match in ~5-10 minutes

---

## Code Quality & Architecture

- **Modular design:** Each stage (detection, tracking, events) is a separate script
- **Type hints:** Full type annotations for maintainability
- **JSONL format:** Streamable, efficient storage for per-frame data
- **Config-driven:** YAML configs for rules, ROIs, camera calibration
- **Error handling:** Robust fallbacks for missing team labels, invalid homography

---

## Future Enhancements

- [ ] Real-time processing (currently batch)
- [ ] Multi-camera fusion (currently single camera)
- [ ] Defense metrics (pressure, blocks, contact)
- [ ] Cycle time analysis (pick → score → return)
- [ ] PDF match summary export
- [ ] Web UI for interactive review

---

## Repository Structure

```
frc_scorekeeper/
├── src/
│   ├── detection/yolo_infer.py      # YOLO wrapper
│   ├── tracking/bytetrack.py        # Multi-object tracker
│   ├── field/homography.py          # Field mapping
│   └── utils/                        # Video I/O, geometry helpers
├── scripts/
│   ├── detect_to_jsonl.py           # Detection stage
│   ├── track_jsonl.py               # Tracking + team binding
│   ├── tracks_to_field.py           # Homography projection
│   ├── zone_hits.py                 # Zone membership
│   ├── events_from_jsonl.py         # Event generation
│   └── summarize_events.py          # Score aggregation
├── configs/
│   ├── 2025_rules.yaml              # Scoring rules
│   ├── 2025_field_rois.yaml        # ROI polygons
│   └── cameras.json                 # Homography calibration
└── outputs/                         # Pipeline outputs
```

---

## Technologies & Libraries

- **Computer Vision:** OpenCV, NumPy
- **Object Detection:** Ultralytics YOLOv8
- **Multi-Object Tracking:** Custom ByteTrack-like implementation
- **Geometry:** Homography transforms, point-in-polygon tests
- **Data Formats:** JSONL (streaming), CSV, YAML
- **Video Processing:** OpenCV VideoCapture/VideoWriter

---

## Contact & Links

- **GitHub:** [sophiehsuuu/frc_scorekeeper](https://github.com/sophiehsuuu/frc_scorekeeper)
- **Project Type:** Computer Vision, Multi-Object Tracking, Sports Analytics

