# Portfolio Visuals Checklist

Use these screenshots/visuals in your MIT maker portfolio to showcase the FRC Scorekeeper project.

---

## 1. Pipeline Architecture Diagram ✅

**What:** ASCII or draw.io diagram showing the 7-stage pipeline

**Where:** Use `docs/PIPELINE_DIAGRAM.txt` as reference

**How to create:**
- Option A: Copy ASCII diagram from `PIPELINE_DIAGRAM.txt`
- Option B: Create visual diagram in draw.io/excalidraw showing:
  - Video input → Detection → Tracking → Team Binding → Field Mapping → Zone Hits → Events → Summary
  - Arrows between stages
  - Key outputs at each stage

**Placement:** Top of portfolio page, before code snippets

---

## 2. Detection Output Screenshot

**What:** Annotated video frame showing YOLO detections

**How to capture:**
1. Run detection on a good frame (e.g., frame 210 at 7 seconds)
2. Use OpenCV to draw bounding boxes on frame
3. Label: "Robot (conf: 0.87)", "Coral (conf: 0.92)", "Algae (conf: 0.78)"
4. Save as PNG

**Code snippet to generate:**
```python
import cv2
import json

# Load frame
cap = cv2.VideoCapture("data/raw/einstein1_reef_broadcast.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 210)
ret, frame = cap.read()

# Load detections for this frame
with open("outputs/detections/einstein1_yolov8s22.jsonl", "r") as f:
    for line in f:
        js = json.loads(line)
        if js["frame"] == 210:
            for det in js["detections"]:
                x1, y1, x2, y2 = det["xyxy"]
                cls = det["cls_name"]
                conf = det["conf"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{cls} ({conf:.2f})"
                cv2.putText(frame, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

cv2.imwrite("docs/portfolio_detection_example.png", frame)
```

**What to highlight:**
- Multiple object classes detected (robot, coral, algae)
- Confidence scores visible
- Clean bounding boxes

---

## 3. Tracking Output Screenshot

**What:** Same frame showing track IDs (e.g., "ID 7", "ID 12")

**How to capture:**
1. Use same frame as detection screenshot
2. Draw bounding boxes with track IDs instead of class names
3. Show: "ID 7", "ID 12", "ID 3", etc.

**Code snippet:**
```python
# Load tracks for frame 210
with open("outputs/tracks/einstein1_tracks.jsonl", "r") as f:
    for line in f:
        js = json.loads(line)
        if js["frame"] == 210:
            for tr in js["tracks"]:
                x1, y1, x2, y2 = tr["xyxy"]
                tr_id = tr["id"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"ID {tr_id}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

cv2.imwrite("docs/portfolio_tracking_example.png", frame)
```

**What to highlight:**
- Stable track IDs assigned to robots
- IDs persist across frames (mention this in caption)

---

## 4. Team Binding UI Screenshot

**What:** Preview frame with labeled bounding boxes + CLI prompt

**How to capture:**
1. Run `track_jsonl.py` with `--force_bind`
2. When preview image appears, take screenshot
3. Or screenshot the terminal showing the binding prompt

**What to highlight:**
- Interactive labeling interface
- Shows track IDs that need team mapping
- User-friendly CLI prompt

**Alternative:** Screenshot of `outputs/frames/track_bind_preview_*.png` if it exists

---

## 5. Homography Verification Screenshot

**What:** Image with 1m grid overlay showing field mapping accuracy

**How to capture:**
1. Run `homography_verify.py` (or `homography_clicker.py` with `--verify`)
2. Output: `outputs/frames/homography_verify.png`
3. Should show green grid lines overlaid on field

**What to highlight:**
- Grid shows accurate field coordinate mapping
- Grid spans full field (16.46m × 8.23m)
- ROIs align with grid

---

## 6. Overlay Video Screenshot

**What:** Final visualization frame showing team numbers, scoring events

**How to capture:**
1. Run `render_overlay.py` to generate overlay video
2. Open video in player, find a frame with scoring event
3. Take screenshot

**What to highlight:**
- Robot bounding boxes with team numbers (e.g., "4272 (ID 7)")
- Coral/algae detections (colored boxes)
- Scoring event text (if shown on screen)
- Clean, professional visualization

**Code to generate specific frame:**
```python
# Extract frame 500 from overlay video
cap = cv2.VideoCapture("outputs/vis/overlay.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 500)
ret, frame = cap.read()
cv2.imwrite("docs/portfolio_overlay_example.png", frame)
```

---

## 7. Team Summary CSV Screenshot

**What:** `outputs/metrics/team_summary.csv` opened in Excel/VS Code

**How to capture:**
1. Open `team_summary.csv` in Excel or VS Code
2. Take screenshot showing:
   - All 6 teams listed
   - Coral L1-L4 counts
   - Algae processor/net counts
   - Total scores

**What to highlight:**
- Complete per-team breakdown
- Accurate scoring (mention actual match scores if available)
- All teams accounted for (even with 0 points)

---

## 8. Events CSV Sample

**What:** First 20-30 rows of `outputs/events/events.csv`

**How to capture:**
1. Open `events.csv` in VS Code/Excel
2. Show columns: frame, team, alliance, event, detail
3. Highlight variety of events (SCORE_reef_L1, SCORE_processor, etc.)

**What to highlight:**
- Timeline of scoring events
- Team attribution
- Event types (coral levels, algae locations)

---

## 9. Code Snippet Screenshots

**What:** Key code sections with syntax highlighting

**Files to screenshot:**
1. `src/tracking/bytetrack.py` - Reattachment logic (lines 80-110)
2. `scripts/events_from_jsonl.py` - Piece-in-ROI logic (lines 95-120)
3. `scripts/tracks_to_field.py` - Homography projection (lines 18-22)

**How to capture:**
- Open in VS Code with syntax highlighting
- Select relevant code block
- Take screenshot
- Or use carbon.now.sh to create beautiful code images

---

## 10. Terminal Output

**What:** Terminal showing pipeline execution

**How to capture:**
1. Run full pipeline (all 7 steps)
2. Take screenshot of terminal showing:
   - Commands executed
   - Progress/output messages
   - Final "Done" message

**What to highlight:**
- Clean CLI interface
- Progress indicators
- Successful completion

---

## 11. Repository Structure

**What:** File tree showing project organization

**How to capture:**
- Use `tree` command or VS Code file explorer
- Show: `src/`, `scripts/`, `configs/`, `outputs/`

**Command:**
```bash
tree -L 2 -I '__pycache__|*.pyc|.git' > docs/portfolio_structure.txt
```

---

## 12. Performance Metrics Table

**What:** Table showing key metrics

**Create in markdown:**
```markdown
| Metric | Value |
|--------|-------|
| Detection Model | YOLOv8s22 (custom-trained) |
| Tracking FPS | 15-20 FPS (GPU) |
| Occlusion Handling | 240 frames (8 seconds @ 30 FPS) |
| Accuracy | ±2 events per match vs manual |
| Processing Time | 5-10 min for 2-min match |
```

---

## Portfolio Page Layout Suggestion

1. **Hero Section**
   - Project title + one-liner
   - Pipeline diagram (visual)

2. **Problem Statement**
   - Why automate FRC scoring?
   - Challenges (occlusions, multi-camera, etc.)

3. **Pipeline Overview**
   - 7-stage pipeline diagram
   - Brief description of each stage

4. **Key Technical Components**
   - Detection (with screenshot #2)
   - Tracking (with screenshot #3)
   - Field Mapping (with screenshot #5)
   - Event Generation (with code snippet)

5. **Technical Challenges & Solutions**
   - 4 challenges with solutions
   - Code snippets for each

6. **Results**
   - Team summary screenshot (#7)
   - Events timeline (#8)
   - Overlay video screenshot (#6)

7. **Code Quality**
   - Repository structure (#11)
   - Key code snippets (#9)

8. **Performance Metrics**
   - Table (#12)

9. **Future Work**
   - Real-time processing
   - Multi-camera fusion
   - etc.

---

## Quick Capture Script

Create `scripts/capture_portfolio_visuals.py`:

```python
"""Generate all portfolio visuals automatically."""
import cv2
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DOCS = PROJECT_ROOT / "docs"

# 1. Detection example
# 2. Tracking example
# 3. Overlay example
# ... (implement each screenshot generation)
```

---

## Tips

- **Consistency:** Use same frame number for detection/tracking/overlay screenshots
- **Annotations:** Add text labels/arrows if needed (use image editor)
- **Quality:** Use high-resolution screenshots (at least 1920×1080)
- **Format:** PNG for screenshots, SVG for diagrams (if possible)
- **Captions:** Add descriptive captions explaining what each visual shows

---

## Files Created

After capturing, organize in:
```
docs/portfolio/
├── pipeline_diagram.png
├── detection_example.png
├── tracking_example.png
├── team_binding_ui.png
├── homography_verify.png
├── overlay_example.png
├── team_summary.png
├── events_sample.png
└── code_snippets/
    ├── tracking_reattach.png
    ├── events_piece_roi.png
    └── homography_projection.png
```

