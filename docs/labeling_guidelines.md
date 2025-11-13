
# Labeling Guidelines (Fast Week-0 Onboarding)

We have two tasks:
1) **Detection (YOLO format)** – robots and gamepieces per frame.
2) **OCR (team numbers)** – crop bumper panels and label the text.

## 1) Detection (YOLOv8/YOLOv5 format)
- **Classes**
  - `robot`
  - `gamepiece_generic` (use one class for now; we'll split later if needed)
- **Boxes** should tightly enclose the object.
- **Do NOT** label crowds, referees, or field elements unless asked.
- **Partial occlusion**: label if >30% visible.
- **Ambiguity**: skip and leave a comment.

### File structure
```
data/labels/yolo/
  images/
    <match_id>/frame_000123.jpg
  labels/
    <match_id>/frame_000123.txt   # YOLO txt matching image name
```
- YOLO txt line: `class_id cx cy w h` in **relative** (0..1) coordinates.

### Sampling strategy
- Prefer frames around **scoring moments**, **pileups**, and **defense**.
- Use `scripts/extract_keyframes.py` to auto-sample interesting frames.

## 2) OCR (team numbers on bumpers)
- Save crops to `data/ocr/bumper_crops/`
- One JSONL per batch with fields:
```
{"image_path": "data/ocr/bumper_crops/xyz.jpg", "text": "4253", "alliance": "red|blue", "confidence": 1.0}
```
- If unreadable, set `"text": ""` and `"confidence": 0.0` (these help train robustness).

## Quality control
- Each batch includes ~10% **gold frames** with known labels.
- A PR is blocked if mAP@0.5 on validation drops by >3 points from baseline.
- Use comments to flag tricky cases (glare, motion blur).

## Tools we support
- **Roboflow** or **Label Studio** or **CVAT**. Export to YOLO format and drop into `data/labels/yolo/`.
- Keep class list exactly: `['robot','gamepiece_generic']`.
