
# Cursor Setup Instructions (Paste into Cursor Chat)

You have a local folder named `frc_scorekeeper`. Create the following files and content exactly:

1) **Create folders**
```
configs
data/raw
data/labels/yolo/images
data/labels/yolo/labels
data/ocr/bumper_crops
models/detectors
outputs/events
outputs/metrics
outputs/viz
scripts
src/analytics
src/detection
src/field
src/ocr
src/reconcile
src/scoring
src/tracking
src/utils
docs
```

2) **Create files with content**

- `.gitignore` – use the one I provide (ignore venv, data/raw, models, outputs).  
- `requirements.txt` – use the one I provide.  
- `README.md` – use the one I provide.  
- `configs/2025.yaml` – paste the template I provide.  
- `configs/cameras.example.json` – paste the example JSON.  
- `scripts/run_pipeline.py` – paste the stub from me.  
- `scripts/extract_keyframes.py` – paste the stub from me.  
- `scripts/make_label_tasks.py` – paste the stub from me.  
- `src/scoring/rules.py` – paste my loader class.  
- `src/reconcile/reconcile.py` – paste my reconciler stub.  
- `src/ocr/overlay_ocr.py` – paste my OCR ROI reader stub.  
- `src/field/homography_clicker.py` – paste my homography helper.  
- `src/utils/geometry.py` – paste my helpers.  
- `docs/labeling_guidelines.md` – paste my labeling guide.  
- `docs/dataset_schema.md` – paste my schema doc.  
- `docs/contributing.md` – paste my contributing checklist.

3) **Create venv and install**

```
python -m venv .venv
# mac/linux
source .venv/bin/activate
# windows
# .venv\Scripts\activate

pip install -r requirements.txt
```

4) **Run the pipeline stub**

```
python scripts/run_pipeline.py --match_id "hawaii2025_qm13"
```

5) **Next**
- Drop raw videos into `data/raw/`
- Use `scripts/extract_keyframes.py` to make labeling frames
- Share `docs/labeling_guidelines.md` with labelers
