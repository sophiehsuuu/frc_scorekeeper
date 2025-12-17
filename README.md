
# FRC Scorekeeper (Starter)

End-to-end pipeline to analyze FRC match videos from a **full-field camera**, reconcile with the **official broadcast** (clock/scores), and produce per-team scoring timelines, cycle times, heatmaps, and defense metrics.

## 📚 Documentation

- **[Portfolio Documentation](docs/PORTFOLIO.md)** - Comprehensive technical overview for portfolios/resumes
- **[Portfolio Summary](docs/PORTFOLIO_SUMMARY.md)** - Quick reference with key code snippets

## Quick Start

```bash
# 1) Create venv and install
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Put videos here
# - Your full-field camera: data/raw/<match_id>_fullfield.mp4
# - Official broadcast:     data/raw/<match_id>_broadcast.mp4

# 3) Configure game rules & ROIs
# Edit configs/2025.yaml (placeholder) and configs/cameras.example.json (homography anchors).

# 4) Run pipeline (stub)
python scripts/run_pipeline.py --match_id "hawaii2025_qm13"

# 5) Outputs
# - events JSONL/CSV in outputs/events/
# - analytics in outputs/metrics/ and outputs/viz/
```

## Repo Layout
- `configs/` – scoring rules (YAML), ROI polygons, homography/camera metadata
- `data/` – raw videos and labels (YOLO for detection, crops for OCR)
- `src/` – modules for detection, tracking, homography, scoring, OCR, reconciliation
- `scripts/` – CLI helpers (extract keyframes, create label tasks, run pipeline)
- `docs/` – labeling guidelines, dataset schema, Cursor instructions for bootstrapping

See `docs/labeling_guidelines.md` to recruit/train labelers quickly.

## Team binding at 3 checkpoints
Automatically pick 3 timestamps (incl. 7s) where you label which track IDs correspond to each alliance’s team numbers. This greatly stabilizes identity across the match even when tracking drops.

```bash
# Run tracking first to produce tracks JSONL (if you haven't already)
python scripts/track_jsonl.py --in_jsonl outputs/detections/<match_id>.jsonl --video data/raw/<match_id>_broadcast.mp4 --out_jsonl outputs/tracks/<match_id>.jsonl --start_s 7

# Bind IDs to teams at ~7s, ~35%, ~75% of duration
python scripts/bind_teams_checkpoints.py --tracks_jsonl outputs/tracks/<match_id>.jsonl --video data/raw/<match_id>_broadcast.mp4 --match_id <match_id>

# Or specify exact times (seconds)
python scripts/bind_teams_checkpoints.py --tracks_jsonl outputs/tracks/<match_id>.jsonl --video data/raw/<match_id>_broadcast.mp4 --match_id <match_id> --timestamps 7,62.5,131
```

Outputs:
- `outputs/identity/team_binding.json` – persistent id→team maps by alliance
- `outputs/frames/<match_id>_bind_cp_*.png` – preview frames for audit

## Persistent metrics database (replicable analytics)
After producing `outputs/events/events.csv`, summarize per-team counts and ingest into a SQLite DB. This accumulates stats across many matches and videos.

```bash
# 1) Summarize events → team_summary.csv
python scripts/summarize_events.py --events_csv outputs/events/events.csv --out_csv outputs/metrics/team_summary.csv --rules configs/2025_rules.yaml

# 2) Ingest into DB (creates outputs/db/metrics.sqlite if missing)
python scripts/ingest_team_summary.py --match_id <match_id> --video data/raw/<match_id>_broadcast.mp4 --summary_csv outputs/metrics/team_summary.csv --db outputs/db/metrics.sqlite

# 3) Compute per-team min/avg/max across matches
python scripts/team_aggregates.py --db outputs/db/metrics.sqlite --out_csv outputs/metrics/team_aggregates.csv
```

Pipeline integration:
- You can also pass `--db outputs/db/metrics.sqlite` to `scripts/run_pipeline.py` to auto-run steps (summary + ingest) at the end.
