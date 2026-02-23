import argparse
import json
import sys
import subprocess
from pathlib import Path

def run(cmd, check=True):
    print(f"\n[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if check and proc.returncode != 0:
        raise SystemExit(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc.returncode

def main():
    ap = argparse.ArgumentParser(description="FRC Scorekeeper – full video→events pipeline")
    # Identity
    ap.add_argument("--match_id", required=True, help="ID you want to tag outputs with, e.g. HAW-Einstein-1")

    # Inputs
    ap.add_argument("--video", required=True, help="Path to broadcast video")
    ap.add_argument("--model", required=True, help="Path to YOLO .pt weights (detector)")
    ap.add_argument("--cameras", required=True, help="configs/cameras.json")
    ap.add_argument("--layout", required=True, help="layout key in cameras.json (e.g. einstein_reefscapes)")
    ap.add_argument("--view", default="top_fullfield", help="view key under layout (default: top_fullfield)")
    ap.add_argument("--rois", required=True, help="configs/2026_field_rois.yaml")
    ap.add_argument("--rules", required=True, help="configs/2026_rules.yaml")
    ap.add_argument("--ocr_csv", default="", help="(optional) OCR deltas CSV to reconcile")

    # Detection knobs
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--skip_start_s", type=float, default=0.0, help="ignore the first N seconds")
    ap.add_argument("--skip_end_s", type=float, default=0.0, help="ignore the last N seconds")

    # Output & flow
    ap.add_argument("--out_dir", default="outputs", help="root output folder")
    ap.add_argument("--dry_run", action="store_true", help="print steps only, don’t execute tools")
    # Metrics DB (optional)
    ap.add_argument("--db", default="", help="If provided, ingest per-team summary into this SQLite DB path")
    ap.add_argument("--no_ingest", action="store_true", help="Do not ingest metrics into DB even if --db is set")
    args = ap.parse_args()

    # Paths
    out_root = Path(args.out_dir)
    det_dir  = out_root / "detections"
    trk_dir  = out_root / "tracks"
    evt_dir  = out_root / "events"
    viz_dir  = out_root / "viz"

    for d in [det_dir, trk_dir, evt_dir, viz_dir]:
        d.mkdir(parents=True, exist_ok=True)

    det_out = det_dir / f"{args.match_id}.jsonl"
    trk_out = trk_dir / f"{args.match_id}.jsonl"
    evt_out = evt_dir / f"{args.match_id}.jsonl"
    rec_out = evt_dir / f"{args.match_id}_reconciled.jsonl"

    # ---------- 1) DETECTION ----------
    # Uses your repo script: src/detection/yolo_infer.py
    # Common flags are passed; unknown flags will be ignored if your script doesn’t use them.
    det_cmd = [
        sys.executable, "src/detection/yolo_infer.py",
        "--video", args.video,
        "--model", args.model,
        "--out", str(det_out),
        "--imgsz", str(args.imgsz),
        "--conf", str(args.conf),
        "--iou",  str(args.iou),
        "--stride", str(args.stride),
        "--skip_start_s", str(args.skip_start_s),
        "--skip_end_s",   str(args.skip_end_s),
    ]
    if not args.dry_run:
        run(det_cmd, check=True)
    else:
        print("[DRY-RUN] Skipping detection")

    # ---------- 2) TRACKING ----------
    # Uses your repo script: src/tracking/bytetrack.py
    trk_cmd = [
        sys.executable, "src/tracking/bytetrack.py",
        "--detections", str(det_out),
        "--out",        str(trk_out),
    ]
    if not args.dry_run:
        run(trk_cmd, check=True)
    else:
        print("[DRY-RUN] Skipping tracking")

    # ---------- 3) EVENTS (ROI + RULES) ----------
    # Uses your repo script: src/events/builder.py
    evt_cmd = [
        sys.executable, "src/events/builder.py",
        "--tracks",  str(trk_out),
        "--cameras", args.cameras, "--layout", args.layout, "--view", args.view,
        "--rois",    args.rois,
        "--rules",   args.rules,
        "--out",     str(evt_out),
        "--viz_dir", str(viz_dir / args.match_id)  # optional; builder may ignore if unsupported
    ]
    if not args.dry_run:
        run(evt_cmd, check=True)
    else:
        print("[DRY-RUN] Skipping event build")

    # ---------- 4) RECONCILE with OCR (optional) ----------
    if args.ocr_csv:
        # Prefer CLI if available
        rec_cmd = [
            sys.executable, "src/reconcile/reconcile.py",
            "--events",  str(evt_out),
            "--ocr_csv", args.ocr_csv,
            "--out",     str(rec_out)
        ]
        if not args.dry_run:
            try:
                run(rec_cmd, check=True)
                print(f"[OK] Reconciled events → {rec_out}")
            except SystemExit:
                print("[WARN] Reconcile CLI failed. Proceeding without OCR reconciliation.")
        else:
            print("[DRY-RUN] Skipping reconcile")
    else:
        print("[INFO] No --ocr_csv provided; skipping reconciliation.")

    # ---------- Summary ----------
    summary = {
        "match_id": args.match_id,
        "video": args.video,
        "outputs": {
            "detections": str(det_out),
            "tracks": str(trk_out),
            "events": str(evt_out),
            "reconciled_events": str(rec_out) if args.ocr_csv else None
        }
    }
    summary_path = evt_dir / f"{args.match_id}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    # ---------- 5) Summarize events → per-team CSV ----------
    metrics_dir = out_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    team_summary_csv = metrics_dir / "team_summary.csv"
    sum_cmd = [
        sys.executable, "scripts/summarize_events.py",
        "--events_csv", str(out_root / "events" / "events.csv"),
        "--out_csv", str(team_summary_csv),
        "--rules", str(args.rules),
    ]
    if not args.dry_run:
        try:
            run(sum_cmd, check=True)
        except SystemExit:
            print("[WARN] summarize_events failed; skipping team summary.")
    else:
        print("[DRY-RUN] Skipping summarize_events")

    # ---------- 6) Optional DB ingest ----------
    if args.db and not args.no_ingest and not args.dry_run and team_summary_csv.exists():
        ingest_cmd = [
            sys.executable, "scripts/ingest_team_summary.py",
            "--match_id", args.match_id,
            "--video", args.video,
            "--summary_csv", str(team_summary_csv),
            "--db", args.db,
        ]
        try:
            run(ingest_cmd, check=True)
        except SystemExit:
            print("[WARN] DB ingest failed; continuing.")

    print(f"\n[OK] Pipeline complete.\nSummary → {summary_path}\nTeam summary → {team_summary_csv}")

if __name__ == "__main__":
    main()
