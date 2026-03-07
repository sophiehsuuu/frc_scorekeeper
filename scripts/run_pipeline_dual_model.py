"""
FRC Scorekeeper Pipeline - Dual Model Version

Uses separate models for robot and fuel detection.
"""
import argparse
import json
import sys
import io
import subprocess
from pathlib import Path

if sys.platform == 'win32':
	sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
	sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(cmd, check=True, cwd=None):
    print(f"\n[RUN] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd or PROJECT_ROOT)
    if check and proc.returncode != 0:
        raise SystemExit(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def parse_team_list(s: str):
    """Parse comma-separated team numbers into a list of ints."""
    out = []
    for part in s.strip().split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            pass
    return out


def prompt_teams(match_id: str, out_path: Path) -> None:
    """Prompt for 3 Red and 3 Blue team numbers; save to out_path. Exits if invalid or cancelled."""
    print("\n" + "="*70, flush=True)
    print("STEP 0: Match lineup (3 Red, 3 Blue) – required", flush=True)
    print("="*70, flush=True)
    print("Enter the six team numbers for this match. You'll map track IDs to these teams later.", flush=True)
    while True:
        try:
            red_s = input("Red alliance (3 teams, comma-separated, e.g. 1234,5678,9012): ").strip()
            blue_s = input("Blue alliance (3 teams, comma-separated, e.g. 3456,7890,1111): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[ABORT] Team lineup is required. Exiting.", flush=True)
            raise SystemExit(1)
        red_list = parse_team_list(red_s)
        blue_list = parse_team_list(blue_s)
        if len(red_list) == 3 and len(blue_list) == 3:
            break
        print(f"Need exactly 3 Red and 3 Blue; got {len(red_list)} Red, {len(blue_list)} Blue. Try again.", flush=True)
    data = {"red": red_list, "blue": blue_list}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved lineup → {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="FRC Scorekeeper – Dual model pipeline")
    
    # Identity
    ap.add_argument("--match_id", required=True, help="Match ID (e.g., week0final1)")
    ap.add_argument("--teams_red", default="", help="Comma-separated Red alliance team numbers (e.g. 1234,5678,9012). If omitted and no lineup file exists, prompts.")
    ap.add_argument("--teams_blue", default="", help="Comma-separated Blue alliance team numbers (e.g. 3456,7890,1111). If omitted and no lineup file exists, prompts.")
    
    # Inputs
    ap.add_argument("--video", required=True, help="Path to match video")
    ap.add_argument("--robot_model", default="robot.pt", help="Robot detection model")
    ap.add_argument("--fuel_model", default="fuels.pt", help="Fuel detection model")
    ap.add_argument("--cameras", required=True, help="configs/cameras.json")
    ap.add_argument("--layout", required=True, help="Layout key in cameras.json")
    ap.add_argument("--view", default="top_fullfield", help="View key under layout")
    ap.add_argument("--rois", required=True, help="configs/2026_field_rois.yaml")
    ap.add_argument("--rules", required=True, help="configs/2026_rules.yaml")
    ap.add_argument("--ocr_csv", default="", help="(optional) OCR deltas CSV")
    
    # Detection knobs
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size (try 1280 for better robot accuracy)")
    ap.add_argument("--conf_robot", type=float, default=0.4, help="Robot confidence (lower = more detections)")
    ap.add_argument("--conf_fuel", type=float, default=0.25, help="Fuel confidence")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold for detection")
    ap.add_argument("--max_det_robot", type=int, default=12, help="Max robot detections per frame")
    ap.add_argument("--max_det_fuel", type=int, default=500, help="Max fuel detections per frame")
    ap.add_argument("--stride", type=int, default=3, help="Process every Nth frame")
    ap.add_argument("--skip_start_s", type=float, default=0.0, help="Skip first N seconds")
    ap.add_argument("--skip_end_s", type=float, default=0.0, help="Skip last N seconds")
    
    # Output
    ap.add_argument("--out_dir", default="outputs", help="Root output folder")
    ap.add_argument("--flow", choices=["tracks_then_bind", "detections_first"], default="tracks_then_bind",
                    help=(
                        "tracks_then_bind (default): detect → track → bind on tracks → events+summary. "
                        "detections_first: detect → bind on detections (guaranteed frame alignment) → "
                        "track same file → resolve → events+summary."
                    ))
    ap.add_argument("--stop_after", choices=["tracks", "events", "all"], default="all",
                    help="Stop after this step (tracks = stop before bind/events).")
    ap.add_argument("--no_with_bind", action="store_true",
                    help="Do not run bind+events flow; run events+summary only (no team binding; scores 0).")
    ap.add_argument("--skip_tracks", action="store_true", help="Skip detection+tracking; use existing tracks.")
    ap.add_argument("--skip_bind", action="store_true", help="Skip bind step; use existing team_binding.json.")
    ap.add_argument("--db", default="", help="Optional SQLite DB for metrics")
    ap.add_argument("--no_ingest", action="store_true", help="Skip DB ingest")
    ap.add_argument("--dry_run", action="store_true", help="Print steps only")
    
    args = ap.parse_args()
    
    # Setup output directories
    out_root = Path(args.out_dir)
    det_dir = out_root / "detections"
    trk_dir = out_root / "tracks"
    evt_dir = out_root / "events"
    met_dir = out_root / "metrics"
    viz_dir = out_root / "viz"
    
    for d in [det_dir, trk_dir, evt_dir, met_dir, viz_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    det_out = det_dir / f"{args.match_id}.jsonl"
    trk_out = trk_dir / f"{args.match_id}.jsonl"
    evt_out = evt_dir / f"{args.match_id}.jsonl"
    evt_csv = evt_dir / f"{args.match_id}.csv"
    summary_csv = met_dir / f"{args.match_id}_summary.csv"
    identity_dir = out_root / "identity"
    identity_dir.mkdir(parents=True, exist_ok=True)
    teams_path = identity_dir / f"{args.match_id}_teams.json"
    team_binding_path = identity_dir / "team_binding.json"
    
    # ---------- STEP 0: TEAM LINEUP (3 Red, 3 Blue) – mandatory ----------
    if args.teams_red.strip() and args.teams_blue.strip():
        red_list = parse_team_list(args.teams_red)
        blue_list = parse_team_list(args.teams_blue)
        if len(red_list) != 3 or len(blue_list) != 3:
            raise SystemExit("Team lineup must be exactly 3 Red and 3 Blue. Got --teams_red and --teams_blue with wrong counts.")
        identity_dir.mkdir(parents=True, exist_ok=True)
        teams_path.write_text(
            json.dumps({"red": red_list, "blue": blue_list}, indent=2),
            encoding="utf-8",
        )
        print(f"\nLineup from args → {teams_path}", flush=True)
    elif teams_path.exists():
        # Validate existing file has 3+3
        try:
            data = json.loads(teams_path.read_text(encoding="utf-8"))
            if len(data.get("red", [])) != 3 or len(data.get("blue", [])) != 3:
                raise SystemExit(f"Lineup file {teams_path} must contain exactly 3 Red and 3 Blue teams.")
        except json.JSONDecodeError as e:
            raise SystemExit(f"Invalid lineup file {teams_path}: {e}")
        print(f"\nUsing existing lineup: {teams_path}", flush=True)
    else:
        prompt_teams(args.match_id, teams_path)
    
    print("="*70)
    print(f"FRC Scorekeeper Pipeline (Dual Model)")
    print("="*70)
    print(f"Match ID: {args.match_id}")
    print(f"Video: {args.video}")
    print(f"Robot Model: {args.robot_model}")
    print(f"Fuel Model: {args.fuel_model}")
    print(f"Stride: {args.stride} (process every {args.stride} frames)")
    print(f"Image Size: {args.imgsz}px")
    print("="*70)
    
    det_cmd_base = [
        sys.executable, "src/detection/dual_model_infer.py",
        "--video", args.video,
        "--robot_model", args.robot_model,
        "--fuel_model", args.fuel_model,
        "--out", str(det_out),
        "--imgsz", str(args.imgsz),
        "--conf_robot", str(args.conf_robot),
        "--conf_fuel", str(args.conf_fuel),
        "--iou", str(args.iou),
        "--max_det_robot", str(args.max_det_robot),
        "--max_det_fuel", str(args.max_det_fuel),
        "--stride", str(args.stride),
        "--skip_start_s", str(args.skip_start_s),
        "--skip_end_s", str(args.skip_end_s),
    ]

    trk_cmd_base = [
        sys.executable, "src/tracking/bytetrack.py",
        "--detections", str(det_out),
        "--out", str(trk_out),
    ]

    # ======================================================================
    # DETECTIONS-FIRST FLOW
    # (detect → bind on detection file → track same file → resolve → events)
    # ======================================================================
    if args.flow == "detections_first":
        # Step 1: Detection
        if args.skip_tracks:
            if not det_out.exists():
                raise SystemExit(
                    f"[ERROR] --skip_tracks but detection file not found: {det_out}. "
                    "Run without --skip_tracks first (or copy/move the detections file)."
                )
            print("\nSTEP 1: Detection – Skipped (--skip_tracks); using existing detections.")
        else:
            print("\nSTEP 1: Detection (Robot + Fuel models)")
            if not args.dry_run:
                run(det_cmd_base, check=True)
            else:
                print("[DRY-RUN] Would run:", ' '.join(det_cmd_base))
            print(f"Detections saved to: {det_out}")

        # Step 2: Bind on detection file (V2 – guaranteed frame alignment)
        detection_bindings_path = identity_dir / f"{args.match_id}_detection_bindings.json"
        if args.skip_bind:
            print("\nSTEP 2: Bind – Skipped (--skip_bind).")
            if not detection_bindings_path.exists():
                raise SystemExit(
                    f"[ERROR] --skip_bind but detection bindings not found: {detection_bindings_path}. "
                    "Run without --skip_bind to create them."
                )
        else:
            print("\nSTEP 2: Bind on detection file")
            print("  Play video, press L to assign teams to detected robots, Q to quit.")
            print(f"  (Detections loaded from {det_out} – frames match what the tracker will see)")
            bind_cmd = [
                sys.executable, "scripts/bind_teams_checkpoints.py",
                "--video", args.video,
                "--match_id", args.match_id,
                "--bind_on", "detections",
                "--detections_file", str(det_out),
            ]
            if not args.dry_run:
                run(bind_cmd, check=True, cwd=PROJECT_ROOT)
            else:
                print("[DRY-RUN] Would run:", ' '.join(bind_cmd))

        # Step 3: Tracking (same detection file)
        print("\nSTEP 3: Multi-Object Tracking (on same detection file as binding)")
        if not args.dry_run:
            run(trk_cmd_base, check=True)
        else:
            print("[DRY-RUN] Would run:", ' '.join(trk_cmd_base))
        print(f"Tracks saved to: {trk_out}")

        # Step 4: Resolve detection bindings → team_binding.json
        print("\nSTEP 4: Resolve detection bindings to track IDs")
        resolve_cmd = [
            sys.executable, "scripts/resolve_detection_bindings.py",
            "--bindings", str(detection_bindings_path),
            "--tracks", str(trk_out),
            "--out", str(team_binding_path),
        ]
        if not args.dry_run:
            run(resolve_cmd, check=True, cwd=PROJECT_ROOT)
        else:
            print("[DRY-RUN] Would run:", ' '.join(resolve_cmd))

        # Step 5: Events + summary
        print("\nSTEP 5: Events + summary (from resolved team_binding.json)")
        evt_only_cmd = [
            sys.executable, "scripts/run_events_summary_only.py",
            "--match_id", args.match_id,
            "--cameras", args.cameras,
            "--layout", args.layout,
            "--view", args.view,
            "--rois", args.rois,
            "--rules", args.rules,
            "--out_dir", str(out_root),
        ]
        if not args.dry_run:
            run(evt_only_cmd, check=True, cwd=PROJECT_ROOT)
        else:
            print("[DRY-RUN] Would run:", ' '.join(evt_only_cmd))
        if summary_csv.exists():
            print(f"Summary saved to: {summary_csv}")
        if args.db and not args.no_ingest and summary_csv.exists():
            print("\nSTEP 6: Ingest to Database")
            db_cmd = [
                sys.executable, "scripts/ingest_team_summary.py",
                "--match_id", args.match_id, "--video", args.video,
                "--summary_csv", str(summary_csv), "--db", args.db,
            ]
            if not args.dry_run:
                run(db_cmd, check=False, cwd=PROJECT_ROOT)
        print("\n" + "="*70)
        print("Pipeline Complete! (detections-first flow)")
        print("="*70)
        print(f"   Detections: {det_out}")
        print(f"   Tracks:     {trk_out}")
        print(f"   Binding:    {team_binding_path}")
        print(f"   Events:     {evt_out}")
        print(f"   Summary:    {summary_csv}")
        print("="*70 + "\n")
        return

    # ======================================================================
    # TRACKS-THEN-BIND FLOW (default)
    # (detect + track → bind on tracks → events+summary)
    # ======================================================================
    # ---------- STEP 1 + 2: DETECTION + TRACKING ----------
    if args.skip_tracks:
        if not trk_out.exists():
            raise SystemExit(f"[ERROR] --skip_tracks but tracks not found: {trk_out}. Run without --skip_tracks first.")
        print("\nSTEP 1 & 2: Skipped (--skip_tracks); using existing tracks.")
    else:
        print("\nSTEP 1: Detection (Robot + Fuel models)")
        if not args.dry_run:
            run(det_cmd_base, check=True)
        else:
            print("[DRY-RUN] Would run:", ' '.join(det_cmd_base))
        print(f"Detections saved to: {det_out}")

        print("\nSTEP 2: Multi-Object Tracking", flush=True)
        if not args.dry_run:
            run(trk_cmd_base, check=True)
        else:
            print("[DRY-RUN] Would run:", ' '.join(trk_cmd_base))
        print(f"Tracks saved to: {trk_out}")

    if args.stop_after == "tracks":
        print("\n[STOP] --stop_after tracks: skipping bind and events.")
        print("  Resume with --skip_tracks (bind on tracks):")
        print(f"    python scripts/run_pipeline_dual_model.py --match_id {args.match_id} --video {args.video} --cameras {args.cameras} --layout {args.layout} --view {args.view} --rois {args.rois} --rules {args.rules} --skip_tracks")
        print("="*70 + "\n")
        return

    # ---------- BIND + EVENTS (default) or EVENTS only (inline when --no_with_bind) ----------
    with_bind = not args.no_with_bind
    if with_bind:
        if not args.skip_bind:
            print("\nSTEP: Bind on tracks (interactive – play video, press L to assign team, Q to quit)")
            bind_cmd = [
                sys.executable, "scripts/bind_teams_checkpoints.py",
                "--tracks", str(trk_out),
                "--video", args.video,
                "--match_id", args.match_id,
                "--mode", "playback",
            ]
            if not args.dry_run:
                run(bind_cmd, check=True, cwd=PROJECT_ROOT)
            else:
                print("[DRY-RUN] Would run:", ' '.join(bind_cmd))
        else:
            if not team_binding_path.exists():
                raise SystemExit(f"[ERROR] --skip_bind but {team_binding_path} not found. Run without --skip_bind to bind.")
        print("\nSTEP: Events + summary (from team_binding.json)")
        evt_only_cmd = [
            sys.executable, "scripts/run_events_summary_only.py",
            "--match_id", args.match_id,
            "--cameras", args.cameras,
            "--layout", args.layout,
            "--view", args.view,
            "--rois", args.rois,
            "--rules", args.rules,
            "--out_dir", str(out_root),
        ]
        if not args.dry_run:
            run(evt_only_cmd, check=True, cwd=PROJECT_ROOT)
        else:
            print("[DRY-RUN] Would run:", ' '.join(evt_only_cmd))
        if summary_csv.exists():
            print(f"Summary saved to: {summary_csv}")
        if args.db and not args.no_ingest and summary_csv.exists():
            print(f"\nSTEP: Ingest to Database")
            db_cmd = [
                sys.executable, "scripts/ingest_team_summary.py",
                "--match_id", args.match_id,
                "--video", args.video,
                "--summary_csv", str(summary_csv),
                "--db", args.db,
            ]
            if not args.dry_run:
                run(db_cmd, check=False, cwd=PROJECT_ROOT)
        print("\n" + "="*70)
        print("Pipeline Complete!")
        print("="*70)
        print(f"   Tracks: {trk_out}")
        print(f"   Binding: {team_binding_path}")
        print(f"   Events: {evt_out}")
        print(f"   Summary: {summary_csv}")
        print("="*70 + "\n")
        return

    # ---------- STEP 3: EVENTS (Scoring Logic) – when not using with_bind ----------
    print("\nSTEP 3: Event Detection & Scoring")
    evt_cmd = [
        sys.executable, "src/events/builder.py",
        "--tracks", str(trk_out),
        "--cameras", args.cameras,
        "--layout", args.layout,
        "--view", args.view,
        "--rois", args.rois,
        "--rules", args.rules,
        "--out", str(evt_out),
    ]
    
    if not args.dry_run:
        run(evt_cmd, check=True)
    else:
        print("[DRY-RUN] Would run:", ' '.join(evt_cmd))
    
    print(f"Events saved to: {evt_out}")

    if args.stop_after == "events":
        print("\n[STOP] --stop_after events: skipping summary.")
        print("="*70 + "\n")
        return
    
    # ---------- STEP 4: SUMMARIZE (Per-Team Stats) ----------
    print("\nSTEP 4: Per-Team Summary")
    sum_cmd = [
        sys.executable, "scripts/summarize_events.py",
        "--events_csv", str(evt_csv) if evt_csv.exists() else str(evt_out),
        "--out_csv", str(summary_csv),
        "--match_id", args.match_id,
        "--rules", args.rules,
    ]
    
    if not args.dry_run:
        run(sum_cmd, check=False)  # Don't fail if this step errors
    else:
        print("[DRY-RUN] Would run:", ' '.join(sum_cmd))
    
    if summary_csv.exists():
        print(f"Summary saved to: {summary_csv}")
    
    # ---------- STEP 5: DATABASE (Optional) ----------
    if args.db and not args.no_ingest:
        print(f"\nSTEP 5: Ingest to Database")
        db_cmd = [
            sys.executable, "scripts/ingest_team_summary.py",
            "--match_id", args.match_id,
            "--video", args.video,
            "--summary_csv", str(summary_csv),
            "--db", args.db,
        ]
        
        if not args.dry_run:
            run(db_cmd, check=False)
        else:
            print("[DRY-RUN] Would run:", ' '.join(db_cmd))
        
        print(f"Metrics ingested to: {args.db}")
    
    # ---------- DONE ----------
    print("\n" + "="*70)
    print("Pipeline Complete!")
    print("="*70)
    print(f"\nOutputs:")
    print(f"   Detections: {det_out}")
    print(f"   Tracks:     {trk_out}")
    print(f"   Events:     {evt_out}")
    if summary_csv.exists():
        print(f"   Summary:    {summary_csv}")
    print(f"\nOutputs: events {evt_out}, summary {summary_csv}")
    print("(Use default --with_bind to run bind then events+summary for correct team scores.)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
