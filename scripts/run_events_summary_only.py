"""
Run only events + summary from existing tracks and team_binding.json. Use to re-run after binding.
when you used "bind on detections first" and ran the pipeline with --stop_after tracks.

Requires: outputs/identity/team_binding.json (from resolve), outputs/tracks/<match_id>.jsonl

Usage:
  python scripts/run_events_summary_only.py --match_id week1final1 --cameras configs/cameras.json --layout turkey --view top_fullfield --rois configs/turkey_field_rois.yaml --rules configs/2026_rules.yaml
"""
import argparse
import subprocess
import sys
from pathlib import Path

THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]


def main():
    ap = argparse.ArgumentParser(description="Run events builder + summarize from existing tracks (after resolve)")
    ap.add_argument("--match_id", required=True, help="Match ID (e.g. week1final1)")
    ap.add_argument("--tracks", default="", help="Tracks JSONL (default: outputs/tracks/<match_id>.jsonl)")
    ap.add_argument("--cameras", required=True, help="configs/cameras.json")
    ap.add_argument("--layout", required=True, help="Layout key in cameras.json")
    ap.add_argument("--view", default="top_fullfield", help="View key")
    ap.add_argument("--rois", required=True, help="Field ROIs YAML")
    ap.add_argument("--rules", required=True, help="Rules YAML")
    ap.add_argument("--out_dir", default="outputs", help="Output root")
    ap.add_argument("--team_binding", default="", help="team_binding.json (default: outputs/identity/team_binding.json)")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    trk_path = Path(args.tracks) if args.tracks.strip() else (out_root / "tracks" / f"{args.match_id}.jsonl")
    if not trk_path.exists():
        print(f"[ERROR] Tracks not found: {trk_path}")
        sys.exit(1)

    evt_dir = out_root / "events"
    met_dir = out_root / "metrics"
    evt_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)
    evt_out = evt_dir / f"{args.match_id}.jsonl"
    evt_csv = evt_dir / f"{args.match_id}.csv"
    summary_csv = met_dir / f"{args.match_id}_summary.csv"

    tb_arg = []
    if args.team_binding.strip():
        tb_arg = ["--team_binding", args.team_binding]

    print("[1/2] Event Detection & Scoring")
    evt_cmd = [
        sys.executable, "src/events/builder.py",
        "--tracks", str(trk_path),
        "--cameras", args.cameras,
        "--layout", args.layout,
        "--view", args.view,
        "--rois", args.rois,
        "--rules", args.rules,
        "--out", str(evt_out),
    ] + tb_arg
    r = subprocess.run(evt_cmd)
    if r.returncode != 0:
        sys.exit(r.returncode)
    print(f"      Events -> {evt_out}")

    print("[2/2] Per-Team Summary")
    sum_cmd = [
        sys.executable, "scripts/summarize_events.py",
        "--events_csv", str(evt_csv),
        "--out_csv", str(summary_csv),
        "--match_id", args.match_id,
        "--rules", args.rules,
    ]
    r = subprocess.run(sum_cmd)
    if r.returncode != 0:
        sys.exit(r.returncode)
    print(f"      Summary -> {summary_csv}")
    print("Done.")


if __name__ == "__main__":
    main()
