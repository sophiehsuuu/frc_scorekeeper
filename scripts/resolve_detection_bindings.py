"""
Resolve detection bindings to track IDs.

Reads detection_bindings.json (frame + xyxy + team) and tracks.jsonl, then for
each binding finds the track at that frame (or nearest within --max_frame_dist
frames) with the best IoU and writes team_binding.json.

This is step 4 of the "detections-first" pipeline:
  1. Detection  (run_pipeline_dual_model.py --flow detections_first, stops after detection)
  2. Bind on detection file  (bind_teams_checkpoints.py --bind_on detections --detections_file ...)
  3. Tracking   (bytetrack.py on same detection file)
  4. Resolve    (this script)
  5. Events+summary

Usage:
  python scripts/resolve_detection_bindings.py \\
    --bindings outputs/identity/week1final1_detection_bindings.json \\
    --tracks   outputs/tracks/week1final1.jsonl \\
    --out      outputs/identity/team_binding.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]


def iou_xyxy(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_tracks_by_frame(
    tracks_path: Path,
) -> Dict[int, List[Tuple[int, List[float]]]]:
    """Returns {frame: [(track_id, [x1,y1,x2,y2]), ...]} for robot tracks only."""
    by_frame: Dict[int, List[Tuple[int, List[float]]]] = {}
    with open(tracks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            frame = int(data.get("frame", 0))
            robots = [
                (int(t["id"]), list(t["xyxy"]))
                for t in data.get("tracks", [])
                if (t.get("class_name") or "").lower() == "robot"
            ]
            if robots:
                if frame not in by_frame:
                    by_frame[frame] = []
                by_frame[frame].extend(robots)
    return by_frame


def resolve(
    bindings: List[Dict],
    teams: Dict[str, List[str]],
    tracks_path: Path,
    out_path: Path,
    max_frame_dist: int = 30,
    min_iou: float = 0.2,
    verbose: bool = True,
) -> Dict[str, Dict[str, str]]:
    """
    For each detection binding (frame, xyxy, team), find the track at that frame (or
    nearest within max_frame_dist) with highest IoU >= min_iou and assign the team.
    Returns and writes team_binding.json.
    """
    tr_by_frame = load_tracks_by_frame(tracks_path)
    frames_sorted = sorted(tr_by_frame.keys())

    red_set = set(teams.get("red") or [])
    team_binding: Dict[str, Dict[str, str]] = {"red": {}, "blue": {}}
    already_bound: Dict[int, str] = {}  # track_id -> team (first-match wins)
    matched = 0
    unmatched = 0

    for b in bindings:
        frame = int(b.get("frame", 0))
        xyxy = b.get("xyxy") or []
        team = str(b.get("team", ""))
        if len(xyxy) != 4 or not team:
            continue
        box = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
        alliance = "red" if team in red_set else "blue"

        # Find nearest frames within range
        pos = bisect.bisect_left(frames_sorted, frame)
        candidate_frames: List[int] = []
        for i in range(max(0, pos - 1), min(len(frames_sorted), pos + 2)):
            candidate_frames.append(frames_sorted[i])
        # Also expand outward if needed
        lo, hi = max(0, pos - 10), min(len(frames_sorted), pos + 10)
        for i in range(lo, hi):
            f = frames_sorted[i]
            if abs(f - frame) <= max_frame_dist and f not in candidate_frames:
                candidate_frames.append(f)

        best_tid: Optional[int] = None
        best_iou = 0.0
        for f in candidate_frames:
            for tid, tr_xyxy in tr_by_frame.get(f, []):
                if tid in already_bound:
                    continue
                iou = iou_xyxy(box, (tr_xyxy[0], tr_xyxy[1], tr_xyxy[2], tr_xyxy[3]))
                if iou > best_iou and iou >= min_iou:
                    best_iou = iou
                    best_tid = tid

        if best_tid is not None:
            team_binding[alliance][str(best_tid)] = team
            already_bound[best_tid] = team
            matched += 1
            if verbose:
                print(f"  [OK] frame {frame} ({alliance}) team {team} -> track {best_tid}  (IoU={best_iou:.2f})")
        else:
            unmatched += 1
            if verbose:
                print(f"  [MISS] frame {frame} team {team}: no track found within {max_frame_dist} frames with IoU>={min_iou}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(team_binding, indent=2), encoding="utf-8")
    print(f"\n[OK] team_binding.json saved → {out_path}")
    print(f"     Matched: {matched}  Unmatched: {unmatched}")
    return team_binding


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Resolve detection bindings to track IDs and write team_binding.json"
    )
    ap.add_argument(
        "--bindings", required=True,
        help="detection_bindings.json (e.g. outputs/identity/week1final1_detection_bindings.json)",
    )
    ap.add_argument(
        "--tracks", required=True,
        help="Tracks JSONL (e.g. outputs/tracks/week1final1.jsonl)",
    )
    ap.add_argument(
        "--out", default="",
        help="Output team_binding.json (default: outputs/identity/team_binding.json)",
    )
    ap.add_argument("--max_frame_dist", type=int, default=30,
                    help="Max frames to search around each binding frame for a matching track")
    ap.add_argument("--min_iou", type=float, default=0.2,
                    help="Minimum IoU to accept a track match")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-binding output")
    args = ap.parse_args()

    bindings_path = Path(args.bindings)
    if not bindings_path.exists():
        print(f"[ERROR] Detection bindings file not found: {bindings_path}")
        sys.exit(1)

    tracks_path = Path(args.tracks)
    if not tracks_path.exists():
        print(f"[ERROR] Tracks file not found: {tracks_path}")
        sys.exit(1)

    out_path = (Path(args.out) if args.out.strip()
                else PROJECT_ROOT / "outputs" / "identity" / "team_binding.json")

    data = json.loads(bindings_path.read_text(encoding="utf-8"))
    bindings = data.get("bindings") or []
    teams = data.get("teams") or {}

    if not bindings:
        print("[WARN] No bindings found in detection_bindings.json. Writing empty team_binding.json.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"red": {}, "blue": {}}, indent=2), encoding="utf-8")
        sys.exit(0)

    print(f"Resolving {len(bindings)} detection binding(s) → track IDs...")
    print(f"  Detection bindings: {bindings_path}")
    print(f"  Tracks:             {tracks_path}")
    print(f"  Output:             {out_path}")
    print(f"  max_frame_dist={args.max_frame_dist}  min_iou={args.min_iou}\n")

    resolve(
        bindings=bindings,
        teams=teams,
        tracks_path=tracks_path,
        out_path=out_path,
        max_frame_dist=args.max_frame_dist,
        min_iou=args.min_iou,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
