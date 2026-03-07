"""
Post-process robot tracks JSONL to smooth noisy team labels.

Use this AFTER generating team-aware tracks (e.g. teamaware_tracker.py output).

Goal
----
If a robot's team briefly flips (or goes empty) for a short run of frames and
then returns to the original team, treat that as noise and collapse the middle
segment to the dominant team.

Example:
    frame:  100 101 102 103 104 105 106
    team:  6328 6328 "" 2877 "" 6328 6328

Here frames 102–105 are a short, contradictory blip bracketed by 6328.  This
script rewrites those frames back to 6328 so downstream scoring is stable.

Input format
------------
Tracks JSONL, one line per frame:
    {
        "frame": int,
        "timestamp": float,
        "tracks": [
            {
                "id": int,
                "class_name": "robot" | "FUEL" | ...,
                "team": "6328" | "" | null,
                "alliance": "red" | "blue" | "",
                ...
            },
            ...
        ]
    }

Only "robot" tracks are modified; other tracks are passed through unchanged.

Usage
-----
    python scripts/smooth_track_teams.py ^
      --in  outputs/tracks/week0final1_v2.jsonl ^
      --out outputs/tracks/week0final1_v2_smooth.jsonl ^
      --max_flip_len_frames 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def collect_team_series(frames: List[Tuple[int, Dict]]) -> Dict[int, List[Tuple[int, str]]]:
    """
    Build per-track sequences of (frame, team_str) from a list of
    (frame_number, frame_json) pairs.
    """
    series: Dict[int, List[Tuple[int, str]]] = {}
    for frame_idx, js in frames:
        tracks = js.get("tracks", []) or []
        for tr in tracks:
            if (tr.get("class_name") or "").lower() != "robot":
                continue
            tid = int(tr.get("id"))
            team = (tr.get("team") or "").strip()
            series.setdefault(tid, []).append((frame_idx, team))
    return series


def smooth_series(seq: List[Tuple[int, str]], max_flip_len_frames: int) -> Dict[int, str]:
    """
    Given a sequence of (frame, team_str) for one track ID, return a mapping
    frame -> smoothed_team.
    """
    if not seq:
        return {}

    frames = [f for f, _ in seq]
    teams = [t for _, t in seq]

    # Build segments of consecutive frames with the same team string.
    segments: List[Tuple[int, int, str]] = []  # (start_idx, end_idx, team)
    start = 0
    cur_team = teams[0]
    for i in range(1, len(seq)):
        if teams[i] != cur_team:
            segments.append((start, i - 1, cur_team))
            start = i
            cur_team = teams[i]
    segments.append((start, len(seq) - 1, cur_team))

    # Smoothing: if a middle segment is short and bracketed by the same team,
    # rewrite it to that team.
    for idx in range(1, len(segments) - 1):
        s_start, s_end, s_team = segments[idx]
        prev_start, prev_end, prev_team = segments[idx - 1]
        next_start, next_end, next_team = segments[idx + 1]

        if not prev_team or prev_team != next_team:
            continue  # only care about A B A patterns where A==A!=B (or B empty)

        # Length in frames of the middle segment
        seg_len = frames[s_end] - frames[s_start] + 1
        if seg_len <= max_flip_len_frames:
            # Collapse noise segment to dominant team
            segments[idx] = (s_start, s_end, prev_team)

    # Build final per-frame mapping
    out: Dict[int, str] = {}
    for s_start, s_end, s_team in segments:
        for i in range(s_start, s_end + 1):
            out[frames[i]] = s_team
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Smooth noisy robot team labels in tracks JSONL.")
    ap.add_argument("--in", dest="in_path", required=True, help="Input tracks JSONL (teamaware output).")
    ap.add_argument("--out", dest="out_path", required=True, help="Output smoothed tracks JSONL.")
    ap.add_argument(
        "--max_flip_len_frames",
        type=int,
        default=30,
        help="Max length (frames) of a contradictory team segment to treat as noise (default: 30 ≈ 1s @30fps).",
    )
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise SystemExit(f"Input tracks JSONL not found: {in_path}")

    # Load all frames into memory (JSONL is usually ≤ a few thousand lines per match).
    frames: List[Tuple[int, Dict]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            js = json.loads(line)
            frame_idx = int(js.get("frame", 0))
            frames.append((frame_idx, js))

    # Build per-track series and smooth.
    series = collect_team_series(frames)
    smoothed_by_track: Dict[int, Dict[int, str]] = {}
    for tid, seq in series.items():
        smoothed_by_track[tid] = smooth_series(seq, args.max_flip_len_frames)

    # Write output JSONL with smoothed "team" fields.
    with out_path.open("w", encoding="utf-8") as f_out:
        for frame_idx, js in frames:
            tracks = js.get("tracks", []) or []
            for tr in tracks:
                if (tr.get("class_name") or "").lower() != "robot":
                    continue
                tid = int(tr.get("id"))
                frame_map = smoothed_by_track.get(tid) or {}
                if frame_idx in frame_map:
                    tr["team"] = frame_map[frame_idx]
            f_out.write(json.dumps(js) + "\n")

    print(f"[OK] Wrote smoothed tracks → {out_path}")


if __name__ == "__main__":
    main()

