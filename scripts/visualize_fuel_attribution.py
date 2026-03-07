"""
Create a short MP4 visualization showing:
- Robot tracks and IDs (with teams if known)
- Fuel tracks
- SCORE_hub events, highlighting which robot/ball were attributed

Usage example (10s clip starting at 60s):

  python scripts/visualize_fuel_attribution.py ^
    --video raw/week0final1.mp4 ^
    --tracks outputs/tracks/week0final1.jsonl ^
    --events_jsonl outputs/events/week0final1.jsonl ^
    --out outputs/analytics/week0final1_debug_60_70.mp4 ^
    --start_s 60 ^
    --duration_s 10
"""

from __future__ import annotations

import argparse
import json
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def load_tracks(tracks_path: Path) -> Dict[int, List[Dict[str, Any]]]:
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    with open(tracks_path, "r", encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            frame = int(js.get("frame", 0))
            by_frame[frame] = js.get("tracks", []) or []
    return by_frame


def load_events(events_path: Path) -> Dict[int, List[Dict[str, Any]]]:
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    if not events_path.exists():
        return by_frame
    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            js = json.loads(line)
            frame = int(js.get("frame", 0))
            evs = js.get("events", []) or []
            if not evs:
                continue
            by_frame.setdefault(frame, []).extend(evs)
    return by_frame


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize fuel detection, robot tracks, and SCORE_hub attribution.")
    ap.add_argument("--video", required=True, help="Match video path (e.g. raw/week0final1.mp4)")
    ap.add_argument("--tracks", required=True, help="Tracks JSONL (outputs/tracks/<match>.jsonl)")
    ap.add_argument("--events_jsonl", required=True, help="Events JSONL (outputs/events/<match>.jsonl)")
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--start_s", type=float, default=0.0, help="Start time (seconds)")
    ap.add_argument("--duration_s", type=float, default=10.0, help="Duration (seconds)")
    args = ap.parse_args()

    video_path = Path(args.video)
    tracks_path = Path(args.tracks)
    events_path = Path(args.events_jsonl)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")
    if not tracks_path.exists():
        raise SystemExit(f"Tracks not found: {tracks_path}")

    print(f"[INFO] Loading tracks from {tracks_path}")
    tr_by_frame = load_tracks(tracks_path)
    print(f"[INFO] Loading events from {events_path}")
    ev_by_frame = load_events(events_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = max(0, int(args.start_s * fps))
    end_frame = min(total_frames, int((args.start_s + args.duration_s) * fps))

    print(f"[INFO] Video {width}x{height} fps={fps:.2f} frames={total_frames}")
    print(f"[INFO] Visualizing frames {start_frame}..{end_frame} (~{args.duration_s:.1f}s)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        tracks = tr_by_frame.get(frame_idx, [])
        robots = [t for t in tracks if (t.get("class_name") or "").lower() == "robot"]
        fuels = [t for t in tracks if (t.get("class_name") or "").upper() == "FUEL"]

        evs = ev_by_frame.get(frame_idx, [])
        hub_events = [e for e in evs if e.get("event") == "SCORE_hub"]

        viz = frame.copy()

        # Draw fuel balls (yellow circles)
        for ft in fuels:
            x1, y1, x2, y2 = ft["xyxy"]
            cx = int(0.5 * (x1 + x2))
            cy = int(0.5 * (y1 + y2))
            cv2.circle(viz, (cx, cy), 8, (0, 255, 255), 2)

        # Draw robots and IDs (team if present)
        for rt in robots:
            x1, y1, x2, y2 = rt["xyxy"]
            tid = int(rt["id"])
            team = str(rt.get("team") or "")
            ally = (rt.get("alliance") or "").lower()
            color = (255, 255, 255)
            if ally == "red":
                color = (0, 0, 255)
            elif ally == "blue":
                color = (255, 0, 0)
            cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)
            label = f"ID {tid}"
            if team:
                label += f" T{team}"
            cv2.putText(
                viz,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                viz,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Overlay SCORE_hub events text
        if hub_events:
            y = 40
            cv2.rectangle(viz, (10, 10), (430, 10 + 30 * max(1, len(hub_events))), (0, 0, 0), -1)
            for ev in hub_events:
                team = str(ev.get("team") or "")
                ally = str(ev.get("alliance") or "")
                text = f"SCORE_hub: team={team or '??'} ally={ally}"
                cv2.putText(
                    viz,
                    text,
                    (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                y += 28

        # HUD
        t_s = frame_idx / fps if fps > 0 else 0.0
        hud = f"t={t_s:.2f}s frame={frame_idx} robots={len(robots)} fuel={len(fuels)} events={len(hub_events)}"
        cv2.rectangle(viz, (10, height - 40), (600, height - 10), (0, 0, 0), -1)
        cv2.putText(
            viz,
            hud,
            (15, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        writer.write(viz)
        frame_idx += 1

    writer.release()
    cap.release()

    print(f"[OK] Wrote visualization → {out_path}")


if __name__ == "__main__":
    main()

