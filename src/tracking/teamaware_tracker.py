"""
Team-aware second-pass tracker for robots.

Inputs:
- tracks_v1 JSONL from the existing ByteTrack pass (outputs/tracks/<match>.jsonl)
  Each line: {"frame": int, "timestamp": float, "tracks": [...]}
  where tracks contain both robots and fuel with class_name, xyxy, confidence.
- team_binding.json produced by the labeling tools (track_id -> team per alliance)
- cameras.json + layout/view to get homography (optional but recommended)

Output:
- tracks_v2 JSONL at --out, same overall shape as tracks_v1 but:
  - Robot IDs are re-tracked in a team-aware way (more stable IDs).
  - Each robot track carries "team" and "alliance" fields when known.
  - Fuel tracks are passed through unchanged.

The events builder can then point --tracks to tracks_v2.jsonl and will
prefer rt["team"]/rt["alliance"] when present.
"""

from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import cv2

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import load_cameras_json  # type: ignore  # noqa: E402


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def project_px_to_field(
    cx: float,
    cy: float,
    video_rect: Tuple[int, int],
    H: np.ndarray,
) -> Tuple[float, float]:
    vx, vy = video_rect
    p = np.array([cx - vx, cy - vy, 1.0], dtype=np.float64)
    q = H @ p
    q = q / max(1e-9, q[2])
    return float(q[0]), float(q[1])


@dataclass
class BetaTrack:
    id: int
    team: str = ""
    alliance: str = ""
    last_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    last_src_id: int = -1  # original v1 track id
    last_conf: float = 0.0
    last_frame: int = 0
    last_field_pos: Tuple[float, float] = (0.0, 0.0)
    velocity_field: Tuple[float, float] = (0.0, 0.0)  # m per frame (approx)
    missed_frames: int = 0
    updated_this_frame: bool = False
    # Appearance descriptor (unit vector) built from robot crops
    appearance: Optional[np.ndarray] = field(default=None, repr=False)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Team-aware robot re-tracker (second pass) using homography and team_binding."
    )
    ap.add_argument("--tracks_v1", required=True, help="Original tracks JSONL from ByteTrack")
    ap.add_argument("--out", required=True, help="Output tracks_v2 JSONL path")
    ap.add_argument(
        "--team_binding",
        default=str(PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"),
        help="team_binding.json mapping original track IDs to teams",
    )
    ap.add_argument("--cameras", required=True, help="cameras.json path")
    ap.add_argument("--layout", required=True, help="Layout key in cameras.json")
    ap.add_argument("--view", default="top_fullfield", help="View key under layout")
    ap.add_argument(
        "--max_dist_m",
        type=float,
        default=None,
        help="Max field distance per frame for association (meters). If omitted, computed from --max_speed_mps and --fps.",
    )
    ap.add_argument(
        "--max_speed_mps",
        type=float,
        default=6.0,
        help="Max robot speed (m/s) for gating; with --fps gives max_dist_m per frame (default 6 m/s).",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Video fps used to compute max_dist_m from max_speed_mps (default 30).",
    )
    ap.add_argument(
        "--max_age",
        type=int,
        default=45,
        help="Max frames a track can miss before being dropped",
    )
    ap.add_argument(
        "--video",
        default="",
        help="Optional video path; if provided, appearance features (color/texture) are used to stabilize IDs.",
    )
    args = ap.parse_args()

    tracks_path = Path(args.tracks_v1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load team binding for original v1 IDs
    id1_to_team: Dict[int, Tuple[str, str]] = {}
    tb_path = Path(args.team_binding)
    if tb_path.exists():
        try:
            tb = json.loads(tb_path.read_text(encoding="utf-8"))
            for ally in ("blue", "red"):
                for k, v in (tb.get(ally) or {}).items():
                    try:
                        id1_to_team[int(k)] = (str(v), ally)
                    except Exception:
                        pass
        except Exception:
            pass

    # Homography from cameras.json
    cam_info = load_cameras_json(Path(args.cameras).resolve(), args.layout, args.view)
    H = np.array(cam_info.homography, dtype=np.float64)
    vr = cam_info.video_rect
    if vr is not None and len(vr) >= 2:
        video_rect: Tuple[int, int] = (int(vr[0]), int(vr[1]))
    else:
        video_rect = (0, 0)

    # Tracking state
    tracks_beta: Dict[int, BetaTrack] = {}
    next_id = 1
    if args.max_dist_m is not None:
        max_dist_m = float(args.max_dist_m)
    else:
        max_dist_m = float(args.max_speed_mps) / float(args.fps)
    max_age = int(args.max_age)

    print(f"[INFO] teamaware_tracker reading {tracks_path}")
    print(f"[INFO] Homography from cameras.json layout={args.layout} view={args.view}")
    print(f"[INFO] max_speed_mps={args.max_speed_mps} fps={args.fps} -> max_dist_m={max_dist_m:.3f} m/frame")

    # Optional: open video for appearance descriptors
    cap: Optional[cv2.VideoCapture] = None
    cur_frame_idx: int = -1
    cur_frame_img: Optional[np.ndarray] = None
    if args.video:
        vid_path = Path(args.video)
        if not vid_path.exists():
            print(f"[WARN] Video not found for appearance features: {vid_path}")
        else:
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                print(f"[WARN] Failed to open video for appearance features: {vid_path}")
                cap = None

    with open(tracks_path, "r", encoding="utf-8") as f_in, open(
        out_path, "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            js = json.loads(line)
            frame = int(js.get("frame", 0))
            timestamp = float(js.get("timestamp", 0.0))
            tracks = js.get("tracks", []) or []

            # Sync video frame for appearance features (if available)
            frame_img: Optional[np.ndarray] = None
            if cap is not None:
                target = frame
                # Advance video until we reach target frame
                while cur_frame_idx < target:
                    ret, img = cap.read()
                    if not ret:
                        break
                    cur_frame_idx += 1
                    cur_frame_img = img
                if cur_frame_idx == target and cur_frame_img is not None:
                    frame_img = cur_frame_img

            # Reset updated flags
            for tr in tracks_beta.values():
                tr.updated_this_frame = False

            # Build "detections" from v1 robot tracks
            dets: List[Dict[str, Any]] = []
            fuel_tracks: List[Dict[str, Any]] = []
            for t in tracks:
                cls = (t.get("class_name") or "").lower()
                if cls == "robot":
                    x1, y1, x2, y2 = t["xyxy"]
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    fx, fy = project_px_to_field(cx, cy, video_rect, H)
                    orig_id = int(t["id"])
                    team_hint, ally_hint = id1_to_team.get(orig_id, ("", ""))
                    det: Dict[str, Any] = {
                        "box": (int(x1), int(y1), int(x2), int(y2)),
                        "center": (cx, cy),
                        "field": (fx, fy),
                        "conf": float(t.get("confidence", 0.0)),
                        "orig_id": orig_id,
                        "team_hint": team_hint,
                        "ally_hint": ally_hint,
                    }
                    # Compute simple appearance descriptor (color/texture) if we have the frame
                    if frame_img is not None:
                        h, w = frame_img.shape[:2]
                        xx1 = max(0, min(int(x1), w - 1))
                        yy1 = max(0, min(int(y1), h - 1))
                        xx2 = max(xx1 + 1, min(int(x2), w))
                        yy2 = max(yy1 + 1, min(int(y2), h))
                        crop = frame_img[yy1:yy2, xx1:xx2]
                        if crop.size > 0:
                            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                            # 8x4x4 histogram (H,S,V) -> 128-dim
                            hist = cv2.calcHist(
                                [hsv],
                                [0, 1, 2],
                                None,
                                [8, 4, 4],
                                [0, 180, 0, 256, 0, 256],
                            ).flatten()
                            norm = np.linalg.norm(hist)
                            if norm > 1e-6:
                                hist = hist / norm
                            det["desc"] = hist.astype(np.float32)
                    dets.append(det)
                else:
                    # pass-through fuel and any other classes
                    fuel_tracks.append(t)

            used_det_idx: set[int] = set()

            # Association: for each existing track, try to find the best detection
            for tr_id, tr in tracks_beta.items():
                # Predict next field position
                fx_last, fy_last = tr.last_field_pos
                vx_last, vy_last = tr.velocity_field
                # Approximate 1 frame step; we don't use exact delta_t here
                pred_fx = fx_last + vx_last
                pred_fy = fy_last + vy_last

                best_idx: Optional[int] = None
                best_score = float("-inf")

                for idx, d in enumerate(dets):
                    if idx in used_det_idx:
                        continue
                    fx, fy = d["field"]
                    team_hint = d["team_hint"]
                    ally_hint = d["ally_hint"]

                    # Team constraint: if track has known team and detection also has
                    # a (different) team hint, avoid that match.
                    if tr.team and team_hint and team_hint != tr.team:
                        continue

                    dist = ((fx - pred_fx) ** 2 + (fy - pred_fy) ** 2) ** 0.5
                    if dist > max_dist_m:
                        continue

                    # base score: negative distance in field space
                    score = -dist
                    # small bonus if team_hint matches track team
                    if tr.team and team_hint == tr.team:
                        score += 0.5

                    # appearance similarity term, if available
                    desc = d.get("desc")
                    if desc is not None and tr.appearance is not None:
                        sim = float(np.dot(desc, tr.appearance))
                        # weight appearance moderately; range [-1,1]
                        score += 0.8 * sim

                    if score > best_score:
                        best_score = score
                        best_idx = idx

                if best_idx is not None:
                    d = dets[best_idx]
                    used_det_idx.add(best_idx)

                    x1, y1, x2, y2 = d["box"]
                    fx, fy = d["field"]
                    conf = d["conf"]
                    orig_id = d["orig_id"]
                    team_hint = d["team_hint"]
                    ally_hint = d["ally_hint"]
                    desc = d.get("desc")

                    # Update velocity
                    vx = fx - tr.last_field_pos[0]
                    vy = fy - tr.last_field_pos[1]
                    tr.velocity_field = (vx, vy)

                    tr.last_box = (x1, y1, x2, y2)
                    tr.last_conf = conf
                    tr.last_src_id = orig_id
                    tr.last_field_pos = (fx, fy)
                    tr.last_frame = frame
                    tr.missed_frames = 0
                    tr.updated_this_frame = True

                    # Update appearance descriptor
                    if desc is not None:
                        if tr.appearance is None:
                            tr.appearance = desc
                        else:
                            tr.appearance = 0.7 * tr.appearance + 0.3 * desc
                            n = np.linalg.norm(tr.appearance)
                            if n > 1e-6:
                                tr.appearance /= n

                    # Copy team if we didn't have one yet
                    if not tr.team and team_hint:
                        tr.team = team_hint
                        tr.alliance = ally_hint

            # Any remaining detections spawn new tracks
            for idx, d in enumerate(dets):
                if idx in used_det_idx:
                    continue
                x1, y1, x2, y2 = d["box"]
                fx, fy = d["field"]
                conf = d["conf"]
                orig_id = d["orig_id"]
                team_hint = d["team_hint"]
                ally_hint = d["ally_hint"]
                desc = d.get("desc")

                bt = BetaTrack(
                    id=next_id,
                    team=team_hint,
                    alliance=ally_hint,
                    last_box=(x1, y1, x2, y2),
                    last_src_id=orig_id,
                    last_conf=conf,
                    last_frame=frame,
                    last_field_pos=(fx, fy),
                    velocity_field=(0.0, 0.0),
                    missed_frames=0,
                    updated_this_frame=True,
                )
                if desc is not None:
                    bt.appearance = desc
                tracks_beta[next_id] = bt
                next_id += 1

            # Age tracks and drop very old ones
            to_delete: List[int] = []
            for tr_id, tr in tracks_beta.items():
                if not tr.updated_this_frame:
                    tr.missed_frames += 1
                if tr.missed_frames > max_age:
                    to_delete.append(tr_id)
            for tr_id in to_delete:
                del tracks_beta[tr_id]

            # Enforce at most one active track per (alliance, team) per frame.
            # If multiple tracks claim the same team, keep the one with highest
            # confidence this frame and clear the team/alliance on the others.
            team_best: Dict[str, Tuple[float, int]] = {}
            for tr_id, tr in tracks_beta.items():
                if not tr.updated_this_frame:
                    continue
                if not tr.team:
                    continue
                key = f"{tr.alliance}:{tr.team}"
                cur = team_best.get(key)
                if cur is None or tr.last_conf > cur[0]:
                    team_best[key] = (tr.last_conf, tr_id)

            keep_ids = {tr_id for (_, tr_id) in team_best.values()}
            for tr_id, tr in tracks_beta.items():
                if not tr.updated_this_frame:
                    continue
                if tr.team and tr_id not in keep_ids:
                    tr.team = ""
                    tr.alliance = ""

            # Build output tracks: only those updated this frame (no ghosts)
            out_tracks: List[Dict[str, Any]] = []

            for tr in tracks_beta.values():
                if not tr.updated_this_frame:
                    continue
                x1, y1, x2, y2 = tr.last_box
                cx = int(0.5 * (x1 + x2))
                cy = int(0.5 * (y1 + y2))
                out_tracks.append(
                    {
                        "id": tr.id,
                        "orig_id": tr.last_src_id,
                        "class_name": "robot",
                        "confidence": tr.last_conf,
                        "xyxy": [x1, y1, x2, y2],
                        "center": [cx, cy],
                        "team": tr.team,
                        "alliance": tr.alliance,
                    }
                )

            # Pass through fuel (and other classes) unchanged
            out_tracks.extend(fuel_tracks)

            out_line = {
                "frame": frame,
                "timestamp": timestamp,
                "tracks": out_tracks,
            }
            f_out.write(json.dumps(out_line) + "\n")

    print(f"[OK] Wrote team-aware tracks → {out_path}")


if __name__ == "__main__":
    main()

