"""
Event builder: tracks + rules + ROIs → scoring events (2026 REBUILT).

- Fuel in HUB with active HUB → SCORE_hub (attribution via possession / trajectory).
- Robot actions: leave_starting_line (auto), tower_climb (endgame) when ROIs exist.
- Periods and HUB activation from 2026_rules.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

# Project root and src
THIS = Path(__file__).resolve()
SRC_DIR = THIS.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import load_field_rois, load_rules  # noqa: E402

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BallRelease:
    ball_track_id: int
    robot_track_id: int
    robot_team: str
    robot_alliance: str
    release_frame: int
    release_pos_px: Tuple[float, float]
    release_pos_field: Tuple[float, float]


@dataclass
class BallTrajectory:
    track_id: int
    positions: List[Tuple[int, float, float]] = field(default_factory=list)  # (frame, field_x, field_y)

    def add_position(self, frame: int, field_x: float, field_y: float) -> None:
        self.positions.append((frame, field_x, field_y))
        if len(self.positions) > 60:
            self.positions = self.positions[-60:]

    def get_velocity(self) -> Tuple[float, float]:
        if len(self.positions) < 2:
            return (0.0, 0.0)
        pts = self.positions[-10:] if len(self.positions) >= 10 else self.positions
        if pts[-1][0] == pts[0][0]:
            return (0.0, 0.0)
        dt = pts[-1][0] - pts[0][0]
        vx = (pts[-1][1] - pts[0][1]) / dt
        vy = (pts[-1][2] - pts[0][2]) / dt
        return (vx, vy)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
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


def point_in_polygon(x: float, y: float, poly: List[List[float]]) -> bool:
    if len(poly) < 3:
        return False
    coords = [(float(px), float(py)) for px, py in poly]
    inside = False
    x0, y0 = coords[-1]
    for x1, y1 in coords:
        if ((y1 > y) != (y0 > y)) and (x < (x0 - x1) * (y - y1) / (y0 - y1 + 1e-12) + x1):
            inside = not inside
        x0, y0 = x1, y1
    return inside


def match_ball_to_release(
    ball_trajectory: BallTrajectory,
    release_candidates: List[BallRelease],
    max_frames_back: int = 90,
    max_distance_m: float = 3.0,
) -> Optional[BallRelease]:
    if len(ball_trajectory.positions) < 3:
        return None
    vx, vy = ball_trajectory.get_velocity()
    if abs(vx) < 1e-6 and abs(vy) < 1e-6:
        return None
    score_frame, score_x, score_y = ball_trajectory.positions[-1]
    best_release = None
    best_distance = float("inf")
    for release in release_candidates:
        frames_back = score_frame - release.release_frame
        if frames_back < 0 or frames_back > max_frames_back:
            continue
        projected_x = score_x - vx * frames_back
        projected_y = score_y - vy * frames_back
        rel_x, rel_y = release.release_pos_field
        distance = ((projected_x - rel_x) ** 2 + (projected_y - rel_y) ** 2) ** 0.5
        if distance < best_distance and distance < max_distance_m:
            best_distance = distance
            best_release = release
    return best_release


def pixel_to_field_from_rois(field_rois: Any) -> Tuple[Tuple[int, int], np.ndarray]:
    """Return ((vx, vy), homography 3x3) for transforming pixel to field coords."""
    cam = field_rois.camera
    H = np.array(cam.homography, dtype=np.float64)
    vr = cam.video_rect
    if vr is not None and len(vr) >= 2:
        vx, vy = int(vr[0]), int(vr[1])
    else:
        vx, vy = 0, 0
    return (vx, vy), H


def project_px_to_field(cx: float, cy: float, video_rect: Tuple[int, int], H: np.ndarray) -> Tuple[float, float]:
    vx, vy = video_rect
    p = np.array([cx - vx, cy - vy, 1.0], dtype=np.float64)
    q = H @ p
    q = q / max(1e-9, q[2])
    return float(q[0]), float(q[1])


def get_period_at(t_s: float, periods_raw: List[Dict]) -> Optional[Dict]:
    for p in periods_raw:
        start = float(p.get("start_s", 0))
        end = float(p.get("end_s", 0))
        grace = float(p.get("grace_s", 0))
        if start <= t_s <= end + grace:
            return p
    return None


def hub_active_for_alliance(
    t_s: float,
    period: Optional[Dict],
    auto_winner: Optional[str],
    hub_activation: Dict,
    teleop_override: Optional[str] = None,
) -> Tuple[bool, bool]:
    """Return (red_active, blue_active)."""
    if period is None:
        return False, False
    # If teleop override is "both", treat all periods as both hubs active (e.g. leagues without shift rule)
    if teleop_override == "both":
        return True, True
    hub_val = period.get("hub_active")
    if hub_val == "both":
        return True, True
    if hub_val == "auto_winner":
        if auto_winner == "red":
            return True, False
        if auto_winner == "blue":
            return False, True
        return False, False
    if hub_val == "auto_loser":
        if auto_winner == "red":
            return False, True
        if auto_winner == "blue":
            return True, False
        return False, False
    return False, False


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Simple IoU helper for [x1,y1,x2,y2] robot boxes."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Build events from tracks using 2026 rules (HUB, periods, robot actions).")
    ap.add_argument("--tracks", required=True, help="Tracks JSONL path")
    ap.add_argument("--cameras", default="", help="cameras.json path. When provided with --layout and --view, its homography is used for pixel→field projection (recommended over ROIs file homography).")
    ap.add_argument("--layout", default="", help="Layout key in cameras.json (e.g. einstein_reefscapes)")
    ap.add_argument("--view", default="top_fullfield", help="View key under layout (e.g. top_fullfield)")
    ap.add_argument("--rois", required=True, help="Field ROIs YAML (2026_field_rois.yaml)")
    ap.add_argument("--rules", required=True, help="Rules YAML (2026_rules.yaml)")
    ap.add_argument("--out", required=True, help="Output events JSONL path")
    ap.add_argument("--pos_radius_px", type=float, default=150.0, help="Possession radius (px)")
    ap.add_argument("--max_flight_frames", type=int, default=90, help="Max frames for trajectory attribution")
    ap.add_argument("--trajectory_min_frames", type=int, default=5, help="Min trajectory points for velocity")
    ap.add_argument("--event_cooldown_frames", type=int, default=6, help="Dedupe same team/event within N frames")
    ap.add_argument("--team_binding", default="", help="Optional team_binding.json path")
    args = ap.parse_args()

    # Load config
    rules_path = Path(args.rules).resolve()
    rois_path = Path(args.rois).resolve()
    with open(rules_path, "r", encoding="utf-8") as f:
        rules_data = yaml.safe_load(f) or {}
    if not isinstance(rules_data, dict):
        rules_data = {}
    rules = load_rules(rules_path)
    field = load_field_rois(rois_path)

    # Homography: prefer cameras.json (for the actual recording layout) over ROIs file
    if args.cameras.strip() and args.layout.strip() and args.view.strip():
        from utils.config import load_cameras_json  # noqa: E402
        cam_info = load_cameras_json(Path(args.cameras).resolve(), args.layout, args.view)
        H = np.array(cam_info.homography, dtype=np.float64)
        vr = cam_info.video_rect
        if vr is not None and len(vr) >= 2:
            video_rect: Tuple[int, int] = (int(vr[0]), int(vr[1]))
        else:
            video_rect = (0, 0)
        print(f"[homography] Using cameras.json: layout={args.layout}, view={args.view}", flush=True)
    else:
        video_rect, H = pixel_to_field_from_rois(field)
        print(f"[homography] Using ROIs file: {rois_path.name} (consider passing --cameras/--layout/--view for correct projection)", flush=True)

    def pixel_to_field(cx: float, cy: float) -> Tuple[float, float]:
        return project_px_to_field(cx, cy, video_rect, H)

    # Flatten ROIs: (alliance, roi_key, polygons). Support blue.hub, red.hub, blue.climb_*, and rois["climb"].low/mid/high as red
    rois_flat: List[Tuple[str, str, List[List[List[float]]]]] = []
    raw_rois = field.rois
    for ally in ("blue", "red"):
        if ally not in raw_rois:
            continue
        top = raw_rois[ally]
        if isinstance(top, dict):
            for k, v in top.items():
                if isinstance(v, dict) and "polygons" in v:
                    rois_flat.append((ally, k, v["polygons"]))
    if "climb" in raw_rois and isinstance(raw_rois["climb"], dict):
        for level, level_val in raw_rois["climb"].items():
            if isinstance(level_val, dict) and "polygons" in level_val:
                rois_flat.append(("red", f"climb_{level}", level_val["polygons"]))

    def point_in_rois(fx: float, fy: float, roi_key_filter: Optional[str] = None) -> List[Tuple[str, str]]:
        hits: List[Tuple[str, str]] = []
        for ally, roi_key, polygons in rois_flat:
            if roi_key_filter is not None and roi_key != roi_key_filter:
                continue
            for poly in polygons:
                if point_in_polygon(fx, fy, poly):
                    hits.append((roi_key, ally))
                    break
        return hits

    periods_raw = rules_data.get("periods") or []
    hub_activation = rules_data.get("hub_activation") or {}
    tie_breaker = (hub_activation.get("tie_breaker") or "blue").lower()
    hub_teleop_override = (rules_data.get("hub_teleop_override") or "").strip().lower() or None  # "both" = both hubs active in teleop

    # Team binding (optional)
    PROJECT_ROOT = THIS.parents[2]
    id_to_team: Dict[int, Tuple[str, str]] = {}
    binding_path = (Path(args.team_binding).resolve() if args.team_binding.strip() else PROJECT_ROOT / "outputs" / "identity" / "team_binding.json")
    tracks_path = Path(args.tracks).resolve()
    if not tracks_path.exists():
        print(f"[ERROR] Tracks not found: {tracks_path}", file=sys.stderr)
        sys.exit(1)

    if binding_path.exists():
        try:
            tb = json.loads(binding_path.read_text(encoding="utf-8"))
            for ally in ("blue", "red"):
                for k, v in (tb.get(ally) or {}).items():
                    try:
                        id_to_team[int(k)] = (str(v), ally)
                    except Exception:
                        pass
            # Resolve "orphan" bindings (detections with no track at label time) to track IDs by position
            orphan_by_frame = tb.get("orphan_bindings_by_frame") or {}
            if orphan_by_frame:
                tr_by_frame: Dict[int, List[Tuple[int, List[float]]]] = {}
                with open(tracks_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        frame_data = json.loads(line)
                        frame = int(frame_data.get("frame", 0))
                        tracks = frame_data.get("tracks", [])
                        robot_tracks = [
                            (int(t["id"]), list(t["xyxy"]))
                            for t in tracks
                            if (t.get("class_name") or "").lower() in ("robot",)
                        ]
                        if robot_tracks:
                            tr_by_frame[frame] = robot_tracks
                orphan_iou_thresh = 0.2
                max_frame_dist = 30
                frames_sorted = sorted(tr_by_frame.keys())
                for frame_str, bindings in orphan_by_frame.items():
                    try:
                        frame = int(frame_str)
                    except Exception:
                        continue
                    for ob in bindings:
                        xyxy = ob.get("xyxy")
                        team = ob.get("team")
                        alliance = ob.get("alliance", "red")
                        if not xyxy or len(xyxy) != 4 or not team:
                            continue
                        xyxy_t = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                        best_tid: Optional[int] = None
                        best_iou = 0.0
                        # Search this frame and nearby frames
                        for f in frames_sorted:
                            if abs(f - frame) > max_frame_dist:
                                continue
                            for tid, tr_xyxy in tr_by_frame.get(f, []):
                                if tid in id_to_team:
                                    continue
                                iou = iou_xyxy(xyxy_t, (tr_xyxy[0], tr_xyxy[1], tr_xyxy[2], tr_xyxy[3]))
                                if iou > best_iou and iou >= orphan_iou_thresh:
                                    best_iou = iou
                                    best_tid = tid
                        if best_tid is not None:
                            id_to_team[best_tid] = (str(team), alliance)
        except Exception:
            pass

    # State
    ball_trajectories: Dict[int, BallTrajectory] = {}
    ball_possession: Dict[int, Tuple[int, str, str]] = {}
    ball_release_registry: Dict[int, BallRelease] = {}
    recent_releases: List[BallRelease] = []
    scored_ball_ids: set = set()
    last_emit: Dict[Tuple[str, str, str], int] = {}
    auto_red_fuel = 0
    auto_blue_fuel = 0
    auto_winner: Optional[str] = None
    cooldown = args.event_cooldown_frames
    max_flight = args.max_flight_frames
    pos_radius = args.pos_radius_px
    # For propagating team labels when track IDs change:
    prev_labeled_robots: List[Tuple[Tuple[int, int, int, int], str, str]] = []
    alias_iou_thresh = 0.6

    out_path = Path(args.out).resolve()
    csv_path = out_path.with_suffix(".csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    events_csv_rows: List[Tuple[int, str, str, str, str]] = []

    # Debug counters (why scores might be low)
    debug = {
        "frames_processed": 0,
        "fuel_ball_appearances": 0,
        "hub_hits_total": 0,
        "skipped_already_scored": 0,
        "skipped_hub_inactive": 0,
        "skipped_cooldown_or_same_team": 0,
        "emitted": 0,
        "hub_teleop_override": hub_teleop_override,
        "sample_hub_inactive": [],
        "auto_winner_set": None,
    }

    with open(tracks_path, "r", encoding="utf-8") as f_in:
        with open(out_path, "w", encoding="utf-8") as f_jsonl:
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                frame_data = json.loads(line)
                frame = int(frame_data.get("frame", 0))
                timestamp = float(frame_data.get("timestamp", 0.0))
                t_s = timestamp
                tracks = frame_data.get("tracks", [])

                robot_tracks = [t for t in tracks if (t.get("class_name") or "").lower() in ("robot",)]
                fuel_tracks = [t for t in tracks if (t.get("class_name") or "").upper() == "FUEL"]
                debug["frames_processed"] += 1
                debug["fuel_ball_appearances"] += len(fuel_tracks)

                # ------------------------------------------------------------------
                # Propagate team mapping when a new robot ID clearly continues
                # the same physical robot as a previously labeled ID.
                # ------------------------------------------------------------------
                if prev_labeled_robots:
                    for rt in robot_tracks:
                        tid = int(rt["id"])
                        if tid in id_to_team:
                            continue
                        x1, y1, x2, y2 = rt["xyxy"]
                        cur_box = (int(x1), int(y1), int(x2), int(y2))
                        best_team = ""
                        best_alliance = ""
                        best_iou = 0.0
                        for prev_box, prev_team, prev_alliance in prev_labeled_robots:
                            iou = iou_xyxy(prev_box, cur_box)
                            if iou > best_iou:
                                best_iou = iou
                                best_team = prev_team
                                best_alliance = prev_alliance
                        if best_team and best_iou >= alias_iou_thresh:
                            id_to_team[tid] = (best_team, best_alliance)

                period = get_period_at(t_s, periods_raw)
                if auto_winner is None and period and period.get("name") != "auto" and t_s >= 20:
                    auto_winner = "red" if auto_red_fuel > auto_blue_fuel else "blue" if auto_blue_fuel < auto_red_fuel else tie_breaker
                    debug["auto_winner_set"] = {"auto_red_fuel": auto_red_fuel, "auto_blue_fuel": auto_blue_fuel, "auto_winner": auto_winner}
                red_hub_active, blue_hub_active = hub_active_for_alliance(t_s, period, auto_winner, hub_activation, hub_teleop_override)

                events_this_frame: List[Dict[str, Any]] = []
                emitted_teams_this_frame: set = set()

                # ---- Fuel: update trajectories and check HUB ----
                for ft in fuel_tracks:
                    ball_id = int(ft["id"])
                    x1, y1, x2, y2 = ft["xyxy"]
                    bcx = 0.5 * (x1 + x2)
                    bcy = 0.5 * (y1 + y2)
                    bfx, bfy = pixel_to_field(bcx, bcy)

                    if ball_id not in ball_trajectories:
                        ball_trajectories[ball_id] = BallTrajectory(track_id=ball_id)
                    ball_trajectories[ball_id].add_position(frame, bfx, bfy)

                    hub_hits = point_in_rois(bfx, bfy, roi_key_filter="hub")
                    if not hub_hits:
                        continue
                    debug["hub_hits_total"] += 1
                    if ball_id in scored_ball_ids:
                        debug["skipped_already_scored"] += 1
                        continue
                    roi_key, alliance = hub_hits[0]
                    hub_ok = (alliance == "red" and red_hub_active) or (alliance == "blue" and blue_hub_active)
                    if not hub_ok:
                        debug["skipped_hub_inactive"] += 1
                        if len(debug["sample_hub_inactive"]) < 5:
                            debug["sample_hub_inactive"].append({
                                "frame": frame, "t_s": round(t_s, 2),
                                "period": (period.get("name") if period else None),
                                "red_hub_active": red_hub_active, "blue_hub_active": blue_hub_active,
                                "alliance": alliance,
                            })
                        continue

                    attributed_team = ""
                    attributed_alliance = alliance
                    if ball_id in ball_release_registry:
                        r = ball_release_registry[ball_id]
                        attributed_team = r.robot_team
                        attributed_alliance = r.robot_alliance
                    else:
                        traj = ball_trajectories.get(ball_id)
                        if traj and len(traj.positions) >= args.trajectory_min_frames:
                            match_r = match_ball_to_release(traj, recent_releases, max_frames_back=max_flight)
                            if match_r:
                                attributed_team = match_r.robot_team
                                attributed_alliance = match_r.robot_alliance

                    team_key = attributed_team if attributed_team else f"ally:{attributed_alliance}"
                    key = (team_key, "SCORE_hub", roi_key)
                    last = last_emit.get(key, -99999)
                    if attributed_team and attributed_team in emitted_teams_this_frame:
                        debug["skipped_cooldown_or_same_team"] += 1
                    elif frame - last < cooldown:
                        debug["skipped_cooldown_or_same_team"] += 1
                    elif frame - last >= cooldown:
                        debug["emitted"] += 1
                        events_this_frame.append({
                            "event": "SCORE_hub",
                            "detail": roi_key,
                            "team": attributed_team,
                            "alliance": attributed_alliance,
                        })
                        events_csv_rows.append((frame, attributed_team, attributed_alliance, "SCORE_hub", roi_key))
                        last_emit[key] = frame
                        scored_ball_ids.add(ball_id)
                        if attributed_team:
                            emitted_teams_this_frame.add(attributed_team)
                        if period and period.get("name") == "auto":
                            if attributed_alliance == "red":
                                auto_red_fuel += 1
                            elif attributed_alliance == "blue":
                                auto_blue_fuel += 1

                recent_releases[:] = [r for r in recent_releases if frame - r.release_frame <= max_flight]

                # ---- Robot: ball possession and release ----
                for rt in robot_tracks:
                    tid = int(rt["id"])
                    team = (rt.get("team") or "") or (id_to_team.get(tid) or ("", ""))[0]
                    alliance = (rt.get("alliance") or "") or (id_to_team.get(tid) or ("", ""))[1]
                    x1, y1, x2, y2 = rt["xyxy"]
                    rcx = 0.5 * (x1 + x2)
                    rcy = 0.5 * (y1 + y2)

                    for ft in fuel_tracks:
                        ball_id = int(ft["id"])
                        bx1, by1, bx2, by2 = ft["xyxy"]
                        bcx = 0.5 * (bx1 + bx2)
                        bcy = 0.5 * (by1 + by2)
                        dist = ((rcx - bcx) ** 2 + (rcy - bcy) ** 2) ** 0.5
                        if dist < pos_radius:
                            if ball_id not in ball_possession:
                                ball_possession[ball_id] = (tid, team, alliance)
                        else:
                            if ball_id in ball_possession:
                                pr, pt, pa = ball_possession[ball_id]
                                if pr == tid:
                                    bfx, bfy = pixel_to_field(bcx, bcy)
                                    ball_release_registry[ball_id] = BallRelease(
                                        ball_track_id=ball_id,
                                        robot_track_id=tid,
                                        robot_team=pt,
                                        robot_alliance=pa,
                                        release_frame=frame,
                                        release_pos_px=(bcx, bcy),
                                        release_pos_field=(bfx, bfy),
                                    )
                                    recent_releases.append(ball_release_registry[ball_id])
                                    del ball_possession[ball_id]

                # Update previous labeled robots for next frame
                prev_labeled_robots = []
                for rt in robot_tracks:
                    tid = int(rt["id"])
                    team, ally = id_to_team.get(tid, ("", ""))
                    if team:
                        x1, y1, x2, y2 = rt["xyxy"]
                        prev_labeled_robots.append(((int(x1), int(y1), int(x2), int(y2)), team, ally))

                out_line = {"frame": frame, "timestamp": timestamp, "events": events_this_frame}
                f_jsonl.write(json.dumps(out_line) + "\n")

    # Robot actions: leave_starting_line (auto end), tower_climb (endgame end) – require ROIs
    # Optional: if robot_starting_line / tower_contact_zone exist in ROIs, evaluate at period end
    # (Skipped here if ROIs don't define them; can be added when polygons are in 2026_field_rois.)

    with open(csv_path, "w", encoding="utf-8", newline="") as f_csv:
        w = csv.writer(f_csv)
        w.writerow(["frame", "team", "alliance", "event", "detail"])
        for row in events_csv_rows:
            w.writerow(row)

    # Write debug summary (why scores might be low)
    debug_path = out_path.with_name(out_path.stem + "_builder_debug.json")
    try:
        with open(debug_path, "w", encoding="utf-8") as fdbg:
            json.dump(debug, fdbg, indent=2)
        print(f"Builder debug: {debug_path}", flush=True)
        print(f"  [debug] frames={debug['frames_processed']} fuel_appearances={debug['fuel_ball_appearances']} "
              f"hub_hits={debug['hub_hits_total']} skipped_scored={debug['skipped_already_scored']} "
              f"skipped_hub_inactive={debug['skipped_hub_inactive']} skipped_cooldown={debug.get('skipped_cooldown_or_same_team', 0)} emitted={debug['emitted']}", flush=True)
        if debug.get("auto_winner_set"):
            print(f"  [debug] auto_winner: {debug['auto_winner_set']}", flush=True)
        if debug.get("hub_teleop_override"):
            print(f"  [debug] hub_teleop_override={debug['hub_teleop_override']} (both hubs active in teleop)", flush=True)
    except Exception:
        pass
    print(f"Events JSONL: {out_path}")
    print(f"Events CSV:  {csv_path}")


if __name__ == "__main__":
    main()
