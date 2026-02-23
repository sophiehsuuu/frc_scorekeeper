import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

import sys
import numpy as np

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import load_rules, load_field_rois  # type: ignore  # noqa: E402


# ID offset used for fuel tracks in track_jsonl.py
FUEL_ID_OFFSET = 10000


@dataclass
class BallRelease:
    """Records a ball release event for attribution."""
    ball_track_id: int
    robot_track_id: int
    robot_team: str
    robot_alliance: str
    release_frame: int
    release_pos_px: Tuple[float, float]
    release_pos_field: Tuple[float, float]
    ball_velocity: Tuple[float, float] = (0.0, 0.0)


@dataclass
class BallTrajectory:
    """Tracks ball position history for trajectory analysis."""
    track_id: int
    positions: List[Tuple[int, float, float]] = field(default_factory=list)  # (frame, field_x, field_y)
    
    def add_position(self, frame: int, field_x: float, field_y: float) -> None:
        self.positions.append((frame, field_x, field_y))
        # Keep only last 60 frames
        if len(self.positions) > 60:
            self.positions = self.positions[-60:]
    
    def get_velocity(self) -> Tuple[float, float]:
        """Calculate average velocity from trajectory."""
        if len(self.positions) < 2:
            return (0.0, 0.0)
        # Use last 10 positions for velocity calculation
        pts = self.positions[-10:] if len(self.positions) >= 10 else self.positions
        if pts[-1][0] == pts[0][0]:
            return (0.0, 0.0)
        dt = pts[-1][0] - pts[0][0]
        vx = (pts[-1][1] - pts[0][1]) / dt
        vy = (pts[-1][2] - pts[0][2]) / dt
        return (vx, vy)


def load_zone_hits(path: Path) -> Dict[Tuple[int, int], List[str]]:
    by_frame_id: Dict[Tuple[int, int], List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx_frame = header.index("frame")
        idx_id = header.index("id")
        idx_rk = header.index("roi_key")
        idx_in = header.index("in_zone")
        for line in f:
            row = line.strip().split(",")
            if len(row) < max(idx_frame, idx_id, idx_rk, idx_in) + 1:
                continue
            if row[idx_in] != "1":
                continue
            key = (int(row[idx_frame]), int(row[idx_id]))
            by_frame_id.setdefault(key, []).append(row[idx_rk])
    return by_frame_id


def match_ball_to_release(
    ball_trajectory: BallTrajectory,
    release_candidates: List[BallRelease],
    max_frames_back: int = 90,
) -> Optional[BallRelease]:
    """
    Match a scored ball to its releasing robot using trajectory analysis.
    Projects ball trajectory backwards to find which release position it originated from.
    """
    if len(ball_trajectory.positions) < 3:
        return None
    
    # Calculate ball velocity
    vx, vy = ball_trajectory.get_velocity()
    if abs(vx) < 0.001 and abs(vy) < 0.001:
        return None
    
    # Get most recent position (scoring position)
    score_frame, score_x, score_y = ball_trajectory.positions[-1]
    
    best_release = None
    best_distance = float('inf')
    
    for release in release_candidates:
        frames_back = score_frame - release.release_frame
        if frames_back < 0 or frames_back > max_frames_back:
            continue
        
        # Project ball position back to release frame
        projected_x = score_x - vx * frames_back
        projected_y = score_y - vy * frames_back
        
        # Calculate distance from projected position to release position
        rel_x, rel_y = release.release_pos_field
        distance = ((projected_x - rel_x) ** 2 + (projected_y - rel_y) ** 2) ** 0.5
        
        # Prefer releases that are closer to the projected trajectory origin
        # Also add time preference (prefer more recent releases)
        score = distance + 0.01 * frames_back
        
        if distance < best_distance and distance < 3.0:  # Max 3m tolerance
            best_distance = distance
            best_release = release
    
    return best_release


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Generate SCORE events by combining detections, tracks, and zone hits (piece-in-ROI, trajectory-based attribution).")
    ap.add_argument("--tracks_jsonl", required=True, help="Track JSONL with pixel xyxy and team/alliance (from track_jsonl.py)")
    ap.add_argument("--detections_jsonl", required=True, help="Detections JSONL (from detect_to_jsonl.py)")
    ap.add_argument("--zone_hits_csv", required=True, help="Zone hits CSV (from zone_hits.py)")
    ap.add_argument("--rules", default=str(PROJECT_ROOT / "configs" / "2026_rules.yaml"))
    ap.add_argument("--field_rois", default=str(PROJECT_ROOT / "configs" / "2026_field_rois.yaml"))
    default_out = PROJECT_ROOT / "outputs" / "events" / "events.csv"
    ap.add_argument("--out_csv", default=str(default_out))
    ap.add_argument("--pos_radius_px", type=float, default=120.0, help="Pixel radius to consider a piece 'held' by a robot.")
    ap.add_argument("--zone_tolerance_frames", type=int, default=25, help="Check piece-in-ROI within +/- N frames around release (2026: 25).")
    ap.add_argument("--debug_csv", type=str, default="", help="Optional: write per-release debug rows here.")
    ap.add_argument("--event_cooldown_frames", type=int, default=6, help="Deduplicate same team/event/detail within this many frames.")
    # Game year
    ap.add_argument("--game_year", type=str, default="2026", choices=["2026"], help="Game year (2026: fuel)")
    ap.add_argument("--max_flight_frames", type=int, default=90, help="Max frames for ball flight time (2026 only)")
    ap.add_argument("--trajectory_min_frames", type=int, default=5, help="Min trajectory points for analysis (2026 only)")
    args = ap.parse_args()

    rules = load_rules(Path(args.rules))
    field = load_field_rois(Path(args.field_rois))

    # Homography to project piece centers (px) -> field meters
    H = np.array(field.camera.homography, dtype=np.float32)
    vx, vy, _, _ = field.camera.video_rect or (0, 0, field.camera.frame_size[0], field.camera.frame_size[1])

    def pixel_to_field(cx: float, cy: float) -> Tuple[float, float]:
        p = np.array([cx - vx, cy - vy, 1.0], dtype=np.float32)
        q = H @ p
        q = q / max(1e-6, q[2])
        return float(q[0]), float(q[1])

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)

    # Determine piece classes based on game year
    if args.game_year == "2026":
        piece_classes = ["fuel"]
    else:
        piece_classes = ["coral", "algae"]

    # Load detections per frame: store both pixel and field centers
    dets_by_frame_px: Dict[int, Dict[str, List[Tuple[float, float]]]] = {}
    dets_by_frame_field: Dict[int, Dict[str, List[Tuple[float, float]]]] = {}
    with open(args.detections_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            frame = int(js["frame"])
            centers_px: Dict[str, List[Tuple[float, float]]] = {c: [] for c in piece_classes}
            centers_field: Dict[str, List[Tuple[float, float]]] = {c: [] for c in piece_classes}
            for d in js.get("detections", []):
                cls_name = (d.get("cls_name") or "").lower()
                if cls_name not in centers_px:
                    continue
                x1, y1, x2, y2 = d["xyxy"]
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                centers_px[cls_name].append((cx, cy))
                fx, fy = pixel_to_field(cx, cy)
                centers_field[cls_name].append((fx, fy))
            dets_by_frame_px[frame] = centers_px
            dets_by_frame_field[frame] = centers_field

    # Load zone hits (still used for debugging/secondary checks)
    zone_hits = load_zone_hits(Path(args.zone_hits_csv))

    # Helper: piece point inside alliance ROI sets
    rois = field.rois  # alliance-specific

    def point_in_polygon(x: float, y: float, poly: List[List[float]]) -> bool:
        """Ray-casting point-in-polygon test."""
        inside = False
        coords = [(float(px), float(py)) for px, py in poly]
        if len(coords) < 3:
            return False
        x0, y0 = coords[-1]
        for x1, y1 in coords:
            if ((y1 > y) != (y0 > y)) and (x < (x0 - x1) * (y - y1) / (y0 - y1 + 1e-12) + x1):
                inside = not inside
            x0, y0 = x1, y1
        return inside

    def piece_rois_at(pt_field: Tuple[float, float], game_year: str = "2026") -> List[Tuple[str, str]]:
        x, y = pt_field
        hits: List[Tuple[str, str]] = []
        
        # Define ROI order based on game year
        if game_year == "2026":
            # 2026: HUB is single scoring zone
            order = ["hub"]
        else:
            # Legacy: coral levels (L4→L1), processor, net
            order = [
                "reef_L4_branches",
                "reef_L3_branches",
                "reef_L2_branches",
                "reef_L1_trough",
                "processor_opening",
                "net_perimeter",
            ]
        
        for rk in order:
            for ally in ("blue", "red"):
                if ally in rois and rk in rois[ally]:
                    for poly in rois[ally][rk].get("polygons", []):
                        if point_in_polygon(x, y, poly):
                            hits.append((rk, ally))
                            break
        return hits

    # Track possession per robot track (robot_track_id -> piece_class)
    state_has: Dict[int, str] = {}
    # Previous frame labeled tracks for identity upkeep
    prev_labeled: List[Dict] = []
    # Dedup: last emitted frame per (team or fallback, event, detail)
    last_emit: Dict[Tuple[str, str, str], int] = {}
    # Dedup within-frame: claimed piece pixels per frame (avoid multi-count)
    claimed_pieces: Dict[int, List[Tuple[float, float]]] = {}
    
    # ===== 2026 Ball-to-Robot Attribution =====
    # Ball release registry: ball_track_id -> BallRelease
    ball_release_registry: Dict[int, BallRelease] = {}
    # Recent releases for trajectory matching (kept for max_flight_frames)
    recent_releases: List[BallRelease] = []
    # Ball trajectories: ball_track_id -> BallTrajectory
    ball_trajectories: Dict[int, BallTrajectory] = {}
    # Ball possession: ball_track_id -> (robot_track_id, robot_team, robot_alliance)
    ball_possession: Dict[int, Tuple[int, str, str]] = {}
    # Scored balls (to avoid double counting)
    scored_ball_ids: set[int] = set()

    def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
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
        a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = a_area + b_area - inter
        if union <= 0:
            return 0.0
        return inter / union

    # Load saved identity binding to fill missing team/alliance
    id_to_team: Dict[int, Tuple[str, str]] = {}
    tb_path = PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"
    if tb_path.exists():
        try:
            with open(tb_path, "r", encoding="utf-8") as f_tb:
                tb = json.load(f_tb)  # {"blue": {"id":"team",...}, "red": {...}}
                for ally in ("blue", "red"):
                    for k, v in (tb.get(ally) or {}).items():
                        try:
                            tid = int(k)
                            id_to_team[tid] = (str(v), ally)
                        except Exception:
                            continue
        except Exception:
            pass

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f_out:
        w = csv.writer(f_out)
        w.writerow(["frame", "team", "alliance", "event", "detail"])

        dbg_writer = None
        dbg_file = None
        if args.debug_csv:
            Path(args.debug_csv).parent.mkdir(parents=True, exist_ok=True)
            dbg_file = open(args.debug_csv, "w", encoding="utf-8", newline="")
            dbg_writer = csv.writer(dbg_file)
            dbg_writer.writerow(["frame","team","alliance","prev_piece","nearest_coral_px","nearest_algae_px","piece_rois_at_release"])

        with open(args.tracks_jsonl, "r", encoding="utf-8") as f_tr:
            for line in f_tr:
                js = json.loads(line)
                frame = int(js["frame"])
                # Per-frame team dedup to avoid double counting when the same robot appears in multiple panels
                emitted_teams_this_frame: set[str] = set()
                
                # Get piece detections for this frame based on game year
                default_pieces = {c: [] for c in piece_classes}
                px = dets_by_frame_px.get(frame, default_pieces)
                fld = dets_by_frame_field.get(frame, default_pieces)
                
                # Separate robot and fuel tracks
                robot_tracks = []
                fuel_tracks = []
                for t in js.get("tracks", []):
                    cls_name = (t.get("cls_name") or "robot").lower()
                    if cls_name == "fuel":
                        fuel_tracks.append(t)
                    else:
                        robot_tracks.append(t)
                
                # ===== 2026: Update ball trajectories and check for scores =====
                if args.game_year == "2026":
                    for ft in fuel_tracks:
                        ball_id = int(ft["id"])
                        x1, y1, x2, y2 = ft["xyxy"]
                        bcx = 0.5 * (x1 + x2)
                        bcy = 0.5 * (y1 + y2)
                        bfx, bfy = pixel_to_field(bcx, bcy)
                        
                        # Update trajectory
                        if ball_id not in ball_trajectories:
                            ball_trajectories[ball_id] = BallTrajectory(track_id=ball_id)
                        ball_trajectories[ball_id].add_position(frame, bfx, bfy)
                        
                        # Check if ball is in a HUB (scoring zone)
                        ball_rois = piece_rois_at((bfx, bfy), game_year="2026")
                        if ball_rois and ball_id not in scored_ball_ids:
                            roi_key, roi_alliance = ball_rois[0]
                            
                            # Try to attribute this score
                            attributed_team = ""
                            attributed_alliance = roi_alliance
                            
                            # First: check release registry
                            if ball_id in ball_release_registry:
                                release = ball_release_registry[ball_id]
                                attributed_team = release.robot_team
                                attributed_alliance = release.robot_alliance
                            else:
                                # Fallback: trajectory analysis
                                traj = ball_trajectories.get(ball_id)
                                if traj and len(traj.positions) >= args.trajectory_min_frames:
                                    matched_release = match_ball_to_release(
                                        traj, recent_releases, max_frames_back=args.max_flight_frames
                                    )
                                    if matched_release:
                                        attributed_team = matched_release.robot_team
                                        attributed_alliance = matched_release.robot_alliance
                            
                            # Emit score event
                            event = "SCORE_hub"
                            detail = roi_key
                            team_key = attributed_team if attributed_team else f"ally:{attributed_alliance}"
                            key = (team_key, event, detail)
                            last = last_emit.get(key, -10**9)
                            
                            if attributed_team and (attributed_team in emitted_teams_this_frame):
                                pass  # Skip duplicate
                            elif frame - last >= args.event_cooldown_frames:
                                w.writerow([frame, attributed_team, attributed_alliance, event, detail])
                                last_emit[key] = frame
                                scored_ball_ids.add(ball_id)
                                if attributed_team:
                                    emitted_teams_this_frame.add(attributed_team)
                    
                    # Clean up old releases
                    recent_releases[:] = [r for r in recent_releases if frame - r.release_frame <= args.max_flight_frames]

                for t in robot_tracks:
                    tid = int(t["id"])
                    team = t.get("team", "") or ""
                    alliance = t.get("alliance", "") or ""
                    if (not team) and (tid in id_to_team):
                        team, alliance = id_to_team[tid]
                    x1, y1, x2, y2 = t["xyxy"]
                    rcx = 0.5 * (x1 + x2)
                    rcy = 0.5 * (y1 + y2)

                    # Identity upkeep: inherit from previous labeled track if IOU is high
                    if not team and prev_labeled:
                        best_iou = 0.0
                        best_team = ""
                        best_alliance = ""
                        for pl in prev_labeled:
                            i = iou_xyxy((x1, y1, x2, y2), tuple(pl["xyxy"]))
                            if i > best_iou and pl["team"]:
                                best_iou = i
                                best_team = pl["team"]
                                best_alliance = pl["alliance"]
                        if best_iou >= 0.45:  # adopt label
                            team = best_team
                            alliance = best_alliance
                            id_to_team[tid] = (team, alliance)

                    # ===== 2026: Track ball possession by ball track ID =====
                    if args.game_year == "2026":
                        # Check which fuel balls are near this robot
                        for ft in fuel_tracks:
                            ball_id = int(ft["id"])
                            bx1, by1, bx2, by2 = ft["xyxy"]
                            bcx = 0.5 * (bx1 + bx2)
                            bcy = 0.5 * (by1 + by2)
                            dist = ((rcx - bcx) ** 2 + (rcy - bcy) ** 2) ** 0.5
                            
                            if dist < args.pos_radius_px:
                                # Robot possesses this ball
                                if ball_id not in ball_possession:
                                    # Acquire possession
                                    ball_possession[ball_id] = (tid, team, alliance)
                            else:
                                # Check if this robot just released this ball
                                if ball_id in ball_possession:
                                    poss_robot_id, poss_team, poss_alliance = ball_possession[ball_id]
                                    if poss_robot_id == tid:
                                        # Robot released this ball - record in registry
                                        bfx, bfy = pixel_to_field(bcx, bcy)
                                        ball_velocity = tuple(ft.get("velocity", [0.0, 0.0]))
                                        release = BallRelease(
                                            ball_track_id=ball_id,
                                            robot_track_id=tid,
                                            robot_team=poss_team,
                                            robot_alliance=poss_alliance,
                                            release_frame=frame,
                                            release_pos_px=(bcx, bcy),
                                            release_pos_field=(bfx, bfy),
                                            ball_velocity=ball_velocity,  # type: ignore
                                        )
                                        ball_release_registry[ball_id] = release
                                        recent_releases.append(release)
                                        del ball_possession[ball_id]
                        
                        # Skip legacy possession tracking for 2026
                        continue
                    
                    # ===== Legacy: Track possession by nearest piece detection =====
                    def nearest_dist_px(class_name: str) -> float:
                        best = 1e12
                        for (cx, cy) in px.get(class_name, []):
                            d2 = (rcx - cx) ** 2 + (rcy - cy) ** 2
                            if d2 < best:
                                best = d2
                        return best ** 0.5

                    has_now = ""
                    min_coral = nearest_dist_px("coral")
                    min_algae = nearest_dist_px("algae")
                    if min_coral < args.pos_radius_px:
                        has_now = "coral"
                    elif min_algae < args.pos_radius_px:
                        has_now = "algae"

                    prev = state_has.get(tid, "")

                    # Acquire possession
                    if prev == "" and has_now != "":
                        state_has[tid] = has_now
                        continue

                    # Release → look for a piece inside scoring ROI; assign to nearest robot
                    if prev != "" and has_now == "":
                        # collect candidate pieces inside ROIs within +/- window
                        # Each hit: (roi_key, ally, piece_field, piece_px, hit_frame)
                        piece_hits: List[Tuple[str, str, Tuple[float,float], Tuple[float,float], int]] = []
                        pre_window = 8  # frames that must be free of same ROI to avoid counting pre-existing pieces
                        for df in range(-args.zone_tolerance_frames, args.zone_tolerance_frames + 1):
                            # field coords list
                            fld_f = dets_by_frame_field.get(frame + df, {"coral": [], "algae": []})
                            px_f = dets_by_frame_px.get(frame + df, {"coral": [], "algae": []})
                            cls = "coral" if prev == "coral" else "algae"
                            for idx, p_field in enumerate(fld_f.get(cls, [])):
                                rk_hits = piece_rois_at(p_field)
                                # Keep only scoring ROIs relevant to class
                                if prev == "coral":
                                    rk_hits = [(rk, ally) for rk, ally in rk_hits if rk.startswith("reef_")]
                                else:
                                    rk_hits = [(rk, ally) for rk, ally in rk_hits if rk in ("processor_opening","net_perimeter")]
                                if rk_hits:
                                    # choose the highest-level for coral (L4→L1)
                                    if prev == "coral":
                                        top = None
                                        top_ally = ""
                                        for level in ("reef_L4_branches","reef_L3_branches","reef_L2_branches","reef_L1_trough"):
                                            for rkk, ally in rk_hits:
                                                if rkk == level:
                                                    top = rkk
                                                    top_ally = ally
                                                    break
                                            if top is not None:
                                                break
                                    else:
                                        top, top_ally = rk_hits[0]

                                    if top is None:
                                        continue

                                    # Skip if same ROI had any piece in preceding frames (avoid pre-existing)
                                    pre_exists = False
                                    for back in range(1, pre_window + 1):
                                        fld_b = dets_by_frame_field.get(frame + df - back, {"coral": [], "algae": []})
                                        for p_prev in fld_b.get(cls, []):
                                            if any((rk_b == top and ally_b == top_ally) for rk_b, ally_b in piece_rois_at(p_prev)):
                                                pre_exists = True
                                                break
                                        if pre_exists:
                                            break
                                    if pre_exists:
                                        continue

                                    piece_hits.append((top, top_ally, p_field, px_f.get(cls, [])[idx] if idx < len(px_f.get(cls, [])) else (rcx, rcy), frame + df))

                        # choose the hit whose piece is nearest (in px) to this robot
                        best = None  # (rk, ally, p_px, hit_frame)
                        best_d = 1e12
                        for rk, ally, _, ppx, hf in piece_hits:
                            # Skip if piece already claimed this frame (same piece double matching)
                            claimed = False
                            for (ccx, ccy) in claimed_pieces.get(hf, []):
                                if (ppx[0] - ccx) ** 2 + (ppx[1] - ccy) ** 2 <= (25.0 ** 2):
                                    claimed = True
                                    break
                            if claimed:
                                continue
                            cx, cy = ppx
                            d2 = (rcx - cx) ** 2 + (rcy - cy) ** 2
                            if d2 < best_d:
                                best_d = d2
                                best = (rk, ally, ppx, hf)

                        if dbg_writer is not None:
                            dbg_writer.writerow([
                                frame, team, alliance, prev,
                                round(min_coral,1), round(min_algae,1),
                                (best[0] if best else "")
                            ])

                        state_has[tid] = ""
                        if best:
                            rk, rk_ally, best_ppx, hit_frame = best
                            # Fallback: if this robot has no team, assign team from nearest labeled robot to the piece
                            if not team:
                                best_team = ""
                                best_ally = ""
                                best_td2 = 1e18
                                pcx, pcy = best_ppx
                                for tt in js.get("tracks", []):
                                    ttid = int(tt["id"])
                                    tteam = tt.get("team", "") or ""
                                    tall = tt.get("alliance", "") or ""
                                    if (not tteam) and (ttid in id_to_team):
                                        tteam, tall = id_to_team[ttid]
                                    if not tteam:
                                        continue
                                    tx1, ty1, tx2, ty2 = tt["xyxy"]
                                    tcx = 0.5 * (tx1 + tx2)
                                    tcy = 0.5 * (ty1 + ty2)
                                    td2 = (pcx - tcx) ** 2 + (pcy - tcy) ** 2
                                    if td2 < best_td2:
                                        best_td2 = td2
                                        best_team = tteam
                                        best_ally = tall
                                if best_team:
                                    team = best_team
                                    alliance = best_ally or rk_ally

                            event = ""
                            detail = rk
                            if prev == "coral":
                                event = f"SCORE_{rk}"
                            else:
                                event = "SCORE_processor" if rk == "processor_opening" else "SCORE_net"

                            # Cooldown-based dedup (use team if present; else fallback by alliance)
                            team_key = team if team else f"ally:{alliance or rk_ally}"
                            key = (team_key, event, detail)
                            last = last_emit.get(key, -10**9)
                            # Per-frame team dedup: do not emit more than one event for the same team in the same frame
                            if team and (team in emitted_teams_this_frame):
                                continue
                            if frame - last >= args.event_cooldown_frames:
                                w.writerow([frame, team, alliance, event, detail])
                                last_emit[key] = frame
                                # Mark piece as claimed at its hit_frame
                                claimed_pieces.setdefault(hit_frame, []).append(best_ppx)
                                if team:
                                    emitted_teams_this_frame.add(team)
                        continue

                    # Maintain
                    state_has[tid] = has_now

                # Update prev_labeled set for next frame (robots only)
                prev_labeled = []
                for t in robot_tracks:
                    tid = int(t["id"])
                    team = t.get("team", "") or ""
                    alliance = t.get("alliance", "") or ""
                    if (not team) and (tid in id_to_team):
                        team, alliance = id_to_team[tid]
                    if team:
                        prev_labeled.append({"xyxy": tuple(t["xyxy"]), "team": team, "alliance": alliance})

    print(f"[OK] wrote {args.out_csv}")
    if dbg_file is not None:
        dbg_file.close()


if __name__ == "__main__":
    main()


