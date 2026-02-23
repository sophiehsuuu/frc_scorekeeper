import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

import cv2  # noqa: E402
from utils.video import VideoReader  # type: ignore  # noqa: E402
from tracking.bytetrack import Tracker  # type: ignore  # noqa: E402


# Colors for different object classes
CLASS_COLORS = {
	"robot": (0, 255, 0),    # Green
	"fuel": (0, 165, 255),   # Orange
}


def draw_tracks(frame, tracks, color=(0, 255, 0)):
	for tr in tracks:
		x1, y1, x2, y2 = tr["xyxy"]
		cls_name = tr.get("cls_name", "robot").lower()
		draw_color = CLASS_COLORS.get(cls_name, color)
		cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 2)
		label = f"{cls_name[0].upper()}{tr['id']}"  # R1, F1, etc.
		cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
		cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
	return frame


def parse_map_str(s: str) -> Dict[int, str]:
	out: Dict[int, str] = {}
	for token in s.split(","):
		token = token.strip()
		if not token:
			continue
		lhs, rhs = token.split("=")
		out[int(lhs.strip())] = rhs.strip()
	return out


def ask_alliance_binding(preview_frame_path: Optional[Path], panel_hint: str = "") -> Dict[str, Dict[int, str]]:
	print("\nTeam binding (you may map multiple IDs to the same team; useful for multi-panel).")
	if preview_frame_path is not None:
		print(f"Preview saved: {preview_frame_path}")
	if panel_hint:
		print(f"Panel: {panel_hint}")
	print("Provide Blue and Red separately as 'id=team,id=team,...'.")
	print("Example (Blue): 3=254,1=971,2=1678   Example (Red): 5=4414,6=9711,4=8")
	while True:
		try:
			blue_s = input("Blue: ").strip()
			red_s = input("Red : ").strip()
			blue_map = parse_map_str(blue_s) if blue_s else {}
			red_map = parse_map_str(red_s) if red_s else {}
			if not blue_map and not red_map:
				print("No mappings entered. Try again.")
				continue
			return {"blue": blue_map, "red": red_map}
		except Exception:
			print("Invalid format. Try again.")


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Track robots and fuel balls from detection JSONL and bind team numbers interactively.")
	ap.add_argument("--in_jsonl", required=True, help="Input detections JSONL (from detect_to_jsonl.py)")
	ap.add_argument("--video", default="", help="Optional source video for preview image")
	default_out = PROJECT_ROOT / "outputs" / "tracks" / "tracks.jsonl"
	ap.add_argument("--out_jsonl", default=str(default_out), help="Output tracks JSONL")
	ap.add_argument("--min_conf", type=float, default=0.6, help="Min confidence for robot detections")
	ap.add_argument("--min_conf_fuel", type=float, default=0.4, help="Min confidence for fuel ball detections")
	ap.add_argument("--iou_thresh", type=float, default=0.6)
	ap.add_argument("--max_age", type=int, default=45)
	ap.add_argument("--persist_age", type=int, default=90, help="Keep lost IDs this many frames for reattachment")
	ap.add_argument("--reattach_iou", type=float, default=0.2, help="Min IOU to reattach a lost ID to a new detection")
	ap.add_argument("--reattach_radius_px", type=int, default=150, help="Fallback radius in px to reattach if IOU is small")
	ap.add_argument("--start_s", type=float, default=7.0)
	ap.add_argument("--starttime", type=float, default=None, help="Alias for start time in seconds, e.g., --starttime 7")
	ap.add_argument("--end_margin_s", type=float, default=24.0)
	ap.add_argument("--blue_map", type=str, default="", help="Optional Blue mapping 'id=team,id=team,id=team'")
	ap.add_argument("--red_map", type=str, default="", help="Optional Red mapping 'id=team,id=team,id=team'")
	ap.add_argument("--panel", type=str, default="", help="Optional panel hint to display in the binding prompt, e.g., 'top' or 'bottom'")
	ap.add_argument("--rect", type=str, default="", help="Optional crop gate 'x1,y1,x2,y2' – keep detections whose centers fall inside")
	ap.add_argument("--min_area_px", type=int, default=800, help="Discard robot boxes with smaller pixel area")
	ap.add_argument("--min_area_fuel_px", type=int, default=100, help="Discard fuel boxes with smaller pixel area")
	ap.add_argument("--top_k", type=int, default=12, help="Keep at most K highest-confidence robot detections per frame (0=disable)")
	ap.add_argument("--bind_min", type=int, default=6, help="Min active tracks to trigger binding prompt (set 1 for panel labeling)")
	ap.add_argument("--force_bind", action="store_true", help="Force binding prompt at first opportunity")
	ap.add_argument("--track_fuel", action="store_true", help="Also track fuel balls (requires 'fuel' class in detections)")
	ap.add_argument("--game_year", type=str, default="2026", help="Game year (2025 uses coral/algae, 2026 uses fuel)")
	args = ap.parse_args()

	# Allow --starttime to override --start_s if provided
	if args.starttime is not None:
		args.start_s = float(args.starttime)

	in_path = Path(args.in_jsonl)
	out_path = Path(args.out_jsonl)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	# Optional rect gate
	rect_gate = None
	if args.rect:
		try:
			r = [int(v) for v in args.rect.split(",")]
			if len(r) == 4 and r[2] > r[0] and r[3] > r[1]:
				rect_gate = (r[0], r[1], r[2], r[3])
		except Exception:
			rect_gate = None

	# Prepare video for preview (optional)
	vr = None
	fps = None
	total_frames = None
	start_frame = None
	end_frame_exclusive = None
	if args.video:
		vr = VideoReader(args.video)
		vr.open()
		assert vr.info is not None
		fps = vr.info.fps
		total_frames = vr.info.frame_count
		start_frame = max(0, int(args.start_s * fps))
		end_frame_exclusive = max(0, int(total_frames - args.end_margin_s * fps)) if total_frames > 0 else None

	# Create trackers for each object class
	robot_tracker = Tracker.for_class("robot", min_conf=args.min_conf)
	fuel_tracker = Tracker.for_class("fuel", min_conf=args.min_conf_fuel) if args.track_fuel else None
	
	# ID offset for fuel tracks to avoid collision with robot IDs
	FUEL_ID_OFFSET = 10000

	# Optional pre-provided alliance maps
	alliance_binding: Dict[str, Dict[int, str]] = {"blue": {}, "red": {}}
	if args.blue_map:
		alliance_binding["blue"] = parse_map_str(args.blue_map)
	if args.red_map:
		alliance_binding["red"] = parse_map_str(args.red_map)

	team_binding: Dict[int, str] = {}  # flat id->team for quick annotation
	if alliance_binding["blue"] and alliance_binding["red"]:
		team_binding.update(alliance_binding["blue"])
		team_binding.update(alliance_binding["red"])

	preview_saved = False

	with open(in_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
		for line in f_in:
			js = json.loads(line)
			frame_i = int(js["frame"])
			dets = js.get("detections") or []

			# Respect end window if we know frame count
			if end_frame_exclusive is not None and frame_i >= end_frame_exclusive:
				break

			# Filter detections by class
			robots = []
			fuels = []
			for d in dets:
				cls_name = (d.get("cls_name") or "").lower()
				x1, y1, x2, y2 = d["xyxy"]
				area = max(0, x2 - x1) * max(0, y2 - y1)
				cx = (x1 + x2) * 0.5
				cy = (y1 + y2) * 0.5
				
				# Apply rect gate if specified
				if rect_gate is not None:
					rx1, ry1, rx2, ry2 = rect_gate
					if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
						continue
				
				if cls_name == "robot":
					if area < args.min_area_px:
						continue
					robots.append({"xyxy": [x1, y1, x2, y2], "conf": d.get("conf", 0.0), "cls_name": "robot"})
				elif cls_name == "fuel" and args.track_fuel:
					if area < args.min_area_fuel_px:
						continue
					fuels.append({"xyxy": [x1, y1, x2, y2], "conf": d.get("conf", 0.0), "cls_name": "fuel"})
			
			# Keep only top-K robots by confidence if requested
			if args.top_k and args.top_k > 0 and len(robots) > args.top_k:
				robots = sorted(robots, key=lambda r: float(r.get("conf", 0.0)), reverse=True)[:args.top_k]

			# Update trackers
			active_robots = robot_tracker.update(robots)
			active_fuels = fuel_tracker.update(fuels) if fuel_tracker else []

			# Prepare output tracks row
			row_tracks: List[Dict] = []
			
			# Add robot tracks
			for tr in active_robots:
				x1, y1, x2, y2 = tr.xyxy
				row_tracks.append({
					"id": tr.id,
					"cls_name": tr.cls_name,
					"conf": tr.conf,
					"xyxy": [x1, y1, x2, y2],
					"velocity": list(tr.velocity),
				})
			
			# Add fuel tracks (with ID offset to avoid collision)
			for tr in active_fuels:
				x1, y1, x2, y2 = tr.xyxy
				row_tracks.append({
					"id": tr.id + FUEL_ID_OFFSET,
					"cls_name": tr.cls_name,
					"conf": tr.conf,
					"xyxy": [x1, y1, x2, y2],
					"velocity": list(tr.velocity),
				})

			# If we have enough active robots (or forced) and no binding yet, save a preview and ask mapping
			robot_tracks = [t for t in row_tracks if t.get("cls_name", "").lower() == "robot"]
			ready_for_binding = (len(team_binding) == 0) and (args.force_bind or (len({t["id"] for t in robot_tracks}) >= args.bind_min))
			# Enforce start time for binding if fps known
			if ready_for_binding and start_frame is not None and frame_i < start_frame:
				ready_for_binding = False

			if ready_for_binding:
				preview_frame_path = None
				if vr is not None and not preview_saved:
					# naive seek by reading frames until frame_i
					img = None
					for idx, fr in vr.frames():
						if idx == frame_i:
							img = fr
							break
					if img is not None:
						img = draw_tracks(img, row_tracks)
						preview_frame_path = PROJECT_ROOT / "outputs" / "frames" / "track_bind_preview.png"
						preview_frame_path.parent.mkdir(parents=True, exist_ok=True)
						cv2.imwrite(str(preview_frame_path), img)
						preview_saved = True

				# Interactive blue/red binding unless provided on CLI
				if not (alliance_binding["blue"] and alliance_binding["red"]):
					new_map = ask_alliance_binding(preview_frame_path, panel_hint=args.panel)
					# merge into existing
					for ally in ("blue", "red"):
						alliance_binding[ally].update(new_map.get(ally, {}))
				team_binding = {}
				team_binding.update(alliance_binding["blue"])
				team_binding.update(alliance_binding["red"])

			# Attach team numbers if binding exists
			for t in row_tracks:
				tid = t["id"]
				if tid in (alliance_binding["blue"] or {}):
					t["team"] = alliance_binding["blue"][tid]
					t["alliance"] = "blue"
				elif tid in (alliance_binding["red"] or {}):
					t["team"] = alliance_binding["red"][tid]
					t["alliance"] = "red"
				elif tid in team_binding:
					t["team"] = team_binding[tid]


			f_out.write(json.dumps({"frame": frame_i, "tracks": row_tracks}) + "\n")

	if vr is not None:
		vr.close()

	# Save binding for reuse
	if alliance_binding["blue"] or alliance_binding["red"]:
		tb_path = PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"
		tb_path.parent.mkdir(parents=True, exist_ok=True)
		# merge with existing if present
		existing = {"blue": {}, "red": {}}
		try:
			if tb_path.exists():
				with open(tb_path, "r", encoding="utf-8") as f:
					existing = json.load(f) or existing
		except Exception:
			existing = {"blue": {}, "red": {}}
		for ally in ("blue", "red"):
			existing.setdefault(ally, {})
			# keys must be strings in JSON
			for k, v in alliance_binding[ally].items():
				existing[ally][str(k)] = v
		with open(tb_path, "w", encoding="utf-8") as f:
			json.dump(existing, f, indent=2)
		print(f"[OK] wrote team binding to {tb_path}")

	print(f"[OK] wrote tracks JSONL to {out_path}")


if __name__ == "__main__":
	main()


