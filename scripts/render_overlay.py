import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import sys
import cv2

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.video import VideoReader, VideoWriter  # type: ignore  # noqa: E402


def safe_int(s: str, default: int = 0) -> int:
	try:
		return int(s)
	except Exception:
		return default


def read_tracks_jsonl(path: Path) -> Dict[int, List[Dict]]:
	by_frame: Dict[int, List[Dict]] = {}
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			js = json.loads(line)
			frame = int(js.get("frame", 0))
			by_frame[frame] = list(js.get("tracks") or [])
	return by_frame


def read_events_csv(path: Path) -> Dict[int, List[Dict]]:
	by_frame: Dict[int, List[Dict]] = {}
	with open(path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			frame = safe_int(row.get("frame") or "0", 0)
			by_frame.setdefault(frame, []).append({
				"team": (row.get("team") or "").strip(),
				"alliance": (row.get("alliance") or "").strip(),
				"event": (row.get("event") or "").strip(),
				"detail": (row.get("detail") or "").strip(),
			})
	return by_frame


def read_detections_jsonl(path: Path) -> Dict[int, List[Dict]]:
	by_frame: Dict[int, List[Dict]] = {}
	with open(path, "r", encoding="utf-8") as f:
		for line in f:
			js = json.loads(line)
			frame = int(js.get("frame", 0))
			dets = []
			for d in js.get("detections", []):
				cls_name = (d.get("cls_name") or "").lower()
				if cls_name not in ("coral", "algae"):
					continue
				dets.append({
					"cls_name": cls_name,
					"xyxy": list(d.get("xyxy") or [0, 0, 0, 0]),
					"conf": float(d.get("conf") or 0.0),
				})
			if dets:
				by_frame[frame] = dets
	return by_frame


def event_short_label(event: str, detail: str) -> str:
	if event.startswith("SCORE_reef_L1"):
		return "L1"
	if event.startswith("SCORE_reef_L2"):
		return "L2"
	if event.startswith("SCORE_reef_L3"):
		return "L3"
	if event.startswith("SCORE_reef_L4"):
		return "L4"
	if event == "SCORE_processor":
		return "PROC"
	if event == "SCORE_net":
		return "NET"
	return event.replace("SCORE_", "")[:8]


def update_team_counters(counters: Dict[str, Dict[str, int]], team: str, event: str) -> None:
	ts = counters.setdefault(team, {
		"coral_L1": 0, "coral_L2": 0, "coral_L3": 0, "coral_L4": 0,
		"algae_processor": 0, "algae_net": 0,
	})
	if event.startswith("SCORE_reef_L1"):
		ts["coral_L1"] += 1
	elif event.startswith("SCORE_reef_L2"):
		ts["coral_L2"] += 1
	elif event.startswith("SCORE_reef_L3"):
		ts["coral_L3"] += 1
	elif event.startswith("SCORE_reef_L4"):
		ts["coral_L4"] += 1
	elif event == "SCORE_processor":
		ts["algae_processor"] += 1
	elif event == "SCORE_net":
		ts["algae_net"] += 1


def draw_text_with_bg(img, text: str, org: Tuple[int, int], fg=(255, 255, 255), bg=(0, 0, 0), scale=0.6, thick=2):
	(x, y) = org
	font = cv2.FONT_HERSHEY_SIMPLEX
	(tw, th), bl = cv2.getTextSize(text, font, scale, thick)
	cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + bl + 2), bg, -1, cv2.LINE_AA)
	cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
	cv2.putText(img, text, (x, y), font, scale, fg, thick, cv2.LINE_AA)


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Render overlay video with track boxes, team labels, and live scoring counters.")
	ap.add_argument("--video", required=True, help="Source video used for detections")
	ap.add_argument("--tracks_jsonl", required=True, help="Tracks JSONL from track_jsonl.py")
	ap.add_argument("--events_csv", required=True, help="Events CSV from events_from_jsonl.py")
	default_out = PROJECT_ROOT / "outputs" / "vis" / "overlay.mp4"
	ap.add_argument("--out_video", default=str(default_out))
	ap.add_argument("--start_s", type=float, default=0.0, help="Optional start time in seconds")
	ap.add_argument("--end_margin_s", type=float, default=0.0, help="Stop end_margin seconds before end")
	ap.add_argument("--flash_frames", type=int, default=24, help="How long to flash event label near robot")
	ap.add_argument("--font_scale", type=float, default=0.6)
	ap.add_argument("--thickness", type=int, default=2)
	ap.add_argument("--detections_jsonl", default="", help="Optional detections JSONL to draw coral/algae boxes")
	ap.add_argument("--show_hud", action="store_true", help="Show global HUD on the left (off by default)")
	ap.add_argument("--show_per_robot_counters", action="store_true", help="Show counters near each robot (off by default)")
	ap.add_argument("--team_binding", default=str(PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"), help="Optional team binding JSON to backfill team labels by track ID")
	args = ap.parse_args()

	tracks_by_frame = read_tracks_jsonl(Path(args.tracks_jsonl))
	events_by_frame = read_events_csv(Path(args.events_csv))
	dets_by_frame: Dict[int, List[Dict]] = {}
	id_to_team: Dict[int, Tuple[str, str]] = {}
	if args.detections_jsonl:
		try:
			dets_by_frame = read_detections_jsonl(Path(args.detections_jsonl))
		except Exception:
			dets_by_frame = {}
	# Load team binding to backfill team/alliance by track id
	try:
		tb_path = Path(args.team_binding)
		if tb_path.exists():
			tb = json.loads(tb_path.read_text(encoding="utf-8"))
			for ally in ("blue", "red"):
				for k, v in (tb.get(ally) or {}).items():
					try:
						id_to_team[int(k)] = (str(v), ally)
					except Exception:
						pass
	except Exception:
		id_to_team = {}

	with VideoReader(args.video) as vr:
		assert vr.info is not None
		fps = vr.info.fps
		w, h = vr.info.size
		start_frame = max(0, int(args.start_s * fps))
		end_excl = vr.info.frame_count - int(args.end_margin_s * fps) if vr.info.frame_count > 0 and args.end_margin_s > 0 else None

		# Try MP4 (avc1 or mp4v), fallback to MJPG AVI automatically
		with VideoWriter(args.out_video, fps, (w, h), prefer_mp4=True) as vw:
			team_counters: Dict[str, Dict[str, int]] = {}
			# team -> (label, until_frame)
			flash_until: Dict[str, Tuple[str, int]] = {}
			dirty_counters = False

			for fi, frame in vr.frames():
				if fi < start_frame:
					continue
				if end_excl is not None and fi >= end_excl:
					break

				# Apply events at this frame: update counters and set flash labels
				for ev in events_by_frame.get(fi, []):
					team = ev.get("team") or ""
					if not team:
						continue
					update_team_counters(team_counters, team, ev.get("event") or "")
					lbl = event_short_label(ev.get("event") or "", ev.get("detail") or "")
					flash_until[team] = (lbl, fi + args.flash_frames)
					dirty_counters = True

				# Defer printing; we'll emit a compact summary at the end to avoid clutter during playback
				if dirty_counters:
					dirty_counters = False

				# Draw coral/algae detections if provided
				for d in dets_by_frame.get(fi, []):
					x1, y1, x2, y2 = [int(v) for v in (d.get("xyxy") or [0, 0, 0, 0])]
					cls = (d.get("cls_name") or "").lower()
					color = (255, 0, 255) if cls == "coral" else (0, 255, 255)  # magenta coral, yellow-cyan algae
					cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
					draw_text_with_bg(frame, cls, (x1, max(14, y1 - 6)), fg=(0, 0, 0), bg=color, scale=max(0.5, args.font_scale * 0.8), thick=max(1, args.thickness - 1))

				# Draw tracks
				for tr in tracks_by_frame.get(fi, []):
					x1, y1, x2, y2 = tr.get("xyxy") or [0, 0, 0, 0]
					x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
					team = (tr.get("team") or "")
					if (not team) and int(tr.get("id") or 0) in id_to_team:
						team, _ally = id_to_team[int(tr.get("id") or 0)]
					tid = int(tr.get("id") or 0)
					label = f"ID {tid}"
					if team:
						label = f"{team} (ID {tid})"
					color = (0, 200, 0) if team else (200, 200, 0)
					cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
					draw_text_with_bg(frame, label, (x1, max(14, y1 - 6)), fg=(255, 255, 255), bg=(0, 0, 0), scale=args.font_scale, thick=args.thickness)

					# Optional per-robot small counter near bottom of box
					if args.show_per_robot_counters and team and team in team_counters:
						ts = team_counters[team]
						ctext = f"L1:{ts['coral_L1']} L2:{ts['coral_L2']} L3:{ts['coral_L3']} L4:{ts['coral_L4']} P:{ts['algae_processor']} N:{ts['algae_net']}"
						draw_text_with_bg(frame, ctext, (x1, min(h - 6, y2 + 18)), fg=(255, 255, 255), bg=(0, 0, 0), scale=max(0.5, args.font_scale * 0.85), thick=max(1, args.thickness - 1))

					# Flash label if recently scored
					if team and team in flash_until:
						lbl, until = flash_until[team]
						if fi <= until:
							draw_text_with_bg(frame, f"{label}: {lbl}", (x1, max(32, y1 - 28)), fg=(0, 255, 255), bg=(0, 0, 0), scale=args.font_scale, thick=args.thickness)

				# Global HUD (optional): show per-team counters stacked on left
				if args.show_hud:
					y = 28
					for team, ts in sorted(team_counters.items(), key=lambda kv: kv[0]):
						draw_text_with_bg(frame, f"{team}  L1:{ts['coral_L1']} L2:{ts['coral_L2']} L3:{ts['coral_L3']} L4:{ts['coral_L4']}  P:{ts['algae_processor']} N:{ts['algae_net']}", (10, y), fg=(255,255,255), bg=(0,0,0), scale=args.font_scale, thick=args.thickness)
						y += 24

				vw.write(frame)

	print(f"[OK] wrote {args.out_video}")
	# Print final summary to terminal after render completes
	try:
		# Reconstruct totals from events for a final print
		ev = read_events_csv(Path(args.events_csv))
		totals: Dict[str, Dict[str, int]] = {}
		for _, rows in ev.items():
			for r in rows:
				team = r.get("team") or ""
				if not team:
					continue
				update_team_counters(totals, team, r.get("event") or "")
		if totals:
			print("\nFinal per-team totals:")
			for team in sorted(totals.keys()):
				ts = totals[team]
				print(f"{team}: L1={ts['coral_L1']} L2={ts['coral_L2']} L3={ts['coral_L3']} L4={ts['coral_L4']} P={ts['algae_processor']} N={ts['algae_net']}")
	except Exception:
		pass


if __name__ == "__main__":
	main()


