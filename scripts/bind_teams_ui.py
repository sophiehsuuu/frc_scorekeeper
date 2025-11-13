import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.video import VideoReader  # type: ignore  # noqa: E402
from utils.config import load_cameras_json  # type: ignore  # noqa: E402


def parse_map_list(s: str) -> List[str]:
	out: List[str] = []
	for token in s.split(","):
		token = token.strip()
		if not token:
			continue
		out.append(token)
	return out


def parse_rect_xyxy(s: str) -> Optional[Tuple[int, int, int, int]]:
	try:
		parts = [int(v.strip()) for v in s.split(",")]
		if len(parts) != 4:
			return None
		x1, y1, x2, y2 = parts
		if x2 <= x1 or y2 <= y1:
			return None
		return x1, y1, x2, y2
	except Exception:
		return None


def load_tracks_by_frame(tracks_jsonl: Path) -> Dict[int, List[Dict]]:
	by_frame: Dict[int, List[Dict]] = {}
	with open(tracks_jsonl, "r", encoding="utf-8") as f:
		for line in f:
			js = json.loads(line)
			frame = int(js["frame"])
			by_frame[frame] = js.get("tracks", []) or []
	return by_frame


def compute_checkpoints(duration_s: float, num: int = 5) -> List[float]:
	out = {round(7.0, 2)}
	if duration_s > 0:
		if num >= 5:
			fracs = [0.20, 0.40, 0.60, 0.80]
		else:
			k = max(0, num - 1)
			if k > 0:
				step = (0.85 - 0.15) / max(1, k - 1) if k > 1 else 0.0
				fracs = [0.15 + i * step for i in range(k)]
			else:
				fracs = []
		for f in fracs:
			out.add(round(max(0.0, f * duration_s), 2))
	return sorted(out)


def draw_tracks(img, tracks, id_to_team: Dict[int, str], blue_teams: List[str], red_teams: List[str]) -> None:
	for tr in tracks:
		x1, y1, x2, y2 = tr["xyxy"]
		tid = int(tr["id"])
		label = f"ID {tid}"
		color = (0, 255, 0)
		team = id_to_team.get(tid, "")
		if team:
			if team in blue_teams:
				color = (255, 140, 0)  # Blue (BGR) but bright
			elif team in red_teams:
				color = (0, 0, 255)
			label = f"{label} → {team}"
		cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
		cv2.putText(img, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
		cv2.putText(img, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
	ap = argparse.ArgumentParser(description="Clickable team binder for checkpoint-by-checkpoint labeling (single frame at a time).")
	ap.add_argument("--tracks_jsonl", required=True, help="Track JSONL (from track_jsonl.py)")
	ap.add_argument("--video", required=True, help="Broadcast video path (for frames)")
	ap.add_argument("--match_id", required=True)
	ap.add_argument("--timestamps", default="", help="Comma-separated seconds. If omitted, choose 5 automatically (incl. 7s).")
	ap.add_argument("--num_checkpoints", type=int, default=5)
	ap.add_argument("--min_conf", type=float, default=0.0)
	ap.add_argument("--min_ids", type=int, default=0)
	ap.add_argument("--teams_blue", default="", help='e.g., "4272,2910,1323"')
	ap.add_argument("--teams_red", default="", help='e.g., "2481,8044,3940"')
	ap.add_argument("--panel", default="", help="Optional panel label to display")
	ap.add_argument("--rect", default="", help="Optional XYXY rect gate 'x1,y1,x2,y2'")
	ap.add_argument("--cameras", default="")
	ap.add_argument("--layout", default="")
	ap.add_argument("--view", default="")
	ap.add_argument("--out_json", default=str(PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"))
	ap.add_argument("--out_frames", default=str(PROJECT_ROOT / "outputs" / "frames"))
	args = ap.parse_args()

	blue = parse_map_list(args.teams_blue)
	red = parse_map_list(args.teams_red)
	if blue and len(set(blue)) != 3:
		print("[WARN] Expected 3 unique Blue teams; proceed with caution.")
	if red and len(set(red)) != 3:
		print("[WARN] Expected 3 unique Red teams; proceed with caution.")

	rect_gate: Optional[Tuple[int, int, int, int]] = None
	if args.rect.strip():
		rect_gate = parse_rect_xyxy(args.rect.strip())
	elif args.cameras and args.layout and args.view:
		try:
			cam = load_cameras_json(Path(args.cameras), args.layout, args.view)
			if cam.video_rect is not None:
				x, y, w, h = cam.video_rect
				rect_gate = (int(x), int(y), int(x + w), int(y + h))
		except Exception:
			rect_gate = None

	tracks_by_frame = load_tracks_by_frame(Path(args.tracks_jsonl))

	with VideoReader(args.video) as vr:
		assert vr.info is not None
		fps = vr.info.fps
		nf = vr.info.frame_count
		duration_s = (nf / fps) if nf > 0 else 0.0

		if args.timestamps.strip():
			checkpoints: List[float] = []
			for part in args.timestamps.split(","):
				try:
					checkpoints.append(float(part.strip()))
				except Exception:
					pass
			if not checkpoints:
				checkpoints = compute_checkpoints(duration_s, num=max(1, int(args.num_checkpoints)))
		else:
			checkpoints = compute_checkpoints(duration_s, num=max(1, int(args.num_checkpoints)))

		# Working mappings
		id_to_team: Dict[int, str] = {}
		# Load existing binding to show assigned teams
		tb_path = Path(args.out_json)
		if tb_path.exists():
			try:
				tb = json.loads(tb_path.read_text(encoding="utf-8"))
				for ally in ("blue", "red"):
					for k, v in (tb.get(ally) or {}).items():
						try:
							id_to_team[int(k)] = str(v)
						except Exception:
							pass
			except Exception:
				pass

		# Map checkpoints → nearest frames present in tracks
		frame_list: List[int] = []
		for t in checkpoints[:max(1, int(args.num_checkpoints))]:
			target = max(0, int(round(t * fps)))
			if target in tracks_by_frame:
				frame_list.append(target)
				continue
			# nearest key
			if tracks_by_frame:
				keys = sorted(tracks_by_frame.keys())
				import bisect
				pos = bisect.bisect_left(keys, target)
				cands: List[int] = []
				if pos < len(keys):
					cands.append(keys[pos])
				if pos > 0:
					cands.append(keys[pos - 1])
				if cands:
					frame_list.append(min(cands, key=lambda k: abs(k - target)))

		if not frame_list:
			print("[ERROR] No frames available for labeling.")
			return

		def log_legend(frame_idx: int) -> None:
			sec_int = int(round(frame_idx / fps))
			blue_keys = f"1={blue[0] if len(blue)>0 else '—'}  2={blue[1] if len(blue)>1 else '—'}  3={blue[2] if len(blue)>2 else '—'}"
			red_keys  = f"4={red[0] if len(red)>0 else '—'}  5={red[1] if len(red)>1 else '—'}  6={red[2] if len(red)>2 else '—'}"
			print(f"[t={sec_int}s] Keys: {blue_keys}  {red_keys}  | Controls: click→select, 1–6 assign, U unassign, A/Left prev, D/Right/Enter next, S save, Q quit")

		def render(frame_idx: int) -> "cv2.Mat":
			# fetch exact frame by seeking (do not advance)
			assert vr.cap is not None
			vr.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
			ok, img = vr.cap.read()
			if not ok or img is None:
				# Retry once
				vr.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
				ok2, img2 = vr.cap.read()
				if not ok2 or img2 is None:
					raise SystemExit(f"Failed to read frame {frame_idx}")
				img = img2
			else:
				img = img.copy()
			# filter tracks
			tracks = tracks_by_frame.get(frame_idx, [])[:]
			if rect_gate is not None:
				rx1, ry1, rx2, ry2 = rect_gate
				flt = []
				for tdict in tracks:
					x1, y1, x2, y2 = tdict["xyxy"]
					cx = 0.5 * (x1 + x2)
					cy = 0.5 * (y1 + y2)
					if (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2):
						flt.append(tdict)
				tracks = flt
			if args.min_conf > 0.0:
				tracks = [t for t in tracks if float(t.get("conf", 0.0)) >= float(args.min_conf)]
			# draw
			draw_tracks(img, tracks, id_to_team, blue, red)
			# heading
			sec_int = int(round(frame_idx / fps))
			cv2.putText(img, f"t={sec_int}s", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
			return img

		win = "Bind Teams (click a box, press 1–6 to assign; U unassign; A/D prev/next; Enter next; S save)"
		cv2.namedWindow(win, cv2.WINDOW_NORMAL)

		cur_i = 0

		# selection per-frame
		selected_tid: Optional[int] = None

		def show_current() -> None:
			log_legend(frame_list[cur_i])
			img = render(frame_list[cur_i])
			cv2.imshow(win, img)

		def nearest_tid(x: int, y: int) -> Optional[int]:
			frame_idx = frame_list[cur_i]
			tracks = tracks_by_frame.get(frame_idx, [])[:]
			if rect_gate is not None:
				rx1, ry1, rx2, ry2 = rect_gate
				flt = []
				for tdict in tracks:
					x1, y1, x2, y2 = tdict["xyxy"]
					cx = 0.5 * (x1 + x2)
					cy = 0.5 * (y1 + y2)
					if (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2):
						flt.append(tdict)
				tracks = flt
			if args.min_conf > 0.0:
				tracks = [t for t in tracks if float(t.get("conf", 0.0)) >= float(args.min_conf)]
			best = None
			best_d2 = 1e18
			for tdict in tracks:
				x1, y1, x2, y2 = tdict["xyxy"]
				cx = 0.5 * (x1 + x2)
				cy = 0.5 * (y1 + y2)
				d2 = (x - cx) ** 2 + (y - cy) ** 2
				if d2 < best_d2:
					best_d2 = d2
					best = int(tdict["id"])
			return best

		def on_mouse(event, x, y, flags, userdata):
			nonlocal selected_tid
			if event != cv2.EVENT_LBUTTONDOWN:
				return
			selected_tid = nearest_tid(x, y)
			# Refresh highlight
			img = render(frame_list[cur_i])
			if selected_tid is not None:
				# draw thicker box
				tracks = tracks_by_frame.get(frame_list[cur_i], [])[:]
				for tdict in tracks:
					if int(tdict["id"]) == selected_tid:
						x1, y1, x2, y2 = tdict["xyxy"]
						cv2.rectangle(img, (x1, y1), (x2, y2), (0, 215, 255), 3)
						break
			cv2.imshow(win, img)

		cv2.setMouseCallback(win, on_mouse, None)

		def save_binding() -> None:
			binding = {"blue": {}, "red": {}}
			if tb_path.exists():
				try:
					binding = json.loads(tb_path.read_text(encoding="utf-8")) or binding
				except Exception:
					binding = {"blue": {}, "red": {}}
			for tid, team in id_to_team.items():
				if team in blue:
					binding.setdefault("blue", {})[str(tid)] = team
				elif team in red:
					binding.setdefault("red", {})[str(tid)] = team
				else:
					binding.setdefault("blue", {})[str(tid)] = team
			tb_path.parent.mkdir(parents=True, exist_ok=True)
			tb_path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
			print(f"[OK] wrote {tb_path}")

		show_current()
		while True:
			k = cv2.waitKey(0) & 0xFF
			if k in (ord('q'), 27):  # q or ESC
				save_binding()
				break
			if k in (ord('s'), ord('S')):
				save_binding()
				continue
			if k in (13, 10, ord('d'), ord('D'), 2555904):  # Enter/Return or D or Right arrow
				# next frame
				cur_i = min(len(frame_list) - 1, cur_i + 1)
				selected_tid = None
				show_current()
				continue
			if k in (ord('a'), ord('A'), 2424832):  # A or Left arrow
				cur_i = max(0, cur_i - 1)
				selected_tid = None
				show_current()
				continue
			if selected_tid is not None and (ord('1') <= k <= ord('6')):
				idx = k - ord('1')
				team = ""
				if idx < len(blue):
					team = blue[idx]
				elif idx - len(blue) < len(red):
					team = red[idx - len(blue)]
				if team:
					id_to_team[selected_tid] = team
					show_current()
				continue
			if selected_tid is not None and k in (ord('u'), ord('U')):
				if selected_tid in id_to_team:
					del id_to_team[selected_tid]
					show_current()
				continue

		cv2.destroyAllWindows()

		# Merge into team_binding.json
		# (already saved on exit)


if __name__ == "__main__":
	main()


