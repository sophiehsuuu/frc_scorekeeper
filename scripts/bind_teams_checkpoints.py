import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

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


def parse_map_str(s: str) -> Dict[int, str]:
	out: Dict[int, str] = {}
	for token in s.split(","):
		token = token.strip()
		if not token:
			continue
		lhs, rhs = token.split("=")
		out[int(lhs.strip())] = rhs.strip()
	return out


def draw_tracks(img, tracks: List[Dict]) -> None:
	for tr in tracks:
		x1, y1, x2, y2 = tr["xyxy"]
		cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
		label = f"ID {tr['id']}"
		cv2.putText(img, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
		cv2.putText(img, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def load_tracks_by_frame(tracks_jsonl: Path) -> Dict[int, List[Dict]]:
	by_frame: Dict[int, List[Dict]] = {}
	with open(tracks_jsonl, "r", encoding="utf-8") as f:
		for line in f:
			js = json.loads(line)
			frame = int(js["frame"])
			by_frame[frame] = js.get("tracks", []) or []
	return by_frame


def compute_checkpoints(duration_s: float, num: int = 5) -> List[float]:
	"""
	Build a set of checkpoints:
	- Always include 7s
	- Add evenly spaced fractions (20%, 40%, 60%, 80%) when num>=5
	- For other counts, spread between 15%..85%
	"""
	out = {round(7.0, 2)}
	if duration_s > 0:
		if num >= 5:
			fracs = [0.20, 0.40, 0.60, 0.80]
		else:
			# spread num-1 points between 0.15..0.85
			k = max(0, num - 1)
			if k > 0:
				step = (0.85 - 0.15) / max(1, k - 1) if k > 1 else 0.0
				fracs = [0.15 + i * step for i in range(k)]
			else:
				fracs = []
		for f in fracs:
			out.add(round(max(0.0, f * duration_s), 2))
	return sorted(out)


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


def main() -> None:
	ap = argparse.ArgumentParser(description="Bind team numbers to track IDs at 3 checkpoints (incl. 7s).")
	ap.add_argument("--tracks_jsonl", required=True, help="Input tracks JSONL (from scripts/track_jsonl.py)")
	ap.add_argument("--video", required=True, help="Broadcast video path for preview frames")
	ap.add_argument("--match_id", required=True, help="Match identifier to tag outputs")
	ap.add_argument("--timestamps", default="", help="Comma-separated timestamps (seconds). If omitted, uses [7s, ~35%, ~75%].")
	ap.add_argument("--out_json", default=str(PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"))
	ap.add_argument("--out_frames", default=str(PROJECT_ROOT / "outputs" / "frames"))
	# Panel-aware helpers (optional)
	ap.add_argument("--panel", default="", help="Optional panel label to display in prompts (e.g., 'top', 'bottom-left')")
	ap.add_argument("--rect", default="", help="Optional XYXY rect gate 'x1,y1,x2,y2' to filter IDs by region")
	ap.add_argument("--cameras", default="", help="Optional cameras.json path to auto-load a view rect")
	ap.add_argument("--layout", default="", help="Layout key in cameras.json (e.g., einstein_reefscapes)")
	ap.add_argument("--view", default="", help="View key under layout (e.g., top_fullfield, bottom_left, bottom_right)")
	ap.add_argument("--min_conf", type=float, default=0.0, help="Minimum track confidence to display (0.0-1.0)")
	ap.add_argument("--num_checkpoints", type=int, default=5, help="When --timestamps omitted, pick this many checkpoints (default 5)")
	ap.add_argument("--exclude_seconds", default="", help="Comma-separated seconds to skip prompting at (e.g., '7,120')")
	ap.add_argument("--min_ids", type=int, default=0, help="Skip a checkpoint if fewer than this many IDs are visible after filters")
	args = ap.parse_args()

	tracks_path = Path(args.tracks_jsonl)
	frames_dir = Path(args.out_frames)
	frames_dir.mkdir(parents=True, exist_ok=True)
	out_path = Path(args.out_json)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	# Determine rect gate (priority: --rect > cameras.json view)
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

	# Gather fps and duration
	with VideoReader(args.video) as vr:
		assert vr.info is not None
		fps = vr.info.fps
		nf = vr.info.frame_count
		duration_s = (nf / fps) if nf > 0 else 0.0

	# Determine checkpoints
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

	# Parse excludes
	excludes: List[float] = []
	if args.exclude_seconds.strip():
		for part in args.exclude_seconds.split(","):
			try:
				excludes.append(float(part.strip()))
			except Exception:
				pass

	# Load tracks by frame once
	tr_by_frame = load_tracks_by_frame(tracks_path)

	# Load existing binding (merge)
	binding = {"blue": {}, "red": {}}
	if out_path.exists():
		try:
			binding = json.loads(out_path.read_text(encoding="utf-8")) or binding
		except Exception:
			binding = {"blue": {}, "red": {}}

	for t in checkpoints:
		# Skip if excluded by user
		if any(abs(t - ex) <= 1.0 for ex in excludes):
			print(f"[INFO] Skipping checkpoint {t:.2f}s (excluded)")
			continue
		# Friendly auto-skip near 7s if binding already exists (user likely bound during tracking step)
		if (abs(t - 7.0) <= 1.0) and any(binding.get(ally) for ally in ("blue", "red")):
			print("[INFO] Existing binding detected; skipping ~7s checkpoint.")
			continue

		target_frame = max(0, int(round(t * fps)))
		# Use nearest available frame present in tracks
		frame = target_frame
		if frame not in tr_by_frame:
			# Find nearest frame key
			if tr_by_frame:
				keys = sorted(tr_by_frame.keys())
				# binary search for closest
				import bisect
				pos = bisect.bisect_left(keys, frame)
				candidates: List[int] = []
				if pos < len(keys):
					candidates.append(keys[pos])
				if pos > 0:
					candidates.append(keys[pos - 1])
				if candidates:
					frame = min(candidates, key=lambda k: abs(k - frame))
				else:
					continue  # nothing to bind
			else:
				continue

		# Read video frame (naive iterate until frame index)
		img = None
		for i, fr in vr.frames():
			if i == frame:
				img = fr.copy()
				break
		if img is None:
			print(f"[WARN] Could not read preview for frame {frame}")
			continue

		tracks = tr_by_frame.get(frame, [])
		# Optionally filter tracks to rect
		if rect_gate is not None:
			rx1, ry1, rx2, ry2 = rect_gate
			filt = []
			for tdict in tracks:
				x1, y1, x2, y2 = tdict["xyxy"]
				cx = 0.5 * (x1 + x2)
				cy = 0.5 * (y1 + y2)
				if (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2):
					filt.append(tdict)
			tracks = filt
		# Confidence filter (post-rect)
		if args.min_conf > 0.0:
			tracks = [t for t in tracks if float(t.get("conf", 0.0)) >= float(args.min_conf)]
		# Draw boxes and IDs on preview
		draw_tracks(img, tracks)
		sec_int = int(round(frame / fps))
		img_path = frames_dir / f"{args.match_id}_{sec_int}.png"
		cv2.imwrite(str(img_path), img)

		# List active IDs for convenience
		active_ids = [int(t["id"]) for t in tracks]
		# Skip if not enough IDs
		if args.min_ids and len(active_ids) < int(args.min_ids):
			print(f"[INFO] Skipping {t:.2f}s (only {len(active_ids)} IDs; need >= {args.min_ids}).")
			continue
		print(f"\n== Binding at ~{t:.2f}s (frame {frame}) ==")
		print(f"Active IDs: {sorted(active_ids)}")
		print(f"Preview saved: {img_path}")
		print("Enter mappings as 'id=team,id=team'. Leave blank to skip this checkpoint.")

		try:
			blue_s = input("Blue: ").strip()
			red_s = input("Red : ").strip()
		except KeyboardInterrupt:
			print("\n[ABORT] Interrupted.")
			return

		blue_map = parse_map_str(blue_s) if blue_s else {}
		red_map = parse_map_str(red_s) if red_s else {}

		# Merge (keys must be strings)
		for k, v in blue_map.items():
			binding.setdefault("blue", {})
			binding["blue"][str(k)] = str(v)
		for k, v in red_map.items():
			binding.setdefault("red", {})
			binding["red"][str(k)] = str(v)

	# Save binding
	with open(out_path, "w", encoding="utf-8") as f:
		json.dump(binding, f, indent=2)
	print(f"[OK] wrote team binding → {out_path}")


if __name__ == "__main__":
	main()


