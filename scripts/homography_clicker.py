import json
from pathlib import Path
from typing import List, Tuple, Optional

import sys
import cv2
import numpy as np

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.config import load_field_rois  # type: ignore  # noqa: E402
from utils.video import VideoReader  # type: ignore  # noqa: E402


def solve_homography(img_pts: List[Tuple[float, float]], fld_pts: List[Tuple[float, float]]) -> Optional[np.ndarray]:
	if len(img_pts) < 4 or len(fld_pts) < 4 or len(img_pts) != len(fld_pts):
		return None
	ip = np.array(img_pts, dtype=np.float32)
	fp = np.array(fld_pts, dtype=np.float32)
	H, _ = cv2.findHomography(ip, fp, 0)
	return H


def draw_grid_overlay(img: np.ndarray, H: np.ndarray, video_rect: Tuple[int, int, int, int], field_size: Tuple[float, float]) -> np.ndarray:
	# H maps pixel->field (after subtracting video_rect offset). To draw field->image, use inverse.
	Hi = np.linalg.inv(H)
	vx, vy, _, _ = video_rect
	w, h = img.shape[1], img.shape[0]
	out = img.copy()

	def fld_to_px(x: float, y: float) -> Tuple[int, int]:
		p = np.array([x, y, 1.0], dtype=np.float32)
		q = Hi @ p
		den = float(q[2]) if np.isfinite(q[2]) else 1e-6
		if abs(den) < 1e-6:
			den = 1e-6
		qx = float(q[0]) / den + float(vx)
		qy = float(q[1]) / den + float(vy)
		if not np.isfinite(qx) or not np.isfinite(qy):
			return 0, 0
		return int(round(qx)), int(round(qy))

	# 1m grid
	fx, fy = float(field_size[0]), float(field_size[1])
	color = (0, 255, 0)
	for gx in range(0, int(np.ceil(fx)) + 1):
		p1 = fld_to_px(float(gx), 0.0)
		p2 = fld_to_px(float(gx), fy)
		try:
			cv2.line(out, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 1, cv2.LINE_AA)
		except Exception:
			pass
	for gy in range(0, int(np.ceil(fy)) + 1):
		p1 = fld_to_px(0.0, float(gy))
		p2 = fld_to_px(fx, float(gy))
		try:
			cv2.line(out, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 1, cv2.LINE_AA)
		except Exception:
			pass
	# Axes
	cv2.putText(out, "Field grid (1m)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
	cv2.putText(out, "Field grid (1m)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
	return out


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Click correspondences to compute pixel->field homography and save to cameras.json. Left-click image point, then type field 'x y' in console. Keys: u=undo, s=save & verify, q=quit.")
	ap.add_argument("--image", default="", help="Path to image to calibrate on (PNG/JPG)")
	ap.add_argument("--video", default="", help="Optional video to extract a frame from")
	ap.add_argument("--time_s", type=float, default=10.0, help="Timestamp to grab frame from video")
	ap.add_argument("--field_rois", default=str(PROJECT_ROOT / "configs" / "2025_field_rois.yaml"))
	ap.add_argument("--layout", required=True, help="Camera layout key (e.g., einstein_reefscapes)")
	ap.add_argument("--view", required=True, help="Camera view key (e.g., main)")
	ap.add_argument("--out_json", default=str(PROJECT_ROOT / "configs" / "cameras.json"))
	ap.add_argument("--auto_sequence", default="", help="Optional comma-separated anchor sequence to avoid typing. Anchors: TL,TR,BL,BR,LM,RM,TC,BC,C (top-left/right, bottom-left/right, left/right mid, top/bottom center, center). Click in this order; field coords are auto-assigned.")
	args = ap.parse_args()

	# Load image
	if args.image:
		img = cv2.imread(args.image, cv2.IMREAD_COLOR)
		if img is None:
			raise SystemExit(f"Failed to read image: {args.image}")
	elif args.video:
		with VideoReader(args.video) as vr:
			assert vr.info is not None
			target = max(0, int(args.time_s * vr.info.fps))
			img = None
			for i, fr in vr.frames():
				if i >= target:
					img = fr
					break
		if img is None:
			raise SystemExit("Failed to extract frame from video")
	else:
		raise SystemExit("Provide --image or --video")

	h, w = img.shape[:2]
	print(f"[info] image size: {w}x{h}")

	# Clicker state
	img_pts: List[Tuple[float, float]] = []
	fld_pts: List[Tuple[float, float]] = []
	display = img.copy()

	# Load field config now to know field size and video_rect
	field_cfg = load_field_rois(Path(args.field_rois))
	fx = float(field_cfg.field_size_m[0])
	fy = float(field_cfg.field_size_m[1])

	# Prepare auto-sequence mapping if provided
	anchor_map = {
		"TL": (0.0, fy),
		"TR": (fx, fy),
		"BL": (0.0, 0.0),
		"BR": (fx, 0.0),
		"LM": (0.0, fy / 2.0),
		"RM": (fx, fy / 2.0),
		"TC": (fx / 2.0, fy),
		"BC": (fx / 2.0, 0.0),
		"C": (fx / 2.0, fy / 2.0),
	}
	auto_seq: List[str] = [s.strip().upper() for s in args.auto_sequence.split(",") if s.strip()] if args.auto_sequence else []
	auto_idx = 0

	def redraw_status():
		nonlocal display, auto_idx
		display = img.copy()
		for (ix, iy), (fx2, fy2) in zip(img_pts, fld_pts):
			cv2.circle(display, (int(ix), int(iy)), 5, (0, 0, 255), -1, cv2.LINE_AA)
			cv2.putText(display, f"{fx2:.2f},{fy2:.2f}", (int(ix) + 6, int(iy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
			cv2.putText(display, f"{fx2:.2f},{fy2:.2f}", (int(ix) + 6, int(iy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA)
		if auto_idx < len(auto_seq):
			next_anchor = auto_seq[auto_idx]
			cv2.putText(display, f"Next anchor: {next_anchor}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
			cv2.putText(display, f"Next anchor: {next_anchor}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
		else:
			cv2.putText(display, "Press s to solve+save, or click more points", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
			cv2.putText(display, "Press s to solve+save, or click more points", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

	def on_mouse(event, x, y, flags, userdata):
		nonlocal img_pts, fld_pts, display, auto_idx
		if event == cv2.EVENT_LBUTTONDOWN:
			if auto_idx < len(auto_seq):
				anchor = auto_seq[auto_idx]
				if anchor not in anchor_map:
					print(f"Unknown anchor in sequence: {anchor}. Supported: {','.join(anchor_map.keys())}")
				else:
					fx_m, fy_m = anchor_map[anchor]
					img_pts.append((float(x), float(y)))
					fld_pts.append((fx_m, fy_m))
					auto_idx += 1
				redraw_status()
			else:
				print(f"Clicked image: ({x}, {y}). Enter field meters as 'x y': ", end="", flush=True)
				try:
					s = input().strip()
					fxm, fym = map(float, s.split())
					img_pts.append((float(x), float(y)))
					fld_pts.append((fxm, fym))
					redraw_status()
				except Exception:
					print("Invalid input. Expect two numbers like: 5.0 2.3")

	cv2.namedWindow("homography_clicker", cv2.WINDOW_NORMAL)
	cv2.setMouseCallback("homography_clicker", on_mouse)

	print("Controls: u=undo last point, s=solve+save, q=quit")
	if auto_seq:
		print(f"[auto] Click anchors in order: {auto_seq}. No typing required.")
	redraw_status()
	while True:
		cv2.imshow("homography_clicker", display)
		key = cv2.waitKey(30) & 0xFF
		if key == ord('u'):
			if img_pts:
				img_pts.pop()
				fld_pts.pop()
				if auto_idx > 0:
					auto_idx -= 1
				redraw_status()
		elif key == ord('s'):
			H = solve_homography(img_pts, fld_pts)
			if H is None:
				print("Need at least 4 valid pairs. Keep clicking.")
				continue
			print("[ok] homography computed.")
			# Load field config to get video_rect and field_size
			field = field_cfg
			vr = field.camera.video_rect or [0, 0, w, h]
			field_size = (float(field.field_size_m[0]), float(field.field_size_m[1]))
			# Save to cameras.json at layout/view
			cam_path = Path(args.out_json)
			if cam_path.exists():
				cams = json.loads(cam_path.read_text(encoding="utf-8"))
			else:
				cams = {}
			layout = args.layout
			view = args.view
			cams.setdefault(layout, {})
			cams[layout].setdefault(view, {})
			cams[layout][view]["frame_size"] = [w, h]
			cams[layout][view]["video_rect"] = [int(v) for v in vr]
			cams[layout][view]["homography"] = [[float(H[0,0]), float(H[0,1]), float(H[0,2])],
				[float(H[1,0]), float(H[1,1]), float(H[1,2])],
				[float(H[2,0]), float(H[2,1]), float(H[2,2])]]
			cam_path.write_text(json.dumps(cams, indent=2), encoding="utf-8")
			print(f"[ok] saved homography to {cam_path} under {layout}/{view}")
			# Verification overlay
			overlay = draw_grid_overlay(img, H, (vr[0], vr[1], vr[2], vr[3]), field_size)
			out_path = PROJECT_ROOT / "outputs" / "frames" / "homography_verify.png"
			out_path.parent.mkdir(parents=True, exist_ok=True)
			cv2.imwrite(str(out_path), overlay)
			print(f"[ok] wrote verification overlay to {out_path}")
		elif key == ord('q'):
			break

	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()


