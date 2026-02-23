from pathlib import Path
from typing import Tuple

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


def fld_to_px_many(pts_fld: np.ndarray, Hi: np.ndarray, vx: int, vy: int) -> np.ndarray:
	# pts_fld: Nx2
	N = pts_fld.shape[0]
	ones = np.ones((N, 1), dtype=np.float32)
	P = np.concatenate([pts_fld.astype(np.float32), ones], axis=1).T  # 3xN
	Q = Hi @ P
	Q = Q / np.maximum(1e-6, Q[2:3, :])
	x = Q[0, :] + float(vx)
	y = Q[1, :] + float(vy)
	return np.stack([x, y], axis=1)


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Overlay field grid and ROIs on an image or a video frame using the stored homography.")
	ap.add_argument("--image", default="", help="Path to image (PNG/JPG)")
	ap.add_argument("--video", default="", help="Video path to sample a frame from")
	ap.add_argument("--time_s", type=float, default=10.0, help="Timestamp to sample from video")
	ap.add_argument("--field_rois", default=str(PROJECT_ROOT / "configs" / "2026_field_rois.yaml"))
	ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "frames" / "homography_verify.png"))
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

	field = load_field_rois(Path(args.field_rois))
	H = np.array(field.camera.homography, dtype=np.float32)  # pixel->field
	Hi = np.linalg.inv(H)  # field->pixel
	vx, vy, _, _ = field.camera.video_rect or (0, 0, img.shape[1], img.shape[0])
	FX, FY = float(field.field_size[0]), float(field.field_size[1])

	out = img.copy()

	# Draw 1m grid
	for gx in range(0, int(np.ceil(FX)) + 1):
		pts = np.array([[float(gx), 0.0], [float(gx), FY]], dtype=np.float32)
		px = fld_to_px_many(pts, Hi, vx, vy).astype(int)
		cv2.line(out, tuple(px[0]), tuple(px[1]), (0, 255, 0), 1, cv2.LINE_AA)
	for gy in range(0, int(np.ceil(FY)) + 1):
		pts = np.array([[0.0, float(gy)], [FX, float(gy)]], dtype=np.float32)
		px = fld_to_px_many(pts, Hi, vx, vy).astype(int)
		cv2.line(out, tuple(px[0]), tuple(px[1]), (0, 255, 0), 1, cv2.LINE_AA)

	# Draw ROIs (blue/red)
	colors = {"blue": (255, 0, 0), "red": (0, 0, 255)}
	for ally in ("blue", "red"):
		ally_rois = field.rois.get(ally, {})
		for rk, val in ally_rois.items():
			for poly in val.get("polygons", []):
				pts_f = np.array([[float(x), float(y)] for x, y in poly], dtype=np.float32)
				pts_px = fld_to_px_many(pts_f, Hi, vx, vy).astype(int)
				cv2.polylines(out, [pts_px.reshape(-1, 1, 2)], True, colors[ally], 2, cv2.LINE_AA)
				# label
				cx, cy = np.mean(pts_px, axis=0).astype(int)
				cv2.putText(out, rk, (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
				cv2.putText(out, rk, (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[ally], 2, cv2.LINE_AA)

	Path(args.out).parent.mkdir(parents=True, exist_ok=True)
	cv2.imwrite(args.out, out)
	print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
	main()


