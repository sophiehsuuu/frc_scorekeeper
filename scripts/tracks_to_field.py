import json
from pathlib import Path
from typing import List, Tuple

import sys
import numpy as np

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.config import load_field_rois  # type: ignore  # noqa: E402


def pixel_to_field(cx: float, cy: float, H: np.ndarray) -> Tuple[float, float]:
	p = np.array([cx, cy, 1.0], dtype=np.float32)
	q = H @ p
	q = q / max(1e-6, q[2])
	return float(q[0]), float(q[1])


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Project track centers from image px to field meters using homography.")
	ap.add_argument("--tracks_jsonl", required=True, help="Input tracks JSONL (from track_jsonl.py)")
	ap.add_argument("--field_rois", default="frc_scorekeeper_starter/frc_scorekeeper_starter/configs/2026_field_rois.yaml")
	default_out_jsonl = PROJECT_ROOT / "outputs" / "tracks" / "einstein1_tracks_field.jsonl"
	default_out_csv = PROJECT_ROOT / "outputs" / "tracks" / "einstein1_tracks_field.csv"
	ap.add_argument("--out_jsonl", default=str(default_out_jsonl))
	ap.add_argument("--out_csv", default=str(default_out_csv))
	args = ap.parse_args()

	field = load_field_rois(Path(args.field_rois))
	H = np.array(field.camera.homography, dtype=np.float32)
	vrect = field.camera.video_rect or (0, 0, field.camera.frame_size[0], field.camera.frame_size[1])
	vx, vy, _, _ = vrect

	outj = Path(args.out_jsonl)
	outc = Path(args.out_csv)
	outj.parent.mkdir(parents=True, exist_ok=True)
	outc.parent.mkdir(parents=True, exist_ok=True)

	with open(args.tracks_jsonl, "r", encoding="utf-8") as f_in, \
	     open(outj, "w", encoding="utf-8") as fj, \
	     open(outc, "w", encoding="utf-8") as fc:

		fc.write("frame,id,team,cx_m,cy_m\n")

		for line in f_in:
			js = json.loads(line)
			frame_i = int(js["frame"])
			tracks = js.get("tracks") or []

			out_tracks = []
			for t in tracks:
				x1, y1, x2, y2 = t["xyxy"]
				cx = (x1 + x2) * 0.5 - vx
				cy = (y1 + y2) * 0.5 - vy
				fx, fy = pixel_to_field(cx, cy, H)
				row = dict(t)
				row["center_field_m"] = [round(fx, 3), round(fy, 3)]
				out_tracks.append(row)

				team = t.get("team", "")
				fc.write(f"{frame_i},{t['id']},{team},{fx:.3f},{fy:.3f}\n")

			fj.write(json.dumps({"frame": frame_i, "tracks": out_tracks}) + "\n")

	print(f"[OK] wrote {outj}")
	print(f"[OK] wrote {outc}")


if __name__ == "__main__":
	main()


