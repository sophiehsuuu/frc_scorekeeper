import json
from pathlib import Path

import cv2

# import from src/
import sys
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.config import load_rules  # type: ignore  # noqa: E402
from detection.yolo_infer import load_model, infer  # type: ignore  # noqa: E402
from utils.video import VideoReader  # type: ignore  # noqa: E402


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Run YOLO on a video and write per-frame detections to JSONL (and optional MP4).")
	ap.add_argument("--weights", required=True, help="Path to YOLO .pt weights")
	ap.add_argument("--video", required=True, help="Input video path")
	default_out = PROJECT_ROOT / "outputs" / "detections" / "dets.jsonl"
	ap.add_argument("--out_jsonl", default=str(default_out), help="Output JSONL path")
	ap.add_argument("--conf", type=float, default=0.55)
	ap.add_argument("--device", default="0")
	ap.add_argument("--start_s", type=float, default=7.0, help="Start processing at this time (seconds). Default 7s.")
	ap.add_argument("--end_margin_s", type=float, default=24.0, help="Stop this many seconds before video end. Default 24s.")
	args = ap.parse_args()

	Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)

	model = load_model(args.weights, device=args.device)

	with VideoReader(args.video) as vr, open(args.out_jsonl, "w", encoding="utf-8") as f_out:
		assert vr.info is not None
		fps = vr.info.fps
		total_frames = vr.info.frame_count
		start_frame = max(0, int(args.start_s * fps))
		end_frame_exclusive = max(0, int(total_frames - args.end_margin_s * fps)) if total_frames > 0 else float("inf")

		for i, frame in vr.frames():
			# enforce time window
			if i < start_frame:
				continue
			if i >= end_frame_exclusive:
				break

			dets = infer(model, frame, conf=args.conf)
			row = {
				"frame": i,
				"detections": [
					{
						"cls_id": d.cls_id,
						"cls_name": d.cls_name,
						"conf": round(d.conf, 4),
						"xyxy": list(d.xyxy),
						"xywh": list(d.xywh),
						"center": list(d.center),
					}
					for d in dets
				],
			}
			f_out.write(json.dumps(row) + "\n")

	print(f"[OK] wrote {args.out_jsonl}")


if __name__ == "__main__":
	main()


