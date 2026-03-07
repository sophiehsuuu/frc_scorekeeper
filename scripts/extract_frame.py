"""
Extract a single frame from a video (e.g. for homography calibration or ROI drawing).

Usage:
  python scripts/extract_frame.py --video raw/week1final1.mp4 --time_s 30 --out raw/week1final1_frame.png
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser(description="Extract one frame from video")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--time_s", type=float, default=30.0, help="Time in seconds to extract")
    ap.add_argument("--out", required=True, help="Output image path (e.g. .png)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_num = int(args.time_s * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise SystemExit(f"Cannot read frame at {args.time_s}s (frame {frame_num})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    print(f"Saved frame at t={args.time_s}s ({frame.shape[1]}x{frame.shape[0]}) -> {out_path}")


if __name__ == "__main__":
    main()
