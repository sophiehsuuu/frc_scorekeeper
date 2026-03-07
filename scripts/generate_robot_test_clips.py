"""
Generate short robot-detection test clips to validate the current robot model.

Creates two MP4 clips (default 10 seconds each):
1. From the start of the match video
2. Centered around the midpoint of the match

Each frame in these clips is run through the robot YOLO model (robot.pt by
default), and detections are drawn as green boxes with confidence scores.
"""

import argparse
import io
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO
from tqdm import tqdm


if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def generate_segment_clip(
    cap: cv2.VideoCapture,
    robot_model: YOLO,
    fps: float,
    width: int,
    height: int,
    start_s: float,
    end_s: float,
    out_path: Path,
    conf_robot: float,
    imgsz: int,
    iou: float,
    max_det_robot: int,
) -> None:
    """
    Run robot detection on a time segment and write an annotated MP4 clip.
    """
    start_frame = max(int(start_s * fps), 0)
    end_frame = max(int(end_s * fps), start_frame + 1)

    total_frames = end_frame - start_frame
    if total_frames <= 0:
        print(f"[SKIP] Empty segment {start_s:.1f}s–{end_s:.1f}s")
        return

    print(
        f"\n[SEGMENT] {start_s:.1f}s–{end_s:.1f}s "
        f"(frames {start_frame}–{end_frame - 1}, {total_frames} frames)"
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    pbar = tqdm(total=total_frames, desc=out_path.name, unit="frame")

    frame_idx = start_frame
    written = 0

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            print(f"\n[WARN] Failed to read frame {frame_idx}, stopping segment.")
            break

        # Run robot model on this frame
        results = robot_model.predict(
            source=frame,
            conf=conf_robot,
            imgsz=imgsz,
            iou=iou,
            max_det=max_det_robot,
            verbose=False,
        )

        robots = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf.item())
                robots.append((int(x1), int(y1), int(x2), int(y2), conf))

        viz = frame.copy()

        # Draw robots (green boxes with confidence)
        for x1, y1, x2, y2, conf in robots:
            cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 3)
            label = f"ROBOT {conf:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                viz,
                (x1, max(0, y1 - text_h - 10)),
                (x1 + text_w + 5, y1),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                viz,
                label,
                (x1 + 2, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # Overlay simple HUD with time and count
        t_s = frame_idx / fps if fps > 0 else 0.0
        hud_lines = [
            f"t={t_s:6.2f}s  frame={frame_idx}",
            f"robots={len(robots)}   conf≈{min([r[4] for r in robots], default=0):.2f}–"
            f"{max([r[4] for r in robots], default=0):.2f}",
        ]
        y = 30
        for line in hud_lines:
            cv2.rectangle(viz, (10, y - 22), (420, y + 6), (0, 0, 0), -1)
            cv2.putText(
                viz,
                line,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            y += 28

        writer.write(viz)
        written += 1
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    writer.release()

    print(f"[DONE] Wrote {written} frames → {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Generate two robot-detection test clips (start + midpoint) "
            "so you can visually inspect how well robots are being detected."
        )
    )

    ap.add_argument(
        "--video",
        required=True,
        help="Path to match video (e.g. week0final1.mp4)",
    )
    ap.add_argument(
        "--robot_model",
        default="robot.pt",
        help="Path to robot detection model (default: robot.pt)",
    )
    ap.add_argument(
        "--segment_length",
        type=float,
        default=10.0,
        help="Length (seconds) of each test clip (default: 10s)",
    )
    ap.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (try 1280 for better robot accuracy)",
    )
    ap.add_argument(
        "--conf_robot",
        type=float,
        default=0.4,
        help="Robot confidence threshold",
    )
    ap.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="NMS IoU threshold",
    )
    ap.add_argument(
        "--max_det_robot",
        type=int,
        default=12,
        help="Max robot detections per frame",
    )
    ap.add_argument(
        "--out_dir",
        default="outputs/test_clips",
        help="Output directory for MP4 clips",
    )
    ap.add_argument(
        "--match_id",
        default="week0final1",
        help="Match ID used in output filenames",
    )

    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    print(f"Video: {video_path}")
    print(f"Robot model: {args.robot_model}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0.0

    print(
        f"Resolution: {width}x{height}, fps={fps:.2f}, "
        f"frames={total_frames}, duration={duration:.1f}s"
    )

    # Load robot model once
    print("\nLoading robot model...")
    robot_model = YOLO(args.robot_model)

    out_root = Path(args.out_dir)

    # Segment 1: from the very start
    seg_len = min(args.segment_length, max(duration, 0.0))
    start_clip = out_root / f"{args.match_id}_robot_start_{int(seg_len)}s.mp4"
    generate_segment_clip(
        cap=cap,
        robot_model=robot_model,
        fps=fps,
        width=width,
        height=height,
        start_s=0.0,
        end_s=seg_len,
        out_path=start_clip,
        conf_robot=args.conf_robot,
        imgsz=args.imgsz,
        iou=args.iou,
        max_det_robot=args.max_det_robot,
    )

    # Segment 2: centered around the midpoint
    if duration > 0:
        mid = duration / 2.0
        half_seg = args.segment_length / 2.0
        seg2_start = max(0.0, mid - half_seg)
        seg2_end = min(duration, mid + half_seg)

        mid_clip = out_root / f"{args.match_id}_robot_mid_{int(seg2_end - seg2_start)}s.mp4"
        generate_segment_clip(
            cap=cap,
            robot_model=robot_model,
            fps=fps,
            width=width,
            height=height,
            start_s=seg2_start,
            end_s=seg2_end,
            out_path=mid_clip,
            conf_robot=args.conf_robot,
            imgsz=args.imgsz,
            iou=args.iou,
            max_det_robot=args.max_det_robot,
        )
    else:
        print("\n[WARN] Video duration is zero; skipping midpoint clip.")

    cap.release()

    print("\nAll test clips generated.")


if __name__ == "__main__":
    main()

