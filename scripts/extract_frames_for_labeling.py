"""
Extract frames from video for annotation/labeling.
"""
import argparse
import cv2
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Extract frames from video for annotation")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--out_dir", default="data/frames_to_label", help="Output directory for frames")
    ap.add_argument("--start_s", type=float, default=0.0, help="Start time in seconds")
    ap.add_argument("--end_s", type=float, default=0.0, help="End time in seconds (0 = until end)")
    ap.add_argument("--interval_s", type=float, default=1.0, help="Extract one frame every N seconds")
    ap.add_argument("--prefix", default="frame", help="Prefix for frame filenames")
    args = ap.parse_args()
    
    # Setup output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Opening video: {args.video}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {args.video}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps
    
    print(f"Video info: {fps:.2f} fps, {total_frames} frames, {duration_s:.2f}s duration")
    
    # Determine end time
    end_s = args.end_s if args.end_s > 0 else duration_s
    
    print(f"Extracting frames from {args.start_s}s to {end_s}s")
    print(f"Interval: 1 frame every {args.interval_s}s")
    
    # Calculate frame numbers to extract
    interval_frames = int(args.interval_s * fps)
    start_frame = int(args.start_s * fps)
    end_frame = int(end_s * fps)
    
    frame_count = 0
    extracted_count = 0
    
    # Skip to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_frame = start_frame + frame_count
        if current_frame >= end_frame:
            break
        
        # Extract frame at intervals
        if frame_count % interval_frames == 0:
            timestamp_s = current_frame / fps
            # Save with timestamp in filename
            out_filename = f"{args.prefix}_{timestamp_s:.2f}s_f{current_frame:06d}.jpg"
            out_path = out_dir / out_filename
            cv2.imwrite(str(out_path), frame)
            extracted_count += 1
            print(f"Extracted frame {extracted_count}: {out_filename} (time: {timestamp_s:.2f}s)")
        
        frame_count += 1
    
    cap.release()
    
    print(f"\n✅ Done! Extracted {extracted_count} frames to {out_dir}")
    print(f"\nNext steps:")
    print(f"1. Go to {out_dir}")
    print(f"2. Upload frames to annotation tool (Roboflow, Label Studio, etc.)")
    print(f"3. Label robots and FUEL balls")
    print(f"4. Export in YOLO format")
    print(f"5. Retrain your model")


if __name__ == "__main__":
    main()
