"""
Visualize detections at multiple timestamps to validate model performance.
"""

import json
import cv2
from pathlib import Path
from typing import List


def visualize_detections_at_timestamps(
    video_path: Path,
    detections_jsonl: Path,
    timestamps: List[float],
    output_dir: Path,
    match_id: str = "match"
):
    """
    Generate detection visualization images at specified timestamps.
    
    Args:
        video_path: Path to video file
        detections_jsonl: Path to detections JSONL
        timestamps: List of timestamps in seconds
        output_dir: Directory to save visualization images
        match_id: Match identifier for filenames
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all detections
    detections_by_frame = {}
    with open(detections_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            frame_num = data.get('frame_num', data.get('frame'))
            detections_by_frame[frame_num] = data.get('detections', [])
    
    print(f"Loaded detections for {len(detections_by_frame)} frames")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video: {fps:.1f} fps, {total_frames} frames, {duration:.1f}s duration")
    print(f"\nGenerating visualizations at {len(timestamps)} timestamps...")
    
    for ts in timestamps:
        # Convert timestamp to frame number
        target_frame = int(ts * fps)
        
        if target_frame >= total_frames:
            print(f"  WARNING: Timestamp {ts}s exceeds video duration, skipping")
            continue
        
        # Seek to frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        
        if not ret:
            print(f"  WARNING: Failed to read frame at {ts}s")
            continue
        
        # Get detections for this frame
        detections = detections_by_frame.get(target_frame, [])
        
        # Count by class
        robots = [d for d in detections if d['class_name'] == 'robot']
        fuels = [d for d in detections if d['class_name'] == 'FUEL']
        
        # Draw detections
        viz = frame.copy()
        
        # Draw fuels (yellow circles)
        for fuel in fuels:
            x1, y1, x2, y2 = fuel['bbox']
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            radius = int(min(x2 - x1, y2 - y1) / 2)
            
            # Yellow circle for fuel
            cv2.circle(viz, (cx, cy), radius, (0, 255, 255), 2)
            
            # Confidence text
            conf_text = f"{fuel['confidence']:.2f}"
            cv2.putText(viz, conf_text, (cx - 15, cy), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        # Draw robots (green boxes with ID and confidence)
        for robot in robots:
            x1, y1, x2, y2 = [int(v) for v in robot['bbox']]
            conf = robot['confidence']
            
            # Green box
            cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            # Label with confidence
            label = f"ROBOT {conf:.2f}"
            
            # Black background for text
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(viz, (x1, y1 - text_h - 10), (x1 + text_w + 5, y1), (0, 0, 0), -1)
            
            # White text
            cv2.putText(viz, label, (x1 + 2, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add summary overlay
        summary_text = [
            f"Time: {ts:.1f}s (Frame {target_frame})",
            f"Robots: {len(robots)} detected",
            f"Fuels: {len(fuels)} detected",
            f"Robot Conf: {min([r['confidence'] for r in robots], default=0):.2f}-{max([r['confidence'] for r in robots], default=0):.2f}"
        ]
        
        # Draw summary box
        y_offset = 30
        for text in summary_text:
            cv2.rectangle(viz, (10, y_offset - 25), (400, y_offset + 5), (0, 0, 0), -1)
            cv2.putText(viz, text, (15, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y_offset += 35
        
        # Save visualization
        out_path = output_dir / f"{match_id}_detections_{int(ts)}s.jpg"
        cv2.imwrite(str(out_path), viz)
        
        print(f"  {ts:5.1f}s: {len(robots)} robots, {len(fuels)} fuels -> {out_path.name}")
    
    cap.release()
    print(f"\nAll visualizations saved to {output_dir}/")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate detection visualizations at multiple timestamps"
    )
    parser.add_argument("--video", required=True, help="Video file")
    parser.add_argument("--detections", required=True, help="Detections JSONL file")
    parser.add_argument("--timestamps", default="5,15,25,35,45,55,65", 
                       help="Comma-separated timestamps in seconds")
    parser.add_argument("--out_dir", default="outputs/detection_viz", 
                       help="Output directory for visualizations")
    parser.add_argument("--match_id", default="match", help="Match ID for filenames")
    
    args = parser.parse_args()
    
    # Parse timestamps
    timestamps = [float(t.strip()) for t in args.timestamps.split(',')]
    
    visualize_detections_at_timestamps(
        video_path=Path(args.video),
        detections_jsonl=Path(args.detections),
        timestamps=timestamps,
        output_dir=Path(args.out_dir),
        match_id=args.match_id
    )


if __name__ == "__main__":
    main()
