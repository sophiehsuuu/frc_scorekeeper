"""
Auto-generate bounding boxes for yellow fuel balls using color detection.
Creates YOLO format labels and optionally crops out center mass region.
"""
import argparse
import cv2
import numpy as np
from pathlib import Path


def detect_yellow_balls(frame, min_radius=10, max_radius=80, crop_center=False, use_watershed=True):
    """
    Detect yellow balls using HSV color detection + circular shape matching.
    
    Returns:
        List of (x_center, y_center, width, height) in pixels
    """
    height, width = frame.shape[:2]
    
    # Optional: Mask out center region with ball mass
    mask_center = np.ones((height, width), dtype=np.uint8) * 255
    if crop_center:
        # Mask out middle VERTICAL strip (25% width x 70% height - tall and narrow)
        cx, cy = width // 2, height // 2
        mask_w = int(width * 0.25)   # Narrower
        mask_h = int(height * 0.70)  # Much taller
        cv2.rectangle(mask_center, 
                     (cx - mask_w//2, cy - mask_h//2),
                     (cx + mask_w//2, cy + mask_h//2),
                     0, -1)
    
    # Convert to HSV for yellow detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Yellow color range (more permissive for better detection)
    # Two ranges to handle yellow hue wrap-around and lighting variations
    lower_yellow1 = np.array([18, 60, 80])    # Wider hue, lower saturation
    upper_yellow1 = np.array([40, 255, 255])
    
    lower_yellow2 = np.array([12, 40, 60])    # Even darker/shadowed yellow
    upper_yellow2 = np.array([45, 255, 255])
    
    # Create masks
    mask1 = cv2.inRange(hsv, lower_yellow1, upper_yellow1)
    mask2 = cv2.inRange(hsv, lower_yellow2, upper_yellow2)
    yellow_mask = cv2.bitwise_or(mask1, mask2)
    
    # Apply center crop mask
    yellow_mask = cv2.bitwise_and(yellow_mask, mask_center)
    
    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
    
    # Use watershed to separate touching balls if requested
    if use_watershed:
        # Distance transform
        dist_transform = cv2.distanceTransform(yellow_mask, cv2.DIST_L2, 5)
        
        # Find peaks (ball centers) - lower threshold to find more centers
        _, sure_fg = cv2.threshold(dist_transform, 0.15 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        # Find markers
        _, markers = cv2.connectedComponents(sure_fg)
        
        # Watershed
        markers = markers + 1
        markers[yellow_mask == 0] = 0
        markers = cv2.watershed(frame, markers)
        
        # Create individual masks for each ball
        contours = []
        num_balls = markers.max()
        for marker_id in range(2, num_balls + 1):  # Skip 0 (background) and 1 (boundary)
            ball_mask = np.uint8(markers == marker_id) * 255
            ball_contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours.extend(ball_contours)
    else:
        # Standard contour detection
        contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        min_area = min_radius * min_radius * 3.14
        max_area = max_radius * max_radius * 3.14
        
        if area < min_area:  # Too small
            continue
        if area > max_area:  # Too large - skip clumps we couldn't separate
            continue
        
        # Check circularity (more lenient for partial balls or motion blur)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        # More lenient circularity threshold
        if circularity < 0.3:
            continue
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Aspect ratio check (more lenient for stretched/blurred balls)
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < 0.4 or aspect_ratio > 2.5:
            continue
        
        # Expand box slightly (bounding box is tight, add margin)
        margin = 5
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(width - x, w + 2 * margin)
        h = min(height - y, h + 2 * margin)
        
        cx = x + w // 2
        cy = y + h // 2
        
        detections.append((cx, cy, w, h))
    
    return detections


def save_yolo_label(detections, img_width, img_height, out_path, class_id=0):
    """
    Save detections in YOLO format: class_id x_center y_center width height (normalized 0-1)
    """
    with open(out_path, 'w') as f:
        for cx, cy, w, h in detections:
            # Normalize to 0-1
            x_norm = cx / img_width
            y_norm = cy / img_height
            w_norm = w / img_width
            h_norm = h / img_height
            
            f.write(f"{class_id} {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n")


def visualize_detections(frame, detections, out_path):
    """
    Draw bounding boxes on frame for review.
    """
    vis = frame.copy()
    for cx, cy, w, h in detections:
        x1 = cx - w // 2
        y1 = cy - h // 2
        x2 = cx + w // 2
        y2 = cy + h // 2
        
        # Draw green box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Draw center point
        cv2.circle(vis, (cx, cy), 3, (0, 0, 255), -1)
    
    cv2.imwrite(str(out_path), vis)


def main():
    ap = argparse.ArgumentParser(description="Auto-label yellow fuel balls using color detection")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--out_dir", default="data/auto_labeled", help="Output directory for images and labels")
    ap.add_argument("--start_s", type=float, default=0.0, help="Start time in seconds")
    ap.add_argument("--end_s", type=float, default=0.0, help="End time in seconds (0 = until end)")
    ap.add_argument("--interval_s", type=float, default=1.0, help="Extract one frame every N seconds")
    ap.add_argument("--min_radius", type=int, default=10, help="Minimum ball radius in pixels")
    ap.add_argument("--max_radius", type=int, default=80, help="Maximum ball radius in pixels")
    ap.add_argument("--crop_center", action="store_true", help="Crop out center mass region (recommended)")
    ap.add_argument("--visualize", action="store_true", help="Save visualization images to review detections")
    args = ap.parse_args()
    
    # Setup directories
    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    if args.visualize:
        viz_dir = out_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Opening video: {args.video}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {args.video}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps
    
    print(f"Video: {fps:.2f} fps, {duration_s:.2f}s")
    print(f"Crop center: {args.crop_center}")
    
    # Determine range
    end_s = args.end_s if args.end_s > 0 else duration_s
    start_frame = int(args.start_s * fps)
    end_frame = int(end_s * fps)
    interval_frames = int(args.interval_s * fps)
    
    print(f"Extracting from {args.start_s}s to {end_s}s (interval: {args.interval_s}s)")
    
    # Skip to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frame_count = 0
    extracted_count = 0
    total_balls_labeled = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_frame = start_frame + frame_count
        if current_frame >= end_frame:
            break
        
        # Process at intervals
        if frame_count % interval_frames == 0:
            timestamp_s = current_frame / fps
            
            # Detect yellow balls
            detections = detect_yellow_balls(
                frame, 
                min_radius=args.min_radius,
                max_radius=args.max_radius,
                crop_center=args.crop_center,
                use_watershed=False
            )
            
            # Save image and label
            img_filename = f"frame_{timestamp_s:.2f}s_f{current_frame:06d}.jpg"
            label_filename = img_filename.replace('.jpg', '.txt')
            
            img_path = images_dir / img_filename
            label_path = labels_dir / label_filename
            
            # Save frame with center masked (prevent negative learning)
            frame_to_save = frame.copy()
            if args.crop_center:
                height, width = frame_to_save.shape[:2]
                cx, cy = width // 2, height // 2
                mask_w = int(width * 0.15)   # Smaller - 15% width
                mask_h = int(height * 0.50)  # Smaller - 50% height
                # Draw black rectangle over center mass
                cv2.rectangle(frame_to_save, 
                            (cx - mask_w//2, cy - mask_h//2),
                            (cx + mask_w//2, cy + mask_h//2),
                            (0, 0, 0), -1)
            
            cv2.imwrite(str(img_path), frame_to_save)
            
            # Save YOLO labels (class 0 = FUEL)
            save_yolo_label(detections, frame.shape[1], frame.shape[0], label_path, class_id=0)
            
            extracted_count += 1
            total_balls_labeled += len(detections)
            
            print(f"Frame {extracted_count}: {img_filename} - {len(detections)} balls detected")
            
            # Optional visualization (use the same cropped frame so you see what model will see)
            if args.visualize:
                viz_path = viz_dir / img_filename
                visualize_detections(frame_to_save, detections, viz_path)
        
        frame_count += 1
    
    cap.release()
    
    print(f"\n✅ Done!")
    print(f"Extracted: {extracted_count} frames")
    print(f"Total balls labeled: {total_balls_labeled}")
    print(f"Average per frame: {total_balls_labeled/extracted_count:.1f}")
    print(f"\nOutput:")
    print(f"  Images: {images_dir}")
    print(f"  Labels: {labels_dir}")
    if args.visualize:
        print(f"  Visualizations: {viz_dir}")
    
    print(f"\n📝 Next steps:")
    print(f"1. Review visualizations (if enabled) to check quality")
    print(f"2. Import to Roboflow/Label Studio for manual corrections")
    print(f"3. Add robot labels manually (or use existing robot model to pre-label)")
    print(f"4. Create data.yaml for training")
    print(f"5. Train YOLO model")


if __name__ == "__main__":
    main()
