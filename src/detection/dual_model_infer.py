"""
Dual-model YOLO inference for separate robot and fuel detection.

Runs two models:
1. Robot model (robot.pt) - detects robots
2. Fuel model (fuels.pt) - detects fuel balls

Combines results into single JSONL output.

Optional OCR/ReID enrichment
-----------------------------
Pass --enable_ocr and/or --enable_reid to populate each robot detection with:
    "team_id"   : str | null   – bumper team number from OCR stub
    "team_conf" : float        – OCR confidence
    "embedding" : list | null  – ReID appearance vector

These fields are consumed by Tracker.update() in src/tracking/bytetrack.py for
sticky team assignment and appearance-based re-identification.  The stubs in
src/detection/ocr_stub.py return (None, 0.0) / None by default; replace their
bodies with a real model once you have one.
"""
import argparse
import sys
import io
import cv2
import json
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

THIS = Path(__file__).resolve()
_SRC_DIR = THIS.parents[1]
import sys as _sys
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from detection.ocr_stub import enrich_robot_detections  # noqa: E402

if sys.platform == 'win32':
	sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
	sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def run_dual_model_detection(
    video_path: str,
    robot_model_path: str,
    fuel_model_path: str,
    output_jsonl: str,
    imgsz: int = 640,
    conf_robot: float = 0.5,
    conf_fuel: float = 0.25,
    stride: int = 1,
    skip_start_s: float = 0.0,
    skip_end_s: float = 0.0,
    iou: float = 0.5,
    max_det_robot: int = 12,
    max_det_fuel: int = 500,
    enable_ocr: bool = False,
    enable_reid: bool = False,
):
    """
    Run detection with two separate models and combine results.
    
    Args:
        video_path: Input video
        robot_model_path: Path to robot detection model (robot.pt)
        fuel_model_path: Path to fuel detection model (fuels.pt)
        output_jsonl: Output JSONL file path
        imgsz: Inference image size
        conf_robot: Confidence threshold for robots
        conf_fuel: Confidence threshold for fuel balls
        stride: Process every Nth frame
        skip_start_s: Skip first N seconds
        skip_end_s: Skip last N seconds
        enable_ocr: If True, run OCR stub on each robot crop to get team_id/team_conf
        enable_reid: If True, run ReID stub on each robot crop to get embedding vector
    """
    
    # Load both models
    print(f"Loading robot model: {robot_model_path}")
    robot_model = YOLO(robot_model_path)
    
    print(f"Loading fuel model: {fuel_model_path}")
    fuel_model = YOLO(fuel_model_path)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps
    
    # Calculate frame range
    start_frame = int(skip_start_s * fps)
    end_frame = total_frames - int(skip_end_s * fps)
    
    print(f"\nVideo: {width}x{height} @ {fps:.1f}fps")
    print(f"Total frames: {total_frames} ({duration:.1f}s)")
    print(f"Processing frames: {start_frame} to {end_frame} (stride={stride})")
    print(f"Robot confidence: {conf_robot}, Fuel confidence: {conf_fuel}")
    print(f"Image size: {imgsz}, IoU: {iou}, max_det robot/fuel: {max_det_robot}/{max_det_fuel}")
    print(f"OCR enrichment: {enable_ocr}  |  ReID enrichment: {enable_reid}\n")
    
    # Prepare output
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Process video
    frame_num = start_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    detections_written = 0
    
    with open(output_path, 'w') as f:
        pbar = tqdm(total=(end_frame - start_frame) // stride, desc="Processing")
        
        while frame_num < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run both models (tuned for robot accuracy: iou, max_det)
            robot_results = robot_model.predict(
                source=frame,
                conf=conf_robot,
                imgsz=imgsz,
                iou=iou,
                max_det=max_det_robot,
                verbose=False,
            )
            
            fuel_results = fuel_model.predict(
                source=frame,
                conf=conf_fuel,
                imgsz=imgsz,
                iou=iou,
                max_det=max_det_fuel,
                verbose=False,
            )
            
            # Combine detections
            frame_detections = {
                'frame_num': frame_num,
                'timestamp': frame_num / fps,
                'detections': []
            }
            
            # Add robot detections (class_id=1 for robots in combined format)
            robot_dets_this_frame = []
            if robot_results and robot_results[0].boxes is not None:
                for box in robot_results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf.item())
                    robot_dets_this_frame.append({
                        'class_id': 1,
                        'class_name': 'robot',
                        'confidence': conf,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'xyxy': [int(x1), int(y1), int(x2), int(y2)],
                        'center': [int((x1+x2)/2), int((y1+y2)/2)],
                        'team_id': None,
                        'team_conf': 0.0,
                        'embedding': None,
                    })

            # Enrich robot detections with optional OCR/ReID
            if (enable_ocr or enable_reid) and robot_dets_this_frame:
                enrich_robot_detections(
                    frame, robot_dets_this_frame,
                    enable_ocr=enable_ocr,
                    enable_reid=enable_reid,
                )

            frame_detections['detections'].extend(robot_dets_this_frame)

            # Add fuel detections (class_id=0 for fuel balls)
            if fuel_results and fuel_results[0].boxes is not None:
                for box in fuel_results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf.item())
                    
                    frame_detections['detections'].append({
                        'class_id': 0,  # fuel
                        'class_name': 'FUEL',
                        'confidence': conf,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'center': [int((x1+x2)/2), int((y1+y2)/2)]
                    })
            
            # Write frame detections
            f.write(json.dumps(frame_detections) + '\n')
            detections_written += len(frame_detections['detections'])
            
            # Skip frames according to stride
            frame_num += stride
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            pbar.update(1)
        
        pbar.close()
    
    cap.release()
    
    print(f"\nDetection complete!")
    print(f"Total detections: {detections_written}")
    print(f"Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Dual-model YOLO detection (separate robot + fuel models)"
    )
    
    # Required
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--robot_model", default="robot.pt", help="Robot detection model")
    parser.add_argument("--fuel_model", default="fuels.pt", help="Fuel detection model")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    
    # Optional
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640; try 1280 for better robot accuracy)")
    parser.add_argument("--conf_robot", type=float, default=0.4, help="Robot confidence threshold (lower = more detections, more false positives)")
    parser.add_argument("--conf_fuel", type=float, default=0.25, help="Fuel confidence threshold")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--skip_start_s", type=float, default=0.0, help="Skip first N seconds")
    parser.add_argument("--skip_end_s", type=float, default=0.0, help="Skip last N seconds")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold (lower = stricter overlap removal)")
    parser.add_argument("--max_det_robot", type=int, default=12, help="Max robot detections per frame")
    parser.add_argument("--max_det_fuel", type=int, default=500, help="Max fuel detections per frame")
    parser.add_argument("--enable_ocr", action="store_true",
                        help="Run OCR stub on each robot crop to populate team_id/team_conf. "
                             "Replace src/detection/ocr_stub.py::read_team_from_crop with a real model.")
    parser.add_argument("--enable_reid", action="store_true",
                        help="Run ReID stub on each robot crop to populate embedding vector. "
                             "Replace src/detection/ocr_stub.py::embed_crop with a real model.")

    args = parser.parse_args()
    
    run_dual_model_detection(
        video_path=args.video,
        robot_model_path=args.robot_model,
        fuel_model_path=args.fuel_model,
        output_jsonl=args.out,
        imgsz=args.imgsz,
        conf_robot=args.conf_robot,
        conf_fuel=args.conf_fuel,
        stride=args.stride,
        skip_start_s=args.skip_start_s,
        skip_end_s=args.skip_end_s,
        iou=args.iou,
        max_det_robot=args.max_det_robot,
        max_det_fuel=args.max_det_fuel,
        enable_ocr=args.enable_ocr,
        enable_reid=args.enable_reid,
    )


if __name__ == "__main__":
    main()
