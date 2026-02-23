from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
from ultralytics import YOLO


# Default confidence thresholds per class
DEFAULT_CLASS_CONF = {
	"robot": 0.5,
	"fuel": 0.35,  # Lower threshold for fast-moving balls
	"coral": 0.4,
	"algae": 0.4,
}


@dataclass
class Detection:
	cls_id: int
	cls_name: str
	conf: float
	xyxy: Tuple[int, int, int, int]  # x1,y1,x2,y2
	xywh: Tuple[int, int, int, int]  # x,y,w,h
	center: Tuple[int, int]


def load_model(weights_path: str, device: int | str = 0, imgsz: int = 960) -> YOLO:
	"""
	Load an Ultralytics YOLO model.
	- device: 0 for GPU 0, 'cpu' to force CPU
	- imgsz: default inference size
	"""
	model = YOLO(weights_path)
	# store default settings on the model object
	model.overrides = getattr(model, "overrides", {}) or {}
	model.overrides["imgsz"] = imgsz
	model.overrides["device"] = device
	return model


def infer(model: YOLO, frame: "np.ndarray", conf: float = 0.25) -> List[Detection]:
	"""
	Run a single-frame inference. Returns a list of Detection.
	"""
	res_list = model.predict(source=frame, conf=conf, verbose=False, device=model.overrides.get("device"), imgsz=model.overrides.get("imgsz"))
	if not res_list:
		return []
	res = res_list[0]
	names = res.names  # id -> name mapping
	out: List[Detection] = []
	if res.boxes is None or len(res.boxes) == 0:
		return out
	for b in res.boxes:
		cls_id = int(b.cls.item())
		cls_name = names.get(cls_id, str(cls_id))
		score = float(b.conf.item())
		x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
		w = max(0, x2 - x1)
		h = max(0, y2 - y1)
		cx = x1 + w // 2
		cy = y1 + h // 2
		out.append(
			Detection(
				cls_id=cls_id,
				cls_name=cls_name,
				conf=score,
				xyxy=(x1, y1, x2, y2),
				xywh=(x1, y1, w, h),
				center=(cx, cy),
			)
		)
	return out


def infer_with_class_conf(
	model: YOLO,
	frame: "np.ndarray",
	class_conf: Optional[Dict[str, float]] = None,
	default_conf: float = 0.25,
) -> List[Detection]:
	"""
	Run inference with class-specific confidence thresholds.
	
	Args:
		model: YOLO model
		frame: Input frame
		class_conf: Dict mapping class name -> confidence threshold
		default_conf: Default confidence for classes not in class_conf
	
	Returns:
		List of Detection objects that pass their class-specific thresholds
	"""
	# Use lowest threshold for initial inference
	conf_thresholds = class_conf or DEFAULT_CLASS_CONF
	min_conf = min(conf_thresholds.values()) if conf_thresholds else default_conf
	
	# Run inference with lowest threshold
	all_dets = infer(model, frame, conf=min_conf)
	
	# Filter by class-specific thresholds
	out: List[Detection] = []
	for det in all_dets:
		cls_name_lower = det.cls_name.lower()
		threshold = conf_thresholds.get(cls_name_lower, default_conf)
		if det.conf >= threshold:
			out.append(det)
	
	return out


def filter_by_class(detections: List[Detection], class_names: List[str]) -> List[Detection]:
	"""Filter detections to only include specified class names (case-insensitive)."""
	class_names_lower = {c.lower() for c in class_names}
	return [d for d in detections if d.cls_name.lower() in class_names_lower]


def filter_robots(detections: List[Detection]) -> List[Detection]:
	"""Filter detections to only robots."""
	return filter_by_class(detections, ["robot"])


def filter_fuel(detections: List[Detection]) -> List[Detection]:
	"""Filter detections to only fuel balls (2026 game)."""
	return filter_by_class(detections, ["fuel"])


def filter_game_pieces(detections: List[Detection], game_year: str = "2026") -> List[Detection]:
	"""Filter detections to game pieces based on game year."""
	if game_year == "2026":
		return filter_by_class(detections, ["fuel"])
	else:
		return filter_by_class(detections, ["coral", "algae"])

