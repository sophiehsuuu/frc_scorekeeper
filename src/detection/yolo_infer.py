from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from ultralytics import YOLO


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

