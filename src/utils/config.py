from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml


class ConfigError(Exception):
	"""Human-friendly config validation error."""


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
	if key not in mapping:
		raise ConfigError(f"Missing key '{key}' in {where}")
	return mapping[key]


def _require_list_len(lst: Any, n: int, where: str) -> List[Any]:
	if not isinstance(lst, list) or len(lst) != n:
		raise ConfigError(f"Expected list of length {n} in {where}, got {lst!r}")
	return lst


@dataclass
class CameraInfo:
	layout: str
	view: str
	frame_size: Tuple[int, int]
	video_rect: Optional[Tuple[int, int, int, int]]
	homography: List[List[float]]


@dataclass
class FieldROIs:
	coords_mode: str
	field_size_m: Tuple[float, float]
	camera: CameraInfo
	rois: Dict[str, Any]


@dataclass
class Period:
	name: str
	start_s: float
	end_s: float
	grace_s: float = 0.0


@dataclass
class RulesConfig:
	time_mode: str
	transition_gap_s: float
	camera_layout: str
	camera_view: str
	periods: List[Period]
	scoring_objects: List[Dict[str, Any]]
	robot_actions: List[Dict[str, Any]]
	coopertition: Dict[str, Any]
	ranking_points: Dict[str, Any]
	attribution: Dict[str, Any]
	filters: Dict[str, Any]
	rois_file: str


def load_yaml(path: Path) -> Dict[str, Any]:
	if not path.exists():
		raise ConfigError(f"Config file not found: {path}")
	try:
		with open(path, "r", encoding="utf-8") as f:
			return yaml.safe_load(f) or {}
	except Exception as e:
		raise ConfigError(f"Failed to read YAML {path}: {e}") from e


def load_json(path: Path) -> Dict[str, Any]:
	if not path.exists():
		raise ConfigError(f"Config file not found: {path}")
	try:
		with open(path, "r", encoding="utf-8") as f:
			return json.load(f)
	except Exception as e:
		raise ConfigError(f"Failed to read JSON {path}: {e}") from e


def load_cameras_json(path: Path, layout: str, view: str) -> CameraInfo:
	data = load_json(path)
	if layout not in data:
		raise ConfigError(f"Layout '{layout}' not found in {path}")
	lay = data[layout] or {}
	fs = _require_list_len(_require(lay, "frame_size", f"{path}[{layout}]"), 2, f"{path}[{layout}].frame_size")
	frame_size = (int(fs[0]), int(fs[1]))
	view_obj = lay.get(view) or {}
	video_rect = None
	if "video_rect" in view_obj:
		vr = _require_list_len(view_obj["video_rect"], 4, f"{path}[{layout}][{view}].video_rect")
		video_rect = (int(vr[0]), int(vr[1]), int(vr[2]), int(vr[3]))
	H = _require(view_obj, "homography", f"{path}[{layout}][{view}]")
	if not (isinstance(H, list) and len(H) == 3 and all(isinstance(r, list) and len(r) == 3 for r in H)):
		raise ConfigError(f"Homography must be 3x3 in {path}[{layout}][{view}].homography")
	return CameraInfo(layout=layout, view=view, frame_size=frame_size, video_rect=video_rect, homography=H)


def load_field_rois(path: Path) -> FieldROIs:
	data = load_yaml(path)
	coords_mode = _require(data, "coords_mode", f"{path}")
	if coords_mode not in ("field_norm", "image_px"):
		raise ConfigError(f"{path}: coords_mode must be 'field_norm' or 'image_px', got {coords_mode}")
	fs = _require(data, "field_size_m", f"{path}.field_size_m")
	field_size = (float(_require(fs, "x", f"{path}.field_size_m")), float(_require(fs, "y", f"{path}.field_size_m")))
	cam = _require(data, "camera", f"{path}.camera")
	layout = _require(cam, "layout", f"{path}.camera")
	view = _require(cam, "view", f"{path}.camera")
	frame_size = tuple(_require_list_len(_require(cam, "frame_size", f"{path}.camera"), 2, f"{path}.camera.frame_size"))  # type: ignore
	video_rect = tuple(_require_list_len(cam["video_rect"], 4, f"{path}.camera.video_rect")) if "video_rect" in cam else None  # type: ignore
	H = _require(cam, "homography", f"{path}.camera")
	if not (isinstance(H, list) and len(H) == 3 and all(isinstance(r, list) and len(r) == 3 for r in H)):
		raise ConfigError(f"{path}.camera.homography must be 3x3")
	rois = _require(data, "rois", f"{path}")
	return FieldROIs(
		coords_mode=coords_mode,
		field_size_m=field_size,
		camera=CameraInfo(layout=str(layout), view=str(view), frame_size=(int(frame_size[0]), int(frame_size[1])), video_rect=video_rect, homography=H),  # type: ignore
		rois=rois,
	)


def load_rules(path: Path) -> RulesConfig:
	data = load_yaml(path)
	time_mode = _require(data, "time_mode", f"{path}")
	transition_gap_s = float(_require(data, "transition_gap_s", f"{path}"))
	camera = _require(data, "camera", f"{path}")
	camera_layout = str(_require(camera, "layout", f"{path}.camera"))
	camera_view = str(camera.get("view") or "top_fullfield")
	periods_raw = data.get("periods") or []
	if not isinstance(periods_raw, list) or not periods_raw:
		raise ConfigError(f"{path}.periods must be a non-empty list")
	periods: List[Period] = []
	for p in periods_raw:
		periods.append(
			Period(
				name=str(_require(p, "name", f"{path}.periods[i]")),
				start_s=float(_require(p, "start_s", f"{path}.periods[i]")),
				end_s=float(_require(p, "end_s", f"{path}.periods[i]")),
				grace_s=float(p.get("grace_s") or 0.0),
			)
		)
	rois_file = str(_require(data, "rois_file", f"{path}"))
	return RulesConfig(
		time_mode=str(time_mode),
		transition_gap_s=transition_gap_s,
		camera_layout=camera_layout,
		camera_view=camera_view,
		periods=periods,
		scoring_objects=list(data.get("scoring_objects") or []),
		robot_actions=list(data.get("robot_actions") or []),
		coopertition=dict(data.get("coopertition") or {}),
		ranking_points=dict(data.get("ranking_points") or {}),
		attribution=dict(data.get("attribution") or {}),
		filters=dict(data.get("filters") or {}),
		rois_file=rois_file,
	)


def load_overlays(path: Path, layout: str) -> Dict[str, Tuple[int, int, int, int]]:
	js = load_json(path)
	if layout not in js:
		raise ConfigError(f"Layout '{layout}' not found in overlays: {path}")
	ov = js[layout] or {}
	out: Dict[str, Tuple[int, int, int, int]] = {}
	for k in ("clock", "blue_score", "red_score"):
		if k not in ov:
			raise ConfigError(f"Missing ROI '{k}' in {path} for layout '{layout}'.")
		rect = ov[k]
		if not (isinstance(rect, list) and len(rect) == 4):
			raise ConfigError(f"ROI '{k}' must be [x,y,w,h] in {path}")
		out[k] = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
	return out


