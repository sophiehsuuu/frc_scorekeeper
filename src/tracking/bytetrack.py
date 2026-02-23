from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
	ax1, ay1, ax2, ay2 = a
	bx1, by1, bx2, by2 = b
	ix1 = max(ax1, bx1)
	iy1 = max(ay1, by1)
	ix2 = min(ax2, bx2)
	iy2 = min(ay2, by2)
	iw = max(0, ix2 - ix1)
	ih = max(0, iy2 - iy1)
	inter = iw * ih
	if inter <= 0:
		return 0.0
	area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
	area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
	union = area_a + area_b - inter
	return inter / union if union > 0 else 0.0


class KalmanFilter2D:
	"""
	Simple 2D Kalman filter for tracking center position and velocity.
	State: [x, y, vx, vy]
	Measurement: [x, y]
	"""
	def __init__(self, process_noise: float = 1.0, measurement_noise: float = 1.0):
		# State transition matrix (constant velocity model)
		self.F = np.array([
			[1, 0, 1, 0],
			[0, 1, 0, 1],
			[0, 0, 1, 0],
			[0, 0, 0, 1]
		], dtype=np.float32)
		
		# Measurement matrix (we only observe x, y)
		self.H = np.array([
			[1, 0, 0, 0],
			[0, 1, 0, 0]
		], dtype=np.float32)
		
		# Process noise covariance
		self.Q = np.eye(4, dtype=np.float32) * process_noise
		
		# Measurement noise covariance
		self.R = np.eye(2, dtype=np.float32) * measurement_noise
		
		# State estimate and covariance
		self.x = np.zeros(4, dtype=np.float32)  # [x, y, vx, vy]
		self.P = np.eye(4, dtype=np.float32) * 100  # Initial uncertainty
		
		self._initialized = False
	
	def init(self, cx: float, cy: float) -> None:
		"""Initialize state with first measurement."""
		self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float32)
		self.P = np.eye(4, dtype=np.float32) * 100
		self._initialized = True
	
	def predict(self) -> Tuple[float, float]:
		"""Predict next state, return predicted (x, y)."""
		if not self._initialized:
			return (0.0, 0.0)
		self.x = self.F @ self.x
		self.P = self.F @ self.P @ self.F.T + self.Q
		return (float(self.x[0]), float(self.x[1]))
	
	def update(self, cx: float, cy: float) -> Tuple[float, float, float, float]:
		"""Update with measurement, return (x, y, vx, vy)."""
		if not self._initialized:
			self.init(cx, cy)
			return (cx, cy, 0.0, 0.0)
		
		z = np.array([cx, cy], dtype=np.float32)
		y = z - self.H @ self.x  # Innovation
		S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
		K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
		self.x = self.x + K @ y
		self.P = (np.eye(4, dtype=np.float32) - K @ self.H) @ self.P
		return (float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3]))
	
	def get_velocity(self) -> Tuple[float, float]:
		"""Return current velocity estimate (vx, vy)."""
		if not self._initialized:
			return (0.0, 0.0)
		return (float(self.x[2]), float(self.x[3]))
	
	def get_position(self) -> Tuple[float, float]:
		"""Return current position estimate (x, y)."""
		if not self._initialized:
			return (0.0, 0.0)
		return (float(self.x[0]), float(self.x[1]))


# Default tracking parameters for different object classes
CLASS_PARAMS = {
	"robot": {
		"iou_thresh": 0.3,
		"max_age": 30,
		"persist_age": 90,
		"reattach_iou": 0.2,
		"reattach_radius_px": 150,
		"use_kalman": False,
	},
	"fuel": {
		"iou_thresh": 0.2,  # Lower threshold for fast-moving balls
		"max_age": 45,  # Longer before marking as lost
		"persist_age": 180,  # Much longer persistence for occlusions
		"reattach_iou": 0.15,  # More lenient reattachment
		"reattach_radius_px": 350,  # Larger radius for fast movement
		"use_kalman": True,  # Use Kalman filter for motion prediction
	},
}


@dataclass
class Track:
	id: int
	xyxy: Tuple[int, int, int, int]
	conf: float
	cls_name: str
	time_since_update: int = 0
	age: int = 0
	history: List[Tuple[int, int, int, int]] = field(default_factory=list)
	lost_frames: int = 0
	# Velocity tracking for trajectory analysis
	velocity: Tuple[float, float] = (0.0, 0.0)  # (vx, vy) in pixels/frame
	kalman: Optional[KalmanFilter2D] = None
	
	def get_center(self) -> Tuple[float, float]:
		"""Return center of bounding box."""
		x1, y1, x2, y2 = self.xyxy
		return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


class Tracker:
	"""
	IOU-based tracker (ByteTrack-like assignment) with class-specific parameters
	and optional Kalman filtering for fast objects like fuel balls.
	"""
	def __init__(
		self,
		iou_thresh: float = 0.3,
		max_age: int = 30,
		min_conf: float = 0.2,
		persist_age: int = 90,
		reattach_iou: float = 0.2,
		reattach_radius_px: int = 150,
		cls_name: str = "robot",
		use_kalman: bool = False,
	):
		# Get class-specific defaults, then override with explicit params
		defaults = CLASS_PARAMS.get(cls_name.lower(), CLASS_PARAMS["robot"])
		
		self.iou_thresh = iou_thresh if iou_thresh != 0.3 else defaults["iou_thresh"]
		self.max_age = max_age if max_age != 30 else defaults["max_age"]
		self.min_conf = min_conf
		self.persist_age = persist_age if persist_age != 90 else defaults["persist_age"]
		self.reattach_iou = reattach_iou if reattach_iou != 0.2 else defaults["reattach_iou"]
		self.reattach_radius_px = reattach_radius_px if reattach_radius_px != 150 else defaults["reattach_radius_px"]
		self.use_kalman = use_kalman or defaults.get("use_kalman", False)
		self.cls_name = cls_name
		
		self.tracks: Dict[int, Track] = {}
		self.lost: Dict[int, Track] = {}
		self._next_id = 1

	@classmethod
	def for_class(cls, cls_name: str, min_conf: float = 0.2) -> "Tracker":
		"""Factory method to create tracker with class-specific parameters."""
		params = CLASS_PARAMS.get(cls_name.lower(), CLASS_PARAMS["robot"])
		return cls(
			iou_thresh=params["iou_thresh"],
			max_age=params["max_age"],
			min_conf=min_conf,
			persist_age=params["persist_age"],
			reattach_iou=params["reattach_iou"],
			reattach_radius_px=params["reattach_radius_px"],
			cls_name=cls_name,
			use_kalman=params.get("use_kalman", False),
		)

	def _center(self, xyxy: Tuple[int, int, int, int]) -> Tuple[float, float]:
		x1, y1, x2, y2 = xyxy
		return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

	def _update_track_velocity(self, tr: Track, new_xyxy: Tuple[int, int, int, int]) -> None:
		"""Update velocity estimate for a track."""
		new_cx, new_cy = self._center(new_xyxy)
		
		if self.use_kalman:
			# Use Kalman filter for velocity estimation
			if tr.kalman is None:
				tr.kalman = KalmanFilter2D(process_noise=2.0, measurement_noise=1.0)
			_, _, vx, vy = tr.kalman.update(new_cx, new_cy)
			tr.velocity = (vx, vy)
		else:
			# Simple velocity from last position
			if tr.history:
				old_cx, old_cy = self._center(tr.history[-1])
				tr.velocity = (new_cx - old_cx, new_cy - old_cy)

	def _predict_position(self, tr: Track) -> Tuple[float, float]:
		"""Predict next position using Kalman filter or simple velocity model."""
		if self.use_kalman and tr.kalman is not None:
			return tr.kalman.predict()
		else:
			cx, cy = self._center(tr.xyxy)
			vx, vy = tr.velocity
			return (cx + vx, cy + vy)

	def update(self, detections: List[Dict]) -> List[Track]:
		"""
		detections: list of {xyxy:[x1,y1,x2,y2], conf:float, cls_name:str}
		Returns active tracks after assignment.
		"""
		dets = [d for d in detections if d.get("conf", 0.0) >= self.min_conf]

		# Mark all tracks as not updated and predict positions for Kalman tracks
		for tr in self.tracks.values():
			tr.time_since_update += 1
			tr.age += 1
			if self.use_kalman and tr.kalman is not None:
				tr.kalman.predict()

		# Assignment by IOU to active tracks
		assigned_tr_ids: set[int] = set()
		used_det_idx: set[int] = set()

		for det_idx, det in enumerate(dets):
			best_iou = 0.0
			best_tr_id: Optional[int] = None
			dxy = tuple(map(int, det["xyxy"]))  # type: ignore

			for tr_id, tr in self.tracks.items():
				if tr_id in assigned_tr_ids:
					continue
				iou = iou_xyxy(tr.xyxy, dxy)  # type: ignore
				if iou > best_iou:
					best_iou = iou
					best_tr_id = tr_id

			if best_tr_id is not None and best_iou >= self.iou_thresh:
				# Update existing track
				tr = self.tracks[best_tr_id]
				self._update_track_velocity(tr, dxy)  # type: ignore
				tr.xyxy = dxy  # type: ignore
				tr.conf = float(det.get("conf", tr.conf))
				tr.cls_name = str(det.get("cls_name", tr.cls_name))
				tr.time_since_update = 0
				tr.history.append(dxy)  # type: ignore
				assigned_tr_ids.add(best_tr_id)
				used_det_idx.add(det_idx)

		# Try to reattach unmatched detections to LOST tracks (ID persistence through occlusions)
		for det_idx, det in enumerate(dets):
			if det_idx in used_det_idx:
				continue
			dxy = tuple(map(int, det["xyxy"]))  # type: ignore
			dc = self._center(dxy)  # type: ignore
			best_score = -1.0
			best_lost_id: Optional[int] = None

			for lost_id, ltr in self.lost.items():
				# skip long-gone
				if ltr.lost_frames > self.persist_age:
					continue
				
				iou = iou_xyxy(ltr.xyxy, dxy)  # type: ignore
				
				# Use predicted position for distance calculation if Kalman is enabled
				if self.use_kalman and ltr.kalman is not None:
					pred_cx, pred_cy = ltr.kalman.get_position()
				else:
					pred_cx, pred_cy = self._center(ltr.xyxy)
				
				dr = ((dc[0] - pred_cx) ** 2 + (dc[1] - pred_cy) ** 2) ** 0.5
				
				# consider match if either IOU is acceptable or within radius
				if iou >= self.reattach_iou or dr <= float(self.reattach_radius_px):
					# score: prefer higher IOU, then closer distance
					score = iou - 0.0001 * dr
					if score > best_score:
						best_score = score
						best_lost_id = lost_id

			if best_lost_id is not None:
				# resurrect lost track with same ID
				tr = self.lost.pop(best_lost_id)
				self._update_track_velocity(tr, dxy)  # type: ignore
				tr.xyxy = dxy  # type: ignore
				tr.conf = float(det.get("conf", tr.conf))
				tr.cls_name = str(det.get("cls_name", tr.cls_name))
				tr.time_since_update = 0
				tr.lost_frames = 0
				tr.history.append(dxy)  # type: ignore
				self.tracks[best_lost_id] = tr
				assigned_tr_ids.add(best_lost_id)
				used_det_idx.add(det_idx)

		# Create new tracks for unmatched dets
		for det_idx, det in enumerate(dets):
			if det_idx in used_det_idx:
				continue
			dxy = tuple(map(int, det["xyxy"]))  # type: ignore
			tr_id = self._next_id
			self._next_id += 1
			
			# Initialize Kalman filter if enabled
			kalman = None
			if self.use_kalman:
				kalman = KalmanFilter2D(process_noise=2.0, measurement_noise=1.0)
				cx, cy = self._center(dxy)  # type: ignore
				kalman.init(cx, cy)
			
			self.tracks[tr_id] = Track(
				id=tr_id,
				xyxy=dxy,  # type: ignore
				conf=float(det.get("conf", 0.0)),
				cls_name=str(det.get("cls_name", "")),
				time_since_update=0,
				age=1,
				history=[dxy],  # type: ignore
				kalman=kalman,
			)

		# Move stale active tracks to LOST
		to_lost = [tr_id for tr_id, tr in self.tracks.items() if tr.time_since_update > self.max_age]
		for tr_id in to_lost:
			tr = self.tracks.pop(tr_id, None)
			if tr is not None:
				tr.lost_frames = 0
				self.lost[tr_id] = tr

		# Age and prune LOST tracks
		drop_ids: List[int] = []
		for lost_id, ltr in self.lost.items():
			ltr.lost_frames += 1
			if ltr.lost_frames > self.persist_age:
				drop_ids.append(lost_id)
		for lost_id in drop_ids:
			self.lost.pop(lost_id, None)

		# Return active tracks
		return list(self.tracks.values())

