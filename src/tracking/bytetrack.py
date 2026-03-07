from __future__ import annotations

import sys
import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

if sys.platform == 'win32':
	sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
	sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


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


# Default tracking parameters for different object classes.
# Robot params are tuned for FRC: robots can occlude for ~3-4 s (90-120 frames at 30fps),
# move fast (up to 6 m/s), and there are only 6 per match.
# Fuel params use Kalman prediction since balls move quickly and predictably.
CLASS_PARAMS = {
	"robot": {
		"iou_thresh": 0.2,           # permissive IoU so partial overlaps still match
		"max_age": 90,               # ~3 s at 30 fps before moving to lost pool
		"persist_age": 200,          # ~6.5 s in lost pool (survives under-field crossing)
		"reattach_iou": 0.1,         # very permissive for reattach after occlusion
		"reattach_radius_px": 250,   # ~1/4 frame width; generous for fast robots
		"use_kalman": False,
		"min_hits": 3,               # require 3 consecutive hits before output (reduces ghosts)
	},
	"fuel": {
		"iou_thresh": 0.2,
		"max_age": 45,
		"persist_age": 180,
		"reattach_iou": 0.15,
		"reattach_radius_px": 350,
		"use_kalman": True,
		"min_hits": 1,               # fuel balls appear/disappear quickly; output immediately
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
	# Sticky team assignment state
	team_scores: Dict[str, float] = field(default_factory=dict)
	locked_team: Optional[str] = None
	team_locked_at_frame: Optional[int] = None
	last_seen_frame: int = 0
	hits: int = 0  # number of successful assignments
	# Pending team switch state for hysteresis (only flip after sustained evidence)
	pending_switch_team: Optional[str] = None
	pending_switch_frames: int = 0
	# Optional ReID appearance descriptor (e.g., 1D embedding vector)
	embedding: Optional[np.ndarray] = None
	
	def get_center(self) -> Tuple[float, float]:
		"""Return center of bounding box."""
		x1, y1, x2, y2 = self.xyxy
		return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


class Tracker:
	"""
	IOU-based tracker (ByteTrack-like assignment) with class-specific parameters
	and optional Kalman filtering for fast objects like fuel balls.
	"""
	# Sentinel used to detect "caller passed the Python default, so use CLASS_PARAMS"
	_UNSET_INT = -999
	_UNSET_FLOAT = -999.0

	def __init__(
		self,
		iou_thresh: float = _UNSET_FLOAT,
		max_age: int = _UNSET_INT,
		min_conf: float = 0.2,
		persist_age: int = _UNSET_INT,
		reattach_iou: float = _UNSET_FLOAT,
		reattach_radius_px: int = _UNSET_INT,
		cls_name: str = "robot",
		use_kalman: bool = False,
		min_hits: int = _UNSET_INT,
		match_thresh: float = 0.0,
		# Team locking parameters (plan section 6: need several OCR readings before lock)
		team_lock_thresh: float = 4.0,   # sum of team_conf readings needed to lock
		team_ratio_thresh: float = 2.0,  # best/second-best ratio required
		team_switch_margin: float = 2.0, # challenger must beat locked score by this much
		team_pending_frames: int = 10,   # frames a challenger must stay best before switch
		team_match_bonus: float = 0.1,
		team_mismatch_penalty: float = 0.05,
		# ReID weighting
		reid_weight: float = 0.2,
	):
		"""
		Create a tracker.  All numeric params default to class-specific values from
		CLASS_PARAMS when left at their sentinel (_UNSET_*), so you normally only
		need to pass cls_name and min_conf.
		"""
		defaults = CLASS_PARAMS.get(cls_name.lower(), CLASS_PARAMS["robot"])

		def _fi(val: float, key: str) -> float:
			return float(defaults[key]) if val == self._UNSET_FLOAT else float(val)

		def _ii(val: int, key: str) -> int:
			return int(defaults[key]) if val == self._UNSET_INT else int(val)

		self.iou_thresh        = _fi(iou_thresh,        "iou_thresh")
		self.max_age           = _ii(max_age,            "max_age")
		self.min_conf          = float(min_conf)
		self.persist_age       = _ii(persist_age,        "persist_age")
		self.reattach_iou      = _fi(reattach_iou,       "reattach_iou")
		self.reattach_radius_px= _ii(reattach_radius_px, "reattach_radius_px")
		self.use_kalman        = use_kalman or bool(defaults.get("use_kalman", False))
		self.min_hits          = max(1, _ii(min_hits,    "min_hits"))
		self.match_thresh      = float(match_thresh)
		self.team_lock_thresh  = float(team_lock_thresh)
		self.team_ratio_thresh = float(team_ratio_thresh)
		self.team_switch_margin= float(team_switch_margin)
		self.team_match_bonus  = float(team_match_bonus)
		self.team_mismatch_penalty = float(team_mismatch_penalty)
		self.reid_weight       = float(reid_weight)
		self.team_pending_frames = int(max(1, team_pending_frames))
		self.cls_name          = cls_name

		self.tracks: Dict[int, Track] = {}
		self.lost: Dict[int, Track] = {}
		self._next_id = 1
		self._frame_idx = 0

	@classmethod
	def for_class(cls, cls_name: str, min_conf: float = 0.2, **kwargs) -> "Tracker":
		"""
		Create a tracker with class-specific defaults from CLASS_PARAMS.

		Any keyword argument accepted by __init__ can be passed to override a default.
		"""
		return cls(cls_name=cls_name, min_conf=min_conf, **kwargs)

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
	
	def _extract_team(self, det: Dict) -> Tuple[Optional[str], float]:
		"""
		Extract team reading from a detection.
		By convention we look for det['team_id'] and det['team_conf'].
		If you have your own OCR head, populate those fields before calling update().
		"""
		team_id = det.get("team_id")
		if team_id is None:
			return (None, 0.0)
		try:
			conf = float(det.get("team_conf", 0.0))
		except Exception:
			conf = 0.0
		if conf <= 0.0:
			return (None, 0.0)
		return (str(team_id), conf)
	
	def _update_team_state(self, tr: Track, det: Dict, frame_idx: int) -> None:
		"""
		Sticky team assignment with hysteresis:
		- Accumulate scores per team_id over time.
		- Lock when best >= team_lock_thresh and best/second_best >= team_ratio_thresh.
		- After lock, only switch if a new team beats locked by team_switch_margin
		  for several consecutive frames (never un-label lightly).
		"""
		team_id, conf = self._extract_team(det)
		if team_id is None or conf <= 0.0:
			tr.last_seen_frame = frame_idx
			return
		
		scores = tr.team_scores
		scores[team_id] = scores.get(team_id, 0.0) + conf
		
		# Evaluate best and second-best
		best_team = None
		best_score = 0.0
		second_score = 0.0
		for t, s in scores.items():
			if s > best_score:
				second_score = best_score
				best_score = s
				best_team = t
			elif s > second_score:
				second_score = s
		
		if tr.locked_team is None:
			if best_team is not None and best_score >= self.team_lock_thresh:
				if second_score <= 0.0 or best_score / max(second_score, 1e-6) >= self.team_ratio_thresh:
					tr.locked_team = best_team
					tr.team_locked_at_frame = frame_idx
					tr.pending_switch_team = None
					tr.pending_switch_frames = 0
		else:
			locked = tr.locked_team
			locked_score = scores.get(locked, 0.0)
			# If best team agrees with locked, reset pending switch
			if best_team is None or best_team == locked:
				tr.pending_switch_team = None
				tr.pending_switch_frames = 0
			else:
				# Candidate wants to switch away from locked; require sustained evidence
				if tr.pending_switch_team == best_team:
					tr.pending_switch_frames += 1
				else:
					tr.pending_switch_team = best_team
					tr.pending_switch_frames = 1
				
				if (
					tr.pending_switch_frames >= self.team_pending_frames
					and best_score >= locked_score + self.team_switch_margin
				):
					tr.locked_team = best_team
					tr.team_locked_at_frame = frame_idx
					tr.pending_switch_team = None
					tr.pending_switch_frames = 0
		
		tr.last_seen_frame = frame_idx
	
	def _update_embedding(self, tr: Track, det: Dict, alpha: float = 0.2) -> None:
		"""
		Optional ReID appearance update. If det['embedding'] is provided (1D array-like),
		keep an exponential moving average per track.
		"""
		emb = det.get("embedding")
		if emb is None:
			return
		try:
			emb_arr = np.asarray(emb, dtype=np.float32).reshape(-1)
		except Exception:
			return
		if tr.embedding is None:
			tr.embedding = emb_arr
		else:
			tr.embedding = (1.0 - alpha) * tr.embedding + alpha * emb_arr
	
	def _cosine_sim(self, a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
		if a is None or b is None:
			return 0.0
		na = float(np.linalg.norm(a))
		nb = float(np.linalg.norm(b))
		if na <= 0.0 or nb <= 0.0:
			return 0.0
		return float(np.dot(a, b) / (na * nb))
	
	def update(self, detections: List[Dict], frame_idx: Optional[int] = None) -> List[Track]:
		"""
		Update the tracker with detections from the current frame.

		Parameters
		----------
		detections : list of dict
		    Each dict follows this schema (extra keys are silently ignored):

		    Required
		    --------
		    "xyxy"     : [x1, y1, x2, y2]   int pixels
		    "conf"     : float               YOLO detection confidence [0, 1]
		    "cls_name" : str                 "robot" | "FUEL"

		    Optional (for sticky team assignment + ReID)
		    -----------------------------------------------
		    "team_id"   : str | None   Team number string, e.g. "6328".
		                               Populated by ocr_stub.read_team_from_crop().
		    "team_conf" : float        OCR confidence [0, 1].  0 is ignored.
		    "embedding" : list | None  1-D ReID appearance vector.
		                               Populated by ocr_stub.embed_crop().

		frame_idx : int | None
		    Explicit frame index; if None the internal counter is incremented.

		Returns
		-------
		List[Track]  Active, confirmed tracks (hits >= min_hits).
		"""
		# Advance internal frame counter (or use explicit index)
		if frame_idx is None:
			self._frame_idx += 1
		else:
			self._frame_idx = int(frame_idx)
		cur_frame = self._frame_idx
		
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
			best_score = -1e9
			best_iou = 0.0
			best_tr_id: Optional[int] = None
			dxy = tuple(map(int, det["xyxy"]))  # type: ignore
			
			for tr_id, tr in self.tracks.items():
				if tr_id in assigned_tr_ids:
					continue
				iou = iou_xyxy(tr.xyxy, dxy)  # type: ignore
				score = iou
				
				# Team consistency bonus / penalty
				d_team, _ = self._extract_team(det)
				if tr.locked_team is not None and d_team is not None:
					if d_team == tr.locked_team:
						score += self.team_match_bonus
					else:
						score -= self.team_mismatch_penalty
				
				# Optional appearance similarity
				emb = det.get("embedding")
				if emb is not None and self.reid_weight != 0.0:
					try:
						emb_arr = np.asarray(emb, dtype=np.float32).reshape(-1)
					except Exception:
						emb_arr = None
					if emb_arr is not None:
						score += self.reid_weight * self._cosine_sim(tr.embedding, emb_arr)
				
				if score > best_score:
					best_score = score
					best_iou = iou
					best_tr_id = tr_id
			
			if (
				best_tr_id is not None
				and best_iou >= self.iou_thresh
				and best_score >= self.match_thresh
			):
				# Update existing track
				tr = self.tracks[best_tr_id]
				self._update_track_velocity(tr, dxy)  # type: ignore
				tr.xyxy = dxy  # type: ignore
				tr.conf = float(det.get("conf", tr.conf))
				tr.cls_name = str(det.get("cls_name", tr.cls_name))
				tr.time_since_update = 0
				tr.hits += 1
				tr.history.append(dxy)  # type: ignore
				self._update_team_state(tr, det, cur_frame)
				self._update_embedding(tr, det)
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
					
					# Team consistency bonus / penalty
					d_team, _ = self._extract_team(det)
					if ltr.locked_team is not None and d_team is not None:
						if d_team == ltr.locked_team:
							score += self.team_match_bonus
						else:
							score -= self.team_mismatch_penalty
					
					# Optional appearance similarity
					emb = det.get("embedding")
					if emb is not None and self.reid_weight != 0.0:
						try:
							emb_arr = np.asarray(emb, dtype=np.float32).reshape(-1)
						except Exception:
							emb_arr = None
						if emb_arr is not None:
							score += self.reid_weight * self._cosine_sim(ltr.embedding, emb_arr)
					
					if score > best_score:
						best_score = score
						best_lost_id = lost_id

			if best_lost_id is not None and best_score >= self.match_thresh:
				# resurrect lost track with same ID
				tr = self.lost.pop(best_lost_id)
				self._update_track_velocity(tr, dxy)  # type: ignore
				tr.xyxy = dxy  # type: ignore
				tr.conf = float(det.get("conf", tr.conf))
				tr.cls_name = str(det.get("cls_name", tr.cls_name))
				tr.time_since_update = 0
				tr.lost_frames = 0
				tr.hits += 1
				tr.history.append(dxy)  # type: ignore
				self._update_team_state(tr, det, cur_frame)
				self._update_embedding(tr, det)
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
			
			new_tr = Track(
				id=tr_id,
				xyxy=dxy,  # type: ignore
				conf=float(det.get("conf", 0.0)),
				cls_name=str(det.get("cls_name", "")),
				time_since_update=0,
				age=1,
				history=[dxy],  # type: ignore
				kalman=kalman,
			)
			new_tr.hits = 1
			self._update_team_state(new_tr, det, cur_frame)
			self._update_embedding(new_tr, det)
			self.tracks[tr_id] = new_tr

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

		# Return active, sufficiently confirmed tracks
		return [tr for tr in self.tracks.values() if tr.hits >= self.min_hits]


# ============================================================================
# CLI Interface
# ============================================================================

def main():
	import argparse
	import json
	from pathlib import Path

	parser = argparse.ArgumentParser(description="Run ByteTrack on detection JSONL")
	parser.add_argument("--detections", required=True, help="Path to detection JSONL file")
	parser.add_argument("--out", required=True, help="Path to output tracks JSONL file")
	parser.add_argument("--iou_thresh", type=float, default=0.2,
	                    help="IOU match threshold (default 0.2; robots partially occlude so keep low)")
	parser.add_argument("--max_age", type=int, default=90,
	                    help="Frames before active track moves to lost pool (default 90 = 3s @30fps)")
	parser.add_argument("--persist_age", type=int, default=200,
	                    help="Frames to keep a lost track alive for re-attachment (default 200 = ~6.5s @30fps)")
	parser.add_argument("--min_conf", type=float, default=0.2, help="Minimum detection confidence")
	parser.add_argument("--min_hits", type=int, default=3,
	                    help="Consecutive hits before a track is emitted (default 3; reduces ghost IDs)")
	parser.add_argument("--match_thresh", type=float, default=0.0,
	                    help="Minimum combined association score to accept a match")
	args = parser.parse_args()

	# Create output directory if needed
	out_path = Path(args.out)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	# Create separate trackers; CLI flags override individual params.
	# Robot tracker uses conservative FRC defaults; fuel uses its own CLASS_PARAMS.
	robot_tracker = Tracker.for_class(
		"robot", min_conf=args.min_conf,
		iou_thresh=args.iou_thresh,
		max_age=args.max_age,
		persist_age=args.persist_age,
		min_hits=max(1, args.min_hits),
		match_thresh=args.match_thresh,
	)
	# Fuel tracker always uses its own optimised defaults; only min_conf overridden.
	fuel_tracker = Tracker.for_class("fuel", min_conf=args.min_conf)

	# Process detections
	with open(args.detections, 'r', encoding='utf-8') as f_in:
		with open(args.out, 'w', encoding='utf-8') as f_out:
			frame_count = 0
			for line in f_in:
				frame_data = json.loads(line)
				frame_num = frame_data["frame_num"]
				frame_count += 1
				if frame_count % 200 == 0:
					print(f"  Tracking frame {frame_count}...", flush=True)
				timestamp = frame_data["timestamp"]
				detections = frame_data["detections"]

				# Separate detections by class.
				robot_dets = []
				fuel_dets = []
				for det in detections:
					det_input = {
						"xyxy": det.get("xyxy") or det["bbox"],
						"conf": det["confidence"],
						"cls_name": det["class_name"],
						"team_id":   det.get("team_id"),
						"team_conf": float(det.get("team_conf") or 0.0),
						"embedding": det.get("embedding"),
					}
					if det["class_name"] == "robot":
						robot_dets.append(det_input)
					else:
						fuel_dets.append(det_input)

				# Track each class once per frame with all detections
				robot_tracks = robot_tracker.update(robot_dets)
				fuel_tracks = fuel_tracker.update(fuel_dets)
				tracks = robot_tracks + fuel_tracks

				# Write one line per frame (full track list)
				tracks_output = []
				for tr in tracks:
					entry: dict = {
						"id": tr.id,
						"class_name": tr.cls_name,
						"confidence": tr.conf,
						"xyxy": list(tr.xyxy),
						"center": [int((tr.xyxy[0] + tr.xyxy[2]) / 2), int((tr.xyxy[1] + tr.xyxy[3]) / 2)],
						"hits": tr.hits,
					}
					if tr.locked_team is not None:
						entry["locked_team"] = tr.locked_team
					tracks_output.append(entry)
				output_line = {
					"frame": frame_num,
					"timestamp": timestamp,
					"tracks": tracks_output,
				}
				f_out.write(json.dumps(output_line) + "\n")

	print(f"Tracks saved to: {args.out}")


if __name__ == "__main__":
	main()
