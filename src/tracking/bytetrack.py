from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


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


class Tracker:
	"""
	Minimal IOU-based tracker (ByteTrack-like assignment baseline).
	"""
	def __init__(self, iou_thresh: float = 0.3, max_age: int = 30, min_conf: float = 0.2, persist_age: int = 90, reattach_iou: float = 0.2, reattach_radius_px: int = 150):
		self.iou_thresh = iou_thresh
		self.max_age = max_age
		self.min_conf = min_conf
		self.persist_age = persist_age  # keep lost IDs for reattachment
		self.reattach_iou = reattach_iou
		self.reattach_radius_px = reattach_radius_px
		self.tracks: Dict[int, Track] = {}
		self.lost: Dict[int, Track] = {}
		self._next_id = 1

	def update(self, detections: List[Dict]) -> List[Track]:
		"""
		detections: list of {xyxy:[x1,y1,x2,y2], conf:float, cls_name:str}
		Returns active tracks after assignment.
		"""
		dets = [d for d in detections if d.get("conf", 0.0) >= self.min_conf]

		# Mark all tracks as not updated
		for tr in self.tracks.values():
			tr.time_since_update += 1
			tr.age += 1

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
				tr.xyxy = dxy  # type: ignore
				tr.conf = float(det.get("conf", tr.conf))
				tr.cls_name = str(det.get("cls_name", tr.cls_name))
				tr.time_since_update = 0
				tr.history.append(dxy)  # type: ignore
				assigned_tr_ids.add(best_tr_id)
				used_det_idx.add(det_idx)

		# Try to reattach unmatched detections to LOST tracks (ID persistence through occlusions)
		def center(xyxy: Tuple[int, int, int, int]) -> Tuple[float, float]:
			x1, y1, x2, y2 = xyxy
			return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

		for det_idx, det in enumerate(dets):
			if det_idx in used_det_idx:
				continue
			dxy = tuple(map(int, det["xyxy"]))  # type: ignore
			dc = center(dxy)
			best_score = -1.0
			best_lost_id: Optional[int] = None

			for lost_id, ltr in self.lost.items():
				# skip long-gone
				if ltr.lost_frames > self.persist_age:
					continue
				iou = iou_xyxy(ltr.xyxy, dxy)  # type: ignore
				lc = center(ltr.xyxy)
				dr = ((dc[0] - lc[0]) ** 2 + (dc[1] - lc[1]) ** 2) ** 0.5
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
			self.tracks[tr_id] = Track(
				id=tr_id,
				xyxy=dxy,  # type: ignore
				conf=float(det.get("conf", 0.0)),
				cls_name=str(det.get("cls_name", "")),
				time_since_update=0,
				age=1,
				history=[dxy],  # type: ignore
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

