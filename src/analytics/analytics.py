"""
Advanced FRC Match Analytics Module

Consumes per-frame robot and fuel detections to generate comprehensive
performance metrics beyond basic scoring.

Key Features:
- Fuel scoring event detection (entry into hub ROI)
- Intelligent robot attribution with confidence scoring
- Per-robot metrics: accuracy, scoring rate, burst detection, distances
- Zone analysis: time-in-zones, congestion, reliability
- Attribution confidence based on distance, motion vectors, and context

Author: Sophie's FRC Scorekeeper Pipeline
"""

from __future__ import annotations
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class Detection:
    """Single object detection."""
    track_id: Optional[int]
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    conf: float
    frame: int
    timestamp: float
    
    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


@dataclass
class ScoringEvent:
    """A fuel scoring event with robot attribution."""
    frame: int
    timestamp: float
    fuel_track_id: Optional[int]
    fuel_center: Tuple[float, float]
    fuel_conf: float
    
    robot_track_id: Optional[int]
    robot_center: Optional[Tuple[float, float]]
    attribution_confidence: float
    robot_to_hub_distance: float
    
    congestion_count: int
    shooter_cone_angle: Optional[float]


@dataclass
class RobotMetrics:
    """Per-robot analytics."""
    track_id: int
    
    # Scoring
    fuels_made: int = 0
    shots_attempted: int = 0
    shooting_accuracy: float = 0.0
    
    # Timing
    time_to_first_score: Optional[float] = None
    scoring_times: List[float] = field(default_factory=list)
    scoring_rate_per_10s: float = 0.0
    burst_stats: Dict[str, Any] = field(default_factory=dict)
    
    # Shot quality
    shot_distances: List[float] = field(default_factory=list)
    distance_stats: Dict[str, float] = field(default_factory=dict)
    congestion_at_shots: List[int] = field(default_factory=list)
    avg_congestion: float = 0.0
    
    # Reliability
    fuel_confidences: List[float] = field(default_factory=list)
    median_fuel_conf: float = 0.0
    low_conf_events: int = 0
    
    # Positioning
    time_in_zones: Dict[str, float] = field(default_factory=dict)
    frames_tracked: int = 0
    

# ============================================================================
# Geometry Utilities
# ============================================================================

def point_in_polygon(pt: Tuple[float, float], polygon: List[Tuple[float, float]]) -> bool:
    """Ray-casting algorithm for point-in-polygon test."""
    x, y = pt
    inside = False
    
    if len(polygon) < 3:
        return False
    
    x0, y0 = polygon[-1]
    for x1, y1 in polygon:
        if ((y1 > y) != (y0 > y)) and (x < (x0 - x1) * (y - y1) / (y0 - y1 + 1e-12) + x1):
            inside = not inside
        x0, y0 = x1, y1
    
    return inside


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance between two points."""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def bbox_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Get center of bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def iou(bbox1: Tuple[float, float, float, float], 
        bbox2: Tuple[float, float, float, float]) -> float:
    """Compute IoU between two bboxes."""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    ix1 = max(x1_1, x1_2)
    iy1 = max(y1_1, y1_2)
    ix2 = min(x2_1, x2_2)
    iy2 = min(y2_1, y2_2)
    
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - inter
    
    return inter / union if union > 0 else 0.0


def compute_velocity(positions: List[Tuple[float, float]], 
                     time_window: int = 5) -> Tuple[float, float]:
    """
    Compute velocity vector from recent positions.
    Returns (vx, vy) in pixels per frame.
    """
    if len(positions) < 2:
        return (0.0, 0.0)
    
    recent = positions[-min(time_window, len(positions)):]
    if len(recent) < 2:
        return (0.0, 0.0)
    
    vx = (recent[-1][0] - recent[0][0]) / len(recent)
    vy = (recent[-1][1] - recent[0][1]) / len(recent)
    
    return (vx, vy)


def angle_between_vectors(v1: Tuple[float, float], 
                          v2: Tuple[float, float]) -> float:
    """
    Compute angle in degrees between two vectors.
    Returns 0-180 degrees.
    """
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
    
    if mag1 < 1e-6 or mag2 < 1e-6:
        return 0.0
    
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cos_angle = dot / (mag1 * mag2)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    
    return math.degrees(math.acos(cos_angle))


# ============================================================================
# Simple Fuel Tracker (if track IDs not provided)
# ============================================================================

class SimpleFuelTracker:
    """
    Lightweight tracker for fuel balls when track IDs aren't provided.
    Uses centroid + IoU matching.
    """
    
    def __init__(self, iou_thresh: float = 0.3, max_age: int = 30):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.tracks: Dict[int, Dict] = {}
        self.next_id = 1
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections.
        Returns detections with assigned track_id.
        """
        # Age existing tracks
        for tid in list(self.tracks.keys()):
            self.tracks[tid]['age'] += 1
            if self.tracks[tid]['age'] > self.max_age:
                del self.tracks[tid]
        
        # Match detections to tracks
        matched = set()
        for det in detections:
            best_iou = 0
            best_tid = None
            
            for tid, track in self.tracks.items():
                overlap = iou(det['bbox'], track['bbox'])
                if overlap > best_iou and overlap >= self.iou_thresh:
                    best_iou = overlap
                    best_tid = tid
            
            if best_tid is not None:
                det['track_id'] = best_tid
                self.tracks[best_tid]['bbox'] = det['bbox']
                self.tracks[best_tid]['age'] = 0
                matched.add(best_tid)
            else:
                # New track
                det['track_id'] = self.next_id
                self.tracks[self.next_id] = {
                    'bbox': det['bbox'],
                    'age': 0
                }
                self.next_id += 1
        
        return detections


# ============================================================================
# Core Analytics Engine
# ============================================================================

class MatchAnalyzer:
    """
    Main analytics engine for FRC match analysis.
    """
    
    def __init__(
        self,
        fps: float,
        hub_roi: List[Tuple[float, float]],
        zones: Optional[Dict[str, List[Tuple[float, float]]]] = None,
        max_shooter_dist_px: float = 500.0,
        shooter_cone_degrees: float = 90.0,
        possession_radius_px: float = 80.0,
        shot_proximity_px: float = 120.0,
        shot_toward_hub_frames: int = 3,
        burst_window_seconds: float = 5.0,
        burst_threshold: int = 3,
        low_conf_threshold: float = 0.4,
    ):
        """
        Initialize match analyzer.
        
        Args:
            fps: Video frame rate
            hub_roi: Polygon defining the scoring zone [(x, y), ...]
            zones: Optional dict of named zones for positioning analysis
            max_shooter_dist_px: Max distance for robot attribution
            shooter_cone_degrees: Angular cone for shooter direction
            possession_radius_px: Distance to consider fuel "held" by robot
            shot_proximity_px: Distance to detect shot attempts
            shot_toward_hub_frames: Min frames moving toward hub for attempt
            burst_window_seconds: Time window for burst detection
            burst_threshold: Min shots in window to count as burst
            low_conf_threshold: Threshold for low-confidence flagging
        """
        self.fps = fps
        self.hub_roi = hub_roi
        self.zones = zones or {}
        self.max_shooter_dist = max_shooter_dist_px
        self.shooter_cone = shooter_cone_degrees
        self.possession_radius = possession_radius_px
        self.shot_proximity = shot_proximity_px
        self.shot_toward_hub_frames = shot_toward_hub_frames
        self.burst_window_s = burst_window_seconds
        self.burst_threshold = burst_threshold
        self.low_conf_thresh = low_conf_threshold
        
        # Compute hub center
        if len(hub_roi) > 0:
            xs = [p[0] for p in hub_roi]
            ys = [p[1] for p in hub_roi]
            self.hub_center = (sum(xs) / len(xs), sum(ys) / len(ys))
        else:
            self.hub_center = (0, 0)
        
        # State tracking
        self.fuel_tracker = SimpleFuelTracker()
        self.scored_fuel_ids: set[int] = set()
        self.scoring_events: List[ScoringEvent] = []
        
        # Robot tracking
        self.robot_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        self.robot_first_seen: Dict[int, float] = {}
        self.robot_zone_times: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        # Fuel tracking for shot detection
        self.fuel_first_positions: Dict[int, Tuple[Tuple[float, float], int]] = {}
        self.fuel_trajectories: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        self.fuel_last_in_hub: Dict[int, bool] = {}
        self.detected_shots: Dict[int, set[int]] = defaultdict(set)  # robot_id -> fuel_ids
        
        # Match-level stats
        self.total_frames = 0
        self.pileup_frames = 0
    
    def process_frame(
        self,
        frame_idx: int,
        timestamp: float,
        robots: List[Dict],
        fuels: List[Dict]
    ) -> None:
        """
        Process a single frame of detections.
        
        Args:
            frame_idx: Frame number
            timestamp: Timestamp in seconds
            robots: List of robot detections [{track_id, bbox, conf}, ...]
            fuels: List of fuel detections [{track_id?, bbox, conf}, ...]
        """
        self.total_frames += 1
        
        # Ensure fuel tracks
        for fuel in fuels:
            if fuel.get('track_id') is None:
                fuel['track_id'] = -1
        
        if any(f.get('track_id') == -1 for f in fuels):
            fuels = self.fuel_tracker.update(fuels)
        
        # Track robot positions
        for robot in robots:
            tid = robot['track_id']
            center = bbox_center(tuple(robot['bbox']))
            self.robot_positions[tid].append(center)
            
            if tid not in self.robot_first_seen:
                self.robot_first_seen[tid] = timestamp
            
            # Zone analysis
            for zone_name, zone_poly in self.zones.items():
                if point_in_polygon(center, zone_poly):
                    self.robot_zone_times[tid][zone_name] += 1
        
        # Track fuel trajectories
        for fuel in fuels:
            fid = fuel['track_id']
            center = bbox_center(tuple(fuel['bbox']))
            self.fuel_trajectories[fid].append(center)
            
            # Track first position for shot attempt detection
            if fid not in self.fuel_first_positions:
                self.fuel_first_positions[fid] = (center, frame_idx)
        
        # Detect scoring events
        self._detect_scoring_events(frame_idx, timestamp, robots, fuels)
        
        # Detect shot attempts
        self._detect_shot_attempts(frame_idx, timestamp, robots, fuels)
        
        # Detect pileups
        fuels_in_hub = sum(1 for f in fuels if self._is_in_hub(bbox_center(tuple(f['bbox']))))
        if fuels_in_hub >= 5:
            self.pileup_frames += 1
    
    def _is_in_hub(self, point: Tuple[float, float]) -> bool:
        """Check if point is inside hub ROI."""
        return point_in_polygon(point, self.hub_roi)
    
    def _detect_scoring_events(
        self,
        frame_idx: int,
        timestamp: float,
        robots: List[Dict],
        fuels: List[Dict]
    ) -> None:
        """Detect fuel scoring events (entry into hub)."""
        for fuel in fuels:
            fid = fuel['track_id']
            center = bbox_center(tuple(fuel['bbox']))
            in_hub_now = self._is_in_hub(center)
            was_in_hub = self.fuel_last_in_hub.get(fid, False)
            
            # Trigger: transition from outside -> inside hub
            if in_hub_now and not was_in_hub and fid not in self.scored_fuel_ids:
                # This is a scoring event!
                self.scored_fuel_ids.add(fid)
                
                # Attribute to robot
                robot_id, robot_center, attr_conf, dist = self._attribute_to_robot(
                    center, frame_idx, robots
                )
                
                # Count congestion
                congestion = sum(
                    1 for r in robots 
                    if distance(bbox_center(tuple(r['bbox'])), self.hub_center) <= 300
                )
                
                # Compute shooter angle if we have robot motion
                angle = None
                if robot_id and robot_id in self.robot_positions:
                    vx, vy = compute_velocity(self.robot_positions[robot_id])
                    if abs(vx) + abs(vy) > 1e-6:
                        to_hub = (self.hub_center[0] - (robot_center[0] if robot_center else 0),
                                  self.hub_center[1] - (robot_center[1] if robot_center else 0))
                        angle = angle_between_vectors((vx, vy), to_hub)
                
                event = ScoringEvent(
                    frame=frame_idx,
                    timestamp=timestamp,
                    fuel_track_id=fid,
                    fuel_center=center,
                    fuel_conf=fuel['conf'],
                    robot_track_id=robot_id,
                    robot_center=robot_center,
                    attribution_confidence=attr_conf,
                    robot_to_hub_distance=dist,
                    congestion_count=congestion,
                    shooter_cone_angle=angle
                )
                
                self.scoring_events.append(event)
            
            self.fuel_last_in_hub[fid] = in_hub_now
    
    def _attribute_to_robot(
        self,
        fuel_center: Tuple[float, float],
        frame_idx: int,
        robots: List[Dict]
    ) -> Tuple[Optional[int], Optional[Tuple[float, float]], float, float]:
        """
        Attribute scored fuel to most likely robot.
        
        Returns:
            (robot_track_id, robot_center, attribution_confidence, distance)
        """
        if not robots:
            return (None, None, 0.0, float('inf'))
        
        # Find closest robot within max distance
        candidates = []
        for robot in robots:
            rcenter = bbox_center(tuple(robot['bbox']))
            dist_to_hub = distance(rcenter, self.hub_center)
            
            if dist_to_hub <= self.max_shooter_dist:
                candidates.append({
                    'id': robot['track_id'],
                    'center': rcenter,
                    'dist': dist_to_hub,
                    'conf': robot['conf']
                })
        
        if not candidates:
            return (None, None, 0.0, float('inf'))
        
        # Sort by distance
        candidates.sort(key=lambda c: c['dist'])
        best = candidates[0]
        
        # Compute attribution confidence
        # Factors: distance margin, shooter cone alignment, robot confidence
        base_conf = 0.5
        
        # Distance margin bonus (0-0.3)
        if len(candidates) > 1:
            margin = candidates[1]['dist'] - best['dist']
            margin_bonus = min(0.3, margin / 200.0)
            base_conf += margin_bonus
        else:
            base_conf += 0.3
        
        # Shooter cone alignment (0-0.2)
        robot_id = best['id']
        if robot_id in self.robot_positions and len(self.robot_positions[robot_id]) >= 3:
            vx, vy = compute_velocity(self.robot_positions[robot_id])
            if abs(vx) + abs(vy) > 1e-6:
                to_fuel = (fuel_center[0] - best['center'][0], 
                           fuel_center[1] - best['center'][1])
                angle = angle_between_vectors((vx, vy), to_fuel)
                
                if angle <= self.shooter_cone / 2:
                    alignment_bonus = 0.2 * (1.0 - angle / (self.shooter_cone / 2))
                    base_conf += alignment_bonus
        
        return (best['id'], best['center'], min(1.0, base_conf), best['dist'])
    
    def _detect_shot_attempts(
        self,
        frame_idx: int,
        timestamp: float,
        robots: List[Dict],
        fuels: List[Dict]
    ) -> None:
        """
        Detect shot attempts: fuel appears near robot and moves toward hub.
        """
        for fuel in fuels:
            fid = fuel['track_id']
            
            # Check if this is a new fuel (first appearance near a robot)
            if fid in self.fuel_first_positions:
                first_pos, first_frame = self.fuel_first_positions[fid]
                
                # Has enough trajectory?
                if len(self.fuel_trajectories[fid]) >= self.shot_toward_hub_frames:
                    # Check if moving toward hub
                    traj = self.fuel_trajectories[fid]
                    if len(traj) >= 2:
                        start_dist = distance(traj[0], self.hub_center)
                        recent_dist = distance(traj[-1], self.hub_center)
                        
                        # Moving closer to hub?
                        if recent_dist < start_dist - 20:  # 20px threshold
                            # Find which robot was nearby at first appearance
                            for robot in robots:
                                rcenter = bbox_center(tuple(robot['bbox']))
                                dist_to_first = distance(rcenter, first_pos)
                                
                                if dist_to_first <= self.shot_proximity:
                                    rid = robot['track_id']
                                    if fid not in self.detected_shots[rid]:
                                        self.detected_shots[rid].add(fid)
    
    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute final metrics for all robots.
        
        Returns:
            Dictionary with match_summary and per_robot sections
        """
        robot_metrics: Dict[int, RobotMetrics] = {}
        
        # Initialize metrics for all robots seen
        all_robot_ids = set(self.robot_first_seen.keys())
        for event in self.scoring_events:
            if event.robot_track_id:
                all_robot_ids.add(event.robot_track_id)
        
        for rid in all_robot_ids:
            robot_metrics[rid] = RobotMetrics(track_id=rid)
        
        # Process scoring events
        for event in self.scoring_events:
            if event.robot_track_id and event.robot_track_id in robot_metrics:
                rm = robot_metrics[event.robot_track_id]
                rm.fuels_made += 1
                rm.scoring_times.append(event.timestamp)
                rm.shot_distances.append(event.robot_to_hub_distance)
                rm.congestion_at_shots.append(event.congestion_count)
                rm.fuel_confidences.append(event.fuel_conf)
                
                if rm.time_to_first_score is None:
                    match_start = self.robot_first_seen.get(event.robot_track_id, 0)
                    rm.time_to_first_score = event.timestamp - match_start
                
                if event.fuel_conf < self.low_conf_thresh:
                    rm.low_conf_events += 1
        
        # Add shot attempts
        for rid, fuel_ids in self.detected_shots.items():
            if rid in robot_metrics:
                robot_metrics[rid].shots_attempted = len(fuel_ids)
        
        # Compute derived stats
        for rid, rm in robot_metrics.items():
            # Accuracy
            if rm.shots_attempted > 0:
                rm.shooting_accuracy = rm.fuels_made / rm.shots_attempted
            elif rm.fuels_made > 0:
                rm.shooting_accuracy = 1.0
            
            # Scoring rate
            if rm.scoring_times:
                duration = rm.scoring_times[-1] - (rm.scoring_times[0] if rm.scoring_times else 0)
                if duration > 0:
                    rm.scoring_rate_per_10s = (rm.fuels_made / duration) * 10.0
                else:
                    rm.scoring_rate_per_10s = 0.0
                
                # Burst detection
                bursts = self._detect_bursts(rm.scoring_times)
                rm.burst_stats = {
                    'num_bursts': len(bursts),
                    'max_burst_size': max([b['count'] for b in bursts], default=0),
                    'bursts': bursts
                }
            
            # Distance stats
            if rm.shot_distances:
                rm.distance_stats = {
                    'mean': float(np.mean(rm.shot_distances)),
                    'median': float(np.median(rm.shot_distances)),
                    'min': float(np.min(rm.shot_distances)),
                    'max': float(np.max(rm.shot_distances))
                }
            
            # Congestion
            if rm.congestion_at_shots:
                rm.avg_congestion = float(np.mean(rm.congestion_at_shots))
            
            # Reliability
            if rm.fuel_confidences:
                rm.median_fuel_conf = float(np.median(rm.fuel_confidences))
            
            # Zone times (convert frames to seconds)
            rm.time_in_zones = {
                zone: frames / self.fps 
                for zone, frames in self.robot_zone_times[rid].items()
            }
            
            rm.frames_tracked = len(self.robot_positions[rid])
        
        # Build summary
        summary = {
            'match_summary': {
                'total_frames': self.total_frames,
                'duration_seconds': self.total_frames / self.fps,
                'total_scoring_events': len(self.scoring_events),
                'unique_robots': len(all_robot_ids),
                'pileup_frames': self.pileup_frames,
                'pileup_percentage': (self.pileup_frames / self.total_frames * 100) if self.total_frames > 0 else 0,
                'fps': self.fps
            },
            'robots': {
                rid: self._metrics_to_dict(rm) 
                for rid, rm in robot_metrics.items()
            }
        }
        
        return summary
    
    def _detect_bursts(self, scoring_times: List[float]) -> List[Dict]:
        """Detect scoring bursts."""
        bursts = []
        
        for i in range(len(scoring_times)):
            window_end = scoring_times[i] + self.burst_window_s
            count = 1
            
            for j in range(i + 1, len(scoring_times)):
                if scoring_times[j] <= window_end:
                    count += 1
                else:
                    break
            
            if count >= self.burst_threshold:
                bursts.append({
                    'start_time': scoring_times[i],
                    'end_time': scoring_times[i + count - 1],
                    'count': count,
                    'duration': scoring_times[i + count - 1] - scoring_times[i]
                })
        
        # Merge overlapping bursts
        if not bursts:
            return []
        
        merged = [bursts[0]]
        for burst in bursts[1:]:
            if burst['start_time'] <= merged[-1]['end_time']:
                merged[-1]['end_time'] = max(merged[-1]['end_time'], burst['end_time'])
                merged[-1]['count'] = max(merged[-1]['count'], burst['count'])
            else:
                merged.append(burst)
        
        return merged
    
    def _metrics_to_dict(self, rm: RobotMetrics) -> Dict:
        """Convert RobotMetrics to dictionary."""
        return {
            'track_id': rm.track_id,
            'fuels_made': rm.fuels_made,
            'shots_attempted': rm.shots_attempted,
            'shooting_accuracy': round(rm.shooting_accuracy, 3),
            'scoring_rate_per_10s': round(rm.scoring_rate_per_10s, 2),
            'time_to_first_score': round(rm.time_to_first_score, 2) if rm.time_to_first_score else None,
            'distance_stats': rm.distance_stats,
            'avg_congestion': round(rm.avg_congestion, 2),
            'median_fuel_conf': round(rm.median_fuel_conf, 3),
            'low_conf_events': rm.low_conf_events,
            'burst_stats': rm.burst_stats,
            'time_in_zones': {k: round(v, 2) for k, v in rm.time_in_zones.items()},
            'frames_tracked': rm.frames_tracked
        }
    
    def get_events_table(self) -> List[Dict]:
        """Get all scoring events as a list for CSV export."""
        return [
            {
                'frame': e.frame,
                'timestamp': round(e.timestamp, 2),
                'fuel_track_id': e.fuel_track_id,
                'fuel_conf': round(e.fuel_conf, 3),
                'robot_track_id': e.robot_track_id,
                'attribution_confidence': round(e.attribution_confidence, 3),
                'robot_to_hub_distance': round(e.robot_to_hub_distance, 1),
                'congestion_count': e.congestion_count,
                'shooter_angle': round(e.shooter_cone_angle, 1) if e.shooter_cone_angle else None
            }
            for e in self.scoring_events
        ]


# ============================================================================
# High-Level API
# ============================================================================

def compute_match_analytics(
    robots_per_frame: List[List[Dict]],
    fuels_per_frame: List[List[Dict]],
    fps: float,
    hub_roi: List[Tuple[float, float]],
    zones: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    timestamps: Optional[List[float]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Compute comprehensive match analytics.
    
    Args:
        robots_per_frame: List of robot detections per frame
                          Each detection: {track_id, bbox, conf}
        fuels_per_frame: List of fuel detections per frame
                         Each detection: {track_id?, bbox, conf}
        fps: Video frame rate
        hub_roi: Polygon defining scoring zone [(x, y), ...]
        zones: Optional named zones for positioning analysis
        timestamps: Optional list of timestamps (generated if not provided)
        **kwargs: Additional parameters for MatchAnalyzer
    
    Returns:
        Dictionary with match_summary and per-robot analytics
    
    Example:
        >>> hub = [(800, 300), (1100, 300), (1100, 600), (800, 600)]
        >>> zones = {
        ...     'near_hub': [(700, 200), (1200, 200), (1200, 700), (700, 700)],
        ...     'midfield': [(400, 200), (1500, 200), (1500, 700), (400, 700)]
        ... }
        >>> 
        >>> result = compute_match_analytics(
        ...     robots_per_frame=robots,
        ...     fuels_per_frame=fuels,
        ...     fps=30.0,
        ...     hub_roi=hub,
        ...     zones=zones
        ... )
        >>> 
        >>> print(f"Total scoring events: {result['match_summary']['total_scoring_events']}")
        >>> for robot_id, metrics in result['robots'].items():
        ...     print(f"Robot {robot_id}: {metrics['fuels_made']} made, "
        ...           f"{metrics['shooting_accuracy']:.1%} accuracy")
    """
    if timestamps is None:
        timestamps = [i / fps for i in range(len(robots_per_frame))]
    
    analyzer = MatchAnalyzer(fps=fps, hub_roi=hub_roi, zones=zones, **kwargs)
    
    # Process all frames
    for frame_idx, (robots, fuels) in enumerate(zip(robots_per_frame, fuels_per_frame)):
        ts = timestamps[frame_idx] if frame_idx < len(timestamps) else frame_idx / fps
        analyzer.process_frame(frame_idx, ts, robots, fuels)
    
    return analyzer.compute_metrics()


def save_analytics(
    summary: Dict[str, Any],
    events: List[Dict],
    output_dir: Path,
    match_id: str = "match"
) -> None:
    """
    Save analytics to JSON and CSV files.
    
    Args:
        summary: Result from compute_match_analytics()
        events: Result from analyzer.get_events_table()
        output_dir: Directory to save outputs
        match_id: Match identifier for filenames
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON summary
    json_path = output_dir / f"{match_id}_analytics.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"Analytics summary saved to: {json_path}")
    
    # Save CSV events
    csv_path = output_dir / f"{match_id}_scoring_events.csv"
    if events:
        import csv
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=events[0].keys())
            writer.writeheader()
            writer.writerows(events)
        print(f"Scoring events saved to: {csv_path}")


# ============================================================================
# CLI Interface
# ============================================================================

def main():
    """CLI for running analytics on detection/tracking JSONL files."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Compute advanced FRC match analytics from detections/tracks"
    )
    parser.add_argument("--detections", required=True, help="Detection JSONL file")
    parser.add_argument("--tracks", help="Optional tracks JSONL (if separate from detections)")
    parser.add_argument("--hub_roi", required=True, help="Hub ROI as JSON array: [[x,y], [x,y], ...]")
    parser.add_argument("--zones", help="Optional zones JSON file")
    parser.add_argument("--fps", type=float, default=30.0, help="Video frame rate")
    parser.add_argument("--out_dir", default="outputs/analytics", help="Output directory")
    parser.add_argument("--match_id", default="match", help="Match identifier")
    args = parser.parse_args()
    
    # Parse hub ROI
    hub_roi = json.loads(args.hub_roi)
    hub_roi = [(float(x), float(y)) for x, y in hub_roi]
    
    # Parse zones if provided
    zones = None
    if args.zones:
        with open(args.zones, 'r') as f:
            zones_data = json.load(f)
            zones = {
                name: [(float(x), float(y)) for x, y in poly]
                for name, poly in zones_data.items()
            }
    
    # Load data
    print(f"Loading data from {args.detections}...")
    
    robots_per_frame = []
    fuels_per_frame = []
    
    with open(args.detections, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            
            # Handle both detection and track formats
            items = data.get('tracks', data.get('detections', []))
            
            robots = []
            fuels = []
            
            for item in items:
                obj = {
                    'track_id': item.get('track_id', item.get('id')),
                    'bbox': tuple(item.get('bbox', item.get('xyxy', [0, 0, 0, 0]))),
                    'conf': item.get('confidence', item.get('conf', 0.5))
                }
                
                class_name = item.get('class_name', '').lower()
                if 'robot' in class_name:
                    robots.append(obj)
                elif 'fuel' in class_name:
                    fuels.append(obj)
            
            robots_per_frame.append(robots)
            fuels_per_frame.append(fuels)
    
    print(f"Loaded {len(robots_per_frame)} frames")
    print(f"Computing analytics...")
    
    # Compute analytics
    summary = compute_match_analytics(
        robots_per_frame=robots_per_frame,
        fuels_per_frame=fuels_per_frame,
        fps=args.fps,
        hub_roi=hub_roi,
        zones=zones
    )
    
    # Get event table
    analyzer = MatchAnalyzer(fps=args.fps, hub_roi=hub_roi, zones=zones)
    for frame_idx, (robots, fuels) in enumerate(zip(robots_per_frame, fuels_per_frame)):
        analyzer.process_frame(frame_idx, frame_idx / args.fps, robots, fuels)
    events = analyzer.get_events_table()
    
    # Save outputs
    save_analytics(summary, events, Path(args.out_dir), args.match_id)
    
    # Print summary
    print("\n" + "="*70)
    print("MATCH ANALYTICS SUMMARY")
    print("="*70)
    print(f"Duration: {summary['match_summary']['duration_seconds']:.1f}s")
    print(f"Total scoring events: {summary['match_summary']['total_scoring_events']}")
    print(f"Unique robots: {summary['match_summary']['unique_robots']}")
    print(f"\nPer-Robot Performance:")
    print("-" * 70)
    
    for rid, metrics in sorted(summary['robots'].items()):
        if metrics['fuels_made'] > 0:
            print(f"\nRobot {rid}:")
            print(f"  Made: {metrics['fuels_made']} | Attempted: {metrics['shots_attempted']} | "
                  f"Accuracy: {metrics['shooting_accuracy']:.1%}")
            print(f"  Rate: {metrics['scoring_rate_per_10s']:.1f} per 10s | "
                  f"Time to 1st: {metrics['time_to_first_score']}s")
            if metrics['distance_stats']:
                print(f"  Shot distance: {metrics['distance_stats']['mean']:.0f}px avg, "
                      f"{metrics['distance_stats']['min']:.0f}-{metrics['distance_stats']['max']:.0f}px range")
            if metrics['burst_stats']['num_bursts'] > 0:
                print(f"  Bursts: {metrics['burst_stats']['num_bursts']} "
                      f"(max {metrics['burst_stats']['max_burst_size']} in {args.burst_window_seconds}s)")


if __name__ == "__main__":
    main()
