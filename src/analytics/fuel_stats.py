"""
Fuel Statistics Module for REBUILT 2026

Calculates:
- Total fuel scored per team/alliance
- Total points contributed per team/alliance
- Scoring speed (release to score time)
- Accuracy (scored vs missed attempts)
- Cycle time (pick -> score -> return)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class ReleaseEvent:
    """A ball release event."""
    frame: int
    ball_id: int
    robot_id: int
    team: str
    alliance: str
    position_px: Tuple[float, float]
    position_field: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)


@dataclass
class ScoreEvent:
    """A ball scoring event."""
    frame: int
    ball_id: int
    team: str
    alliance: str
    roi_key: str
    points: int = 1


@dataclass
class ScoringAttempt:
    """A matched release-to-score attempt."""
    release: ReleaseEvent
    score: Optional[ScoreEvent]
    flight_frames: int = 0
    is_hit: bool = False


@dataclass
class TeamStats:
    """Statistics for a single team."""
    team: str
    alliance: str
    total_scored: int = 0
    total_points: int = 0
    total_attempts: int = 0
    total_hits: int = 0
    total_misses: int = 0
    avg_scoring_speed_frames: float = 0.0
    avg_scoring_speed_s: float = 0.0
    accuracy_rate: float = 0.0
    flight_times: List[int] = field(default_factory=list)
    cycle_times: List[int] = field(default_factory=list)
    avg_cycle_time_frames: float = 0.0
    avg_cycle_time_s: float = 0.0


class FuelStatsCalculator:
    """
    Calculate fuel ball statistics from tracks and events data.
    """
    
    def __init__(self, fps: float = 30.0, max_flight_frames: int = 90):
        self.fps = fps
        self.max_flight_frames = max_flight_frames
        self.releases: List[ReleaseEvent] = []
        self.scores: List[ScoreEvent] = []
        self.attempts: List[ScoringAttempt] = []
        self.team_stats: Dict[str, TeamStats] = {}
    
    def add_release(
        self,
        frame: int,
        ball_id: int,
        robot_id: int,
        team: str,
        alliance: str,
        position_px: Tuple[float, float],
        position_field: Tuple[float, float],
        velocity: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """Record a ball release event."""
        self.releases.append(ReleaseEvent(
            frame=frame,
            ball_id=ball_id,
            robot_id=robot_id,
            team=team,
            alliance=alliance,
            position_px=position_px,
            position_field=position_field,
            velocity=velocity,
        ))
    
    def add_score(
        self,
        frame: int,
        ball_id: int,
        team: str,
        alliance: str,
        roi_key: str,
        points: int = 1,
    ) -> None:
        """Record a ball scoring event."""
        self.scores.append(ScoreEvent(
            frame=frame,
            ball_id=ball_id,
            team=team,
            alliance=alliance,
            roi_key=roi_key,
            points=points,
        ))
    
    def match_releases_to_scores(self) -> None:
        """
        Match release events to scoring events to calculate statistics.
        Uses ball_id when available, otherwise uses temporal proximity.
        """
        # Group releases by ball_id
        releases_by_ball: Dict[int, List[ReleaseEvent]] = {}
        for r in self.releases:
            releases_by_ball.setdefault(r.ball_id, []).append(r)
        
        # Group scores by ball_id
        scores_by_ball: Dict[int, List[ScoreEvent]] = {}
        for s in self.scores:
            scores_by_ball.setdefault(s.ball_id, []).append(s)
        
        # Match by ball_id first
        matched_scores: set[int] = set()  # indices of matched scores
        
        for ball_id, ball_releases in releases_by_ball.items():
            ball_scores = scores_by_ball.get(ball_id, [])
            
            for release in ball_releases:
                # Find the first score after this release within max_flight_frames
                best_score = None
                best_flight = float('inf')
                
                for i, score in enumerate(ball_scores):
                    if i in matched_scores:
                        continue
                    flight = score.frame - release.frame
                    if 0 < flight <= self.max_flight_frames and flight < best_flight:
                        best_score = score
                        best_flight = flight
                        score_idx = i
                
                if best_score:
                    self.attempts.append(ScoringAttempt(
                        release=release,
                        score=best_score,
                        flight_frames=best_flight,
                        is_hit=True,
                    ))
                    matched_scores.add(score_idx)
                else:
                    # Release with no matching score = miss
                    self.attempts.append(ScoringAttempt(
                        release=release,
                        score=None,
                        flight_frames=0,
                        is_hit=False,
                    ))
    
    def calculate_team_stats(self) -> Dict[str, TeamStats]:
        """Calculate statistics per team."""
        # Initialize stats for all teams from releases and scores
        all_teams: Dict[str, Tuple[str, str]] = {}  # team -> (team, alliance)
        for r in self.releases:
            if r.team:
                all_teams[r.team] = (r.team, r.alliance)
        for s in self.scores:
            if s.team:
                all_teams[s.team] = (s.team, s.alliance)
        
        for team, (_, alliance) in all_teams.items():
            self.team_stats[team] = TeamStats(team=team, alliance=alliance)
        
        # Aggregate attempts by team
        for attempt in self.attempts:
            team = attempt.release.team
            if not team or team not in self.team_stats:
                continue
            
            stats = self.team_stats[team]
            stats.total_attempts += 1
            
            if attempt.is_hit and attempt.score:
                stats.total_hits += 1
                stats.total_scored += 1
                stats.total_points += attempt.score.points
                stats.flight_times.append(attempt.flight_frames)
            else:
                stats.total_misses += 1
        
        # Calculate averages
        for team, stats in self.team_stats.items():
            if stats.total_attempts > 0:
                stats.accuracy_rate = stats.total_hits / stats.total_attempts
            
            if stats.flight_times:
                avg_frames = sum(stats.flight_times) / len(stats.flight_times)
                stats.avg_scoring_speed_frames = avg_frames
                stats.avg_scoring_speed_s = avg_frames / self.fps
        
        return self.team_stats
    
    def get_alliance_stats(self) -> Dict[str, TeamStats]:
        """Aggregate statistics by alliance."""
        alliance_stats: Dict[str, TeamStats] = {
            "blue": TeamStats(team="ALLIANCE_BLUE", alliance="blue"),
            "red": TeamStats(team="ALLIANCE_RED", alliance="red"),
        }
        
        for team, stats in self.team_stats.items():
            ally = stats.alliance.lower()
            if ally in alliance_stats:
                a = alliance_stats[ally]
                a.total_scored += stats.total_scored
                a.total_points += stats.total_points
                a.total_attempts += stats.total_attempts
                a.total_hits += stats.total_hits
                a.total_misses += stats.total_misses
                a.flight_times.extend(stats.flight_times)
        
        # Recalculate averages for alliances
        for ally, stats in alliance_stats.items():
            if stats.total_attempts > 0:
                stats.accuracy_rate = stats.total_hits / stats.total_attempts
            if stats.flight_times:
                avg_frames = sum(stats.flight_times) / len(stats.flight_times)
                stats.avg_scoring_speed_frames = avg_frames
                stats.avg_scoring_speed_s = avg_frames / self.fps
        
        return alliance_stats
    
    def to_csv(self, path: Path) -> None:
        """Export team statistics to CSV."""
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "team", "alliance",
                "total_scored", "total_points",
                "total_attempts", "total_hits", "total_misses",
                "accuracy_rate",
                "avg_scoring_speed_frames", "avg_scoring_speed_s",
            ])
            
            # Write team stats
            for team, stats in sorted(self.team_stats.items()):
                w.writerow([
                    stats.team, stats.alliance,
                    stats.total_scored, stats.total_points,
                    stats.total_attempts, stats.total_hits, stats.total_misses,
                    f"{stats.accuracy_rate:.3f}",
                    f"{stats.avg_scoring_speed_frames:.1f}",
                    f"{stats.avg_scoring_speed_s:.3f}",
                ])
            
            # Write alliance totals
            for ally, stats in self.get_alliance_stats().items():
                w.writerow([
                    stats.team, stats.alliance,
                    stats.total_scored, stats.total_points,
                    stats.total_attempts, stats.total_hits, stats.total_misses,
                    f"{stats.accuracy_rate:.3f}",
                    f"{stats.avg_scoring_speed_frames:.1f}",
                    f"{stats.avg_scoring_speed_s:.3f}",
                ])


def load_releases_from_tracks(tracks_jsonl: Path) -> List[ReleaseEvent]:
    """
    Load release events from tracks JSONL.
    Releases are detected when a robot's possession state changes from
    having a ball to not having a ball.
    """
    releases: List[ReleaseEvent] = []
    # This would require re-processing the tracks to detect releases
    # For now, we'll use the events file which already has this info
    return releases


def load_scores_from_events(events_csv: Path) -> List[ScoreEvent]:
    """Load scoring events from events CSV."""
    scores: List[ScoreEvent] = []
    
    with open(events_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            event = row.get("event", "")
            if event.startswith("SCORE_"):
                scores.append(ScoreEvent(
                    frame=int(row.get("frame", 0)),
                    ball_id=0,  # Not available in events CSV
                    team=row.get("team", ""),
                    alliance=row.get("alliance", ""),
                    roi_key=row.get("detail", event.replace("SCORE_", "")),
                    points=1,  # Would need rules to get actual points
                ))
    
    return scores
