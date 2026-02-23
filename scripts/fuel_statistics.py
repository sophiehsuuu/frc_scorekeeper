#!/usr/bin/env python3
"""
Fuel Statistics Calculator for REBUILT 2026

Computes fuel ball statistics from tracks and events data:
- Total fuel scored per team/alliance
- Total points contributed
- Scoring accuracy (scored vs missed)
- Scoring speed (release to score time)

Usage:
    python scripts/fuel_statistics.py \
        --events_csv outputs/events/events.csv \
        --out_csv outputs/metrics/fuel_stats.csv
"""
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analytics.fuel_stats import (  # type: ignore  # noqa: E402
    FuelStatsCalculator,
    TeamStats,
    load_scores_from_events,
)


def load_events_csv(path: Path) -> List[Dict]:
    """Load events from CSV file."""
    events = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append(row)
    return events


def calculate_team_totals(events: List[Dict], point_values: Dict[str, int]) -> Dict[str, Dict]:
    """Calculate total scored and points per team from events."""
    team_stats: Dict[str, Dict] = {}
    
    for event in events:
        team = event.get("team", "")
        alliance = event.get("alliance", "")
        event_type = event.get("event", "")
        detail = event.get("detail", "")
        
        if not event_type.startswith("SCORE_"):
            continue
        
        if team not in team_stats:
            team_stats[team] = {
                "team": team,
                "alliance": alliance,
                "total_scored": 0,
                "total_points": 0,
            }
        
        team_stats[team]["total_scored"] += 1
        
        # Get point value for this event
        points = point_values.get(event_type, 1)
        team_stats[team]["total_points"] += points
    
    return team_stats


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Calculate fuel statistics from events data.")
    ap.add_argument("--events_csv", required=True, help="Input events CSV (from events_from_jsonl.py)")
    ap.add_argument("--tracks_jsonl", default="", help="Optional: tracks JSONL for release/cycle data")
    ap.add_argument("--fps", type=float, default=30.0, help="Video FPS for time calculations")
    default_out = PROJECT_ROOT / "outputs" / "metrics" / "fuel_stats.csv"
    ap.add_argument("--out_csv", default=str(default_out), help="Output statistics CSV")
    ap.add_argument("--auto_points", type=int, default=2, help="Points per fuel in AUTO")
    ap.add_argument("--teleop_points", type=int, default=1, help="Points per fuel in TELEOP")
    args = ap.parse_args()
    
    events_path = Path(args.events_csv)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Point values for different event types
    point_values = {
        "SCORE_hub": args.teleop_points,  # Default to teleop points
    }
    
    # Load events
    events = load_events_csv(events_path)
    
    # Calculate basic team totals
    team_stats = calculate_team_totals(events, point_values)
    
    # If we have tracks data, use the full statistics calculator
    if args.tracks_jsonl and Path(args.tracks_jsonl).exists():
        calc = FuelStatsCalculator(fps=args.fps)
        
        # Load scores from events
        for event in events:
            if event.get("event", "").startswith("SCORE_"):
                calc.add_score(
                    frame=int(event.get("frame", 0)),
                    ball_id=0,  # Not tracked in basic events
                    team=event.get("team", ""),
                    alliance=event.get("alliance", ""),
                    roi_key=event.get("detail", ""),
                    points=point_values.get(event.get("event", ""), 1),
                )
        
        calc.match_releases_to_scores()
        full_stats = calc.calculate_team_stats()
        
        # Merge with basic stats
        for team, stats in full_stats.items():
            if team in team_stats:
                team_stats[team].update({
                    "total_attempts": stats.total_attempts,
                    "total_hits": stats.total_hits,
                    "total_misses": stats.total_misses,
                    "accuracy_rate": stats.accuracy_rate,
                    "avg_scoring_speed_frames": stats.avg_scoring_speed_frames,
                    "avg_scoring_speed_s": stats.avg_scoring_speed_s,
                })
    
    # Calculate alliance totals
    alliance_totals: Dict[str, Dict] = {
        "blue": {"team": "ALLIANCE_BLUE", "alliance": "blue", "total_scored": 0, "total_points": 0},
        "red": {"team": "ALLIANCE_RED", "alliance": "red", "total_scored": 0, "total_points": 0},
    }
    
    for team, stats in team_stats.items():
        if not team:
            continue
        ally = stats.get("alliance", "").lower()
        if ally in alliance_totals:
            alliance_totals[ally]["total_scored"] += stats.get("total_scored", 0)
            alliance_totals[ally]["total_points"] += stats.get("total_points", 0)
    
    # Write output
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "team", "alliance",
            "total_scored", "total_points",
            "total_attempts", "total_hits", "total_misses",
            "accuracy_rate",
            "avg_scoring_speed_frames", "avg_scoring_speed_s",
        ])
        
        # Write team stats
        for team, stats in sorted(team_stats.items()):
            if not team:
                continue
            w.writerow([
                stats.get("team", team),
                stats.get("alliance", ""),
                stats.get("total_scored", 0),
                stats.get("total_points", 0),
                stats.get("total_attempts", 0),
                stats.get("total_hits", 0),
                stats.get("total_misses", 0),
                f"{stats.get('accuracy_rate', 0.0):.3f}",
                f"{stats.get('avg_scoring_speed_frames', 0.0):.1f}",
                f"{stats.get('avg_scoring_speed_s', 0.0):.3f}",
            ])
        
        # Write alliance totals
        for ally in ("blue", "red"):
            stats = alliance_totals[ally]
            w.writerow([
                stats["team"],
                stats["alliance"],
                stats["total_scored"],
                stats["total_points"],
                0, 0, 0,  # Attempts not aggregated
                "0.000",
                "0.0",
                "0.000",
            ])
    
    print(f"[OK] wrote fuel statistics to {out_path}")
    
    # Print summary
    print("\nFuel Statistics Summary:")
    print("-" * 60)
    for team, stats in sorted(team_stats.items()):
        if not team:
            continue
        print(f"  {team} ({stats.get('alliance', '')}): "
              f"{stats.get('total_scored', 0)} scored, "
              f"{stats.get('total_points', 0)} pts")
    print("-" * 60)
    for ally in ("blue", "red"):
        stats = alliance_totals[ally]
        print(f"  {ally.upper()} ALLIANCE: "
              f"{stats['total_scored']} scored, "
              f"{stats['total_points']} pts")


if __name__ == "__main__":
    main()
