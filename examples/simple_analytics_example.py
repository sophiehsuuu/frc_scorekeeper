"""
Simple example demonstrating the analytics API.

This shows the minimal code needed to run analytics on mock data.
"""

import sys
from pathlib import Path

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analytics import compute_match_analytics


def main():
    print("="*70)
    print("FRC ANALYTICS - SIMPLE EXAMPLE")
    print("="*70)
    
    # Define hub scoring zone (pixels)
    # This is an approximate rectangle for a 1920x1080 video
    hub_roi = [
        (800, 350),   # Top-left
        (1120, 350),  # Top-right
        (1120, 650),  # Bottom-right
        (800, 650)    # Bottom-left
    ]
    
    # Mock detections (replace with your actual data)
    # Format: List[List[{track_id, bbox, conf}]]
    
    # Simulate 100 frames of a match
    robots_per_frame = []
    fuels_per_frame = []
    
    for frame in range(100):
        # Robot 1: moves from left toward hub, shoots periodically
        robot1_x = 400 + frame * 3
        robots = [
            {
                'track_id': 1,
                'bbox': (robot1_x, 450, robot1_x + 80, 530),
                'conf': 0.92
            }
        ]
        
        # Robot 2: stationary shooter near hub
        robots.append({
            'track_id': 2,
            'bbox': (750, 400, 830, 480),
            'conf': 0.88
        })
        
        # Fuel tracks: simulate some scoring
        fuels = []
        
        # Fuel entering hub every 10 frames (robot 1 shooting)
        if frame % 10 == 5 and frame > 20:
            fuel_x = 820 + (frame % 20) * 15
            fuel_y = 480 + (frame % 15) * 8
            fuels.append({
                'track_id': 100 + frame // 10,
                'bbox': (fuel_x, fuel_y, fuel_x + 20, fuel_y + 20),
                'conf': 0.85
            })
        
        # Random fuels around field
        if frame % 7 == 0:
            fuels.append({
                'track_id': 200 + frame // 7,
                'bbox': (600, 500, 620, 520),
                'conf': 0.72
            })
        
        robots_per_frame.append(robots)
        fuels_per_frame.append(fuels)
    
    print(f"\nGenerated mock data:")
    print(f"  Frames: {len(robots_per_frame)}")
    print(f"  Robots per frame: ~{len(robots_per_frame[0])}")
    print(f"  Fuels per frame: ~{sum(len(f) for f in fuels_per_frame) / len(fuels_per_frame):.1f} avg")
    
    # Run analytics
    print(f"\nComputing analytics...")
    
    result = compute_match_analytics(
        robots_per_frame=robots_per_frame,
        fuels_per_frame=fuels_per_frame,
        fps=30.0,
        hub_roi=hub_roi,
        max_shooter_dist_px=500.0,
        burst_threshold=3,
        burst_window_seconds=5.0
    )
    
    # Display results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    match = result['match_summary']
    print(f"\nMatch Summary:")
    print(f"  Duration: {match['duration_seconds']:.1f}s")
    print(f"  Total scoring events: {match['total_scoring_events']}")
    print(f"  Unique robots: {match['unique_robots']}")
    print(f"  Pileup frames: {match['pileup_frames']} ({match['pileup_percentage']:.1f}%)")
    
    print(f"\nPer-Robot Performance:")
    print("-" * 70)
    
    for robot_id, metrics in sorted(result['robots'].items()):
        if metrics['fuels_made'] > 0 or metrics['shots_attempted'] > 0:
            print(f"\n  Robot {robot_id}:")
            print(f"    Scoring: {metrics['fuels_made']} made / "
                  f"{metrics['shots_attempted']} attempted "
                  f"({metrics['shooting_accuracy']:.1%} accuracy)")
            print(f"    Rate: {metrics['scoring_rate_per_10s']:.2f} per 10 seconds")
            
            if metrics['time_to_first_score']:
                print(f"    Time to 1st score: {metrics['time_to_first_score']:.1f}s")
            
            if metrics['distance_stats']:
                ds = metrics['distance_stats']
                print(f"    Shot distances: {ds['mean']:.0f}px avg "
                      f"(range: {ds['min']:.0f}-{ds['max']:.0f}px)")
            
            if metrics['burst_stats']['num_bursts'] > 0:
                bs = metrics['burst_stats']
                print(f"    Bursts: {bs['num_bursts']} detected "
                      f"(max {bs['max_burst_size']} fuels in burst)")
            
            print(f"    Congestion: {metrics['avg_congestion']:.1f} robots avg")
            print(f"    Fuel confidence: {metrics['median_fuel_conf']:.3f} median")
    
    print("\n" + "="*70)
    print("\nThis is a simple example with mock data.")
    print("Run on your actual tracks using: scripts/run_analytics.py")
    print("="*70)


if __name__ == "__main__":
    main()
