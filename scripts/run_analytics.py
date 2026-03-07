"""
Run advanced analytics on a processed match.

This script demonstrates how to use the analytics module to extract
detailed performance insights from your detection/tracking data.
"""

import json
import sys
from pathlib import Path
from typing import List, Tuple

# Add src to path
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analytics import compute_match_analytics, MatchAnalyzer, save_analytics
from utils.config import load_field_rois


def extract_hub_roi_pixels(field_rois_path: Path) -> List[Tuple[float, float]]:
    """
    Extract hub ROI polygon from field config and convert to pixels.
    
    For now, returns a simple approximation. You can enhance this to use
    the actual homography transformation.
    """
    config = load_field_rois(field_rois_path)
    
    # Try to get hub polygon from config
    # For 2026, it's under blue or red hub
    hub_poly = None
    
    if hasattr(config, 'rois'):
        rois = config.rois
        # Try blue hub first
        if 'blue' in rois and 'hub' in rois['blue']:
            hub_poly = rois['blue']['hub'].get('polygons', [[]])[0]
        elif 'red' in rois and 'hub' in rois['red']:
            hub_poly = rois['red']['hub'].get('polygons', [[]])[0]
    
    if hub_poly and len(hub_poly) >= 3:
        # Convert from field meters to pixels using homography
        if hasattr(config, 'camera') and hasattr(config.camera, 'homography'):
            H_inv = np.linalg.inv(np.array(config.camera.homography, dtype=np.float32))
            pixel_poly = []
            for x, y in hub_poly:
                p = H_inv @ np.array([x, y, 1.0], dtype=np.float32)
                p = p / p[2]
                pixel_poly.append((float(p[0]), float(p[1])))
            return pixel_poly
    
    # Fallback: use approximate center-field hub
    # Assuming 1920x1080 video, hub roughly at center
    return [
        (800, 350),
        (1120, 350),
        (1120, 650),
        (800, 650)
    ]


def main():
    import argparse
    import csv
    import numpy as np
    
    parser = argparse.ArgumentParser(
        description="Run advanced analytics on FRC match tracking data"
    )
    parser.add_argument("--tracks", required=True, help="Tracks JSONL file")
    parser.add_argument("--rois", default="configs/2026_field_rois.yaml", 
                       help="Field ROIs config")
    parser.add_argument("--fps", type=float, default=30.0, help="Video FPS")
    parser.add_argument("--out_dir", default="outputs/analytics", 
                       help="Output directory")
    parser.add_argument("--match_id", default="match", help="Match ID")
    parser.add_argument("--hub_center_px", type=str, default="960,500",
                       help="Hub center as x,y (default: 960,500 for 1920x1080)")
    parser.add_argument("--hub_radius_px", type=float, default=200.0,
                       help="Hub radius for simple circle ROI (default: 200)")
    args = parser.parse_args()
    
    # Parse hub center
    hx, hy = map(float, args.hub_center_px.split(','))
    
    # Create simple circular hub ROI (12-sided polygon approximation)
    hub_roi = []
    for i in range(12):
        angle = 2 * math.pi * i / 12
        x = hx + args.hub_radius_px * math.cos(angle)
        y = hy + args.hub_radius_px * math.sin(angle)
        hub_roi.append((x, y))
    
    print(f"Using hub ROI: center=({hx:.0f}, {hy:.0f}), radius={args.hub_radius_px:.0f}px")
    
    # Load tracks
    print(f"\nLoading tracks from {args.tracks}...")
    robots_per_frame = []
    fuels_per_frame = []
    
    with open(args.tracks, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            tracks = data.get('tracks', [])
            
            robots = []
            fuels = []
            
            for track in tracks:
                obj = {
                    'track_id': track.get('id', track.get('track_id')),
                    'bbox': tuple(track.get('xyxy', track.get('bbox', [0, 0, 0, 0]))),
                    'conf': track.get('confidence', track.get('conf', 0.5))
                }
                
                class_name = track.get('class_name', '').lower()
                if 'robot' in class_name:
                    robots.append(obj)
                elif 'fuel' in class_name:
                    fuels.append(obj)
            
            robots_per_frame.append(robots)
            fuels_per_frame.append(fuels)
    
    print(f"Loaded {len(robots_per_frame)} frames")
    print(f"Sample frame 0: {len(robots_per_frame[0])} robots, {len(fuels_per_frame[0])} fuels")
    
    # Compute analytics
    print(f"\nComputing analytics...")
    summary = compute_match_analytics(
        robots_per_frame=robots_per_frame,
        fuels_per_frame=fuels_per_frame,
        fps=args.fps,
        hub_roi=hub_roi
    )
    
    # Get events
    analyzer = MatchAnalyzer(fps=args.fps, hub_roi=hub_roi)
    for frame_idx, (robots, fuels) in enumerate(zip(robots_per_frame, fuels_per_frame)):
        analyzer.process_frame(frame_idx, frame_idx / args.fps, robots, fuels)
    events = analyzer.get_events_table()
    
    # Save
    save_analytics(summary, events, Path(args.out_dir), args.match_id)
    
    # Print summary
    print("\n" + "="*70)
    print("MATCH ANALYTICS")
    print("="*70)
    print(f"Duration: {summary['match_summary']['duration_seconds']:.1f}s")
    print(f"Total scoring events: {summary['match_summary']['total_scoring_events']}")
    print(f"Unique robots tracked: {summary['match_summary']['unique_robots']}")
    print(f"Pileup frames: {summary['match_summary']['pileup_frames']} "
          f"({summary['match_summary']['pileup_percentage']:.1f}%)")
    
    print(f"\n{'Robot':<8} {'Made':<6} {'Att.':<6} {'Acc.':<8} {'Rate/10s':<10} "
          f"{'1st Score':<10} {'Avg Dist':<10}")
    print("-" * 70)
    
    for rid, metrics in sorted(summary['robots'].items()):
        made = metrics['fuels_made']
        att = metrics['shots_attempted']
        acc = metrics['shooting_accuracy']
        rate = metrics['scoring_rate_per_10s']
        first = metrics.get('time_to_first_score')
        first_str = f"{first:.1f}s" if first is not None else "N/A"
        avg_dist = metrics['distance_stats'].get('mean', 0) if metrics['distance_stats'] else 0
        
        if made > 0 or att > 0:
            print(f"{rid:<8} {made:<6} {att:<6} {acc:>6.1%}  {rate:>8.2f}  "
                  f"{first_str:>10}  {avg_dist:>8.0f}px")
    
    print("="*70)
    print(f"\nDetailed results saved to {args.out_dir}/")


if __name__ == "__main__":
    import math
    import numpy as np
    main()
