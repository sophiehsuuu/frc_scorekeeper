"""
Merge fragmented robot tracks based on temporal proximity and appearance.
Reduces track fragmentation (e.g., 83 tracks → 6-10 consolidated robots).

Strategy:
1. Extract all robot tracks and their time windows
2. Find tracks that never overlap in time (can't be same robot if simultaneous)
3. Merge based on size similarity and temporal proximity
4. Keep only top N most active tracks for FRC matches (6 robots)
"""

import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Set
import numpy as np


def compute_track_overlap(track1_frames: Set[int], track2_frames: Set[int]) -> float:
    """
    Check if tracks appear in non-overlapping time windows.
    
    Returns:
        0.0 = no overlap (could be same robot)
        1.0 = high overlap (different robots)
    """
    if not track1_frames or not track2_frames:
        return 0.0
    
    # If tracks overlap in time, they must be different robots
    overlap_frames = track1_frames & track2_frames
    if overlap_frames:
        overlap_ratio = len(overlap_frames) / min(len(track1_frames), len(track2_frames))
        return overlap_ratio
    
    # Check temporal gap between tracks
    t1_max = max(track1_frames)
    t2_min = min(track2_frames)
    t1_min = min(track1_frames)
    t2_max = max(track2_frames)
    
    # Gap between tracks
    if t1_max < t2_min:
        gap = t2_min - t1_max
    elif t2_max < t1_min:
        gap = t1_min - t2_max
    else:
        return 1.0  # Shouldn't happen but treat as overlap
    
    # Tracks within 60 frames (~2s at 30fps) could be same robot after brief occlusion
    if gap < 60:
        return 0.0  # Likely same robot
    elif gap < 120:
        return 0.3  # Maybe same robot
    else:
        return 0.6  # Probably different


def compute_bbox_similarity(bbox1: Tuple, bbox2: Tuple) -> float:
    """
    Compute size similarity between bboxes.
    Same robot should have similar size.
    """
    w1, h1 = bbox1[2] - bbox1[0], bbox1[3] - bbox1[1]
    w2, h2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
    
    area1 = w1 * h1
    area2 = w2 * h2
    
    if area1 == 0 or area2 == 0:
        return 0.0
    
    # Area ratio
    area_ratio = min(area1, area2) / max(area1, area2)
    
    # Aspect ratio similarity
    ar1 = w1 / (h1 + 1e-6)
    ar2 = w2 / (h2 + 1e-6)
    ar_ratio = min(ar1, ar2) / (max(ar1, ar2) + 1e-6)
    
    # Combined similarity
    similarity = (area_ratio * 0.7) + (ar_ratio * 0.3)
    
    return similarity


def merge_tracks(
    tracks_jsonl: Path, 
    out_jsonl: Path, 
    max_robots: int = 6,
    size_threshold: float = 0.6,
    verbose: bool = True
):
    """
    Merge fragmented robot tracks into consolidated IDs.
    
    Args:
        tracks_jsonl: Input tracks JSONL file
        out_jsonl: Output merged tracks JSONL file
        max_robots: Expected number of robots (6 for FRC)
        size_threshold: Min bbox similarity to merge (0-1)
        verbose: Print detailed merge info
    """
    if verbose:
        print(f"Loading tracks from {tracks_jsonl}...")
    
    # Load all data
    frames_data = []
    with open(tracks_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            frames_data.append(json.loads(line))
    
    # Extract track metadata
    track_info = defaultdict(lambda: {
        'frames': set(),
        'bboxes': [],
        'class': 'robot',
        'total_frames': 0
    })
    
    for frame_data in frames_data:
        frame_num = frame_data['frame']
        for track in frame_data.get('tracks', []):
            if track['class_name'] == 'robot':
                tid = track['id']
                track_info[tid]['frames'].add(frame_num)
                track_info[tid]['bboxes'].append(tuple(track['xyxy']))
                track_info[tid]['total_frames'] += 1
    
    num_original = len(track_info)
    if verbose:
        print(f"Found {num_original} robot track fragments")
    
    if num_original <= max_robots:
        if verbose:
            print(f"Already have ≤{max_robots} tracks, no merging needed!")
        # Just copy file
        with open(out_jsonl, 'w', encoding='utf-8') as f_out:
            with open(tracks_jsonl, 'r', encoding='utf-8') as f_in:
                f_out.write(f_in.read())
        return
    
    # Compute average bbox for each track
    track_avg_bbox = {}
    for tid, info in track_info.items():
        if info['bboxes']:
            bboxes = np.array(info['bboxes'])
            avg = tuple(bboxes.mean(axis=0))
            track_avg_bbox[tid] = avg
    
    # Build merge mapping
    merge_map = {}  # old_id -> new_id
    
    # Sort tracks by activity (most frames first) - these are likely the main tracks
    sorted_tracks = sorted(
        track_info.items(), 
        key=lambda x: x[1]['total_frames'], 
        reverse=True
    )
    
    if verbose:
        print(f"\nTop 10 most active tracks:")
        for i, (tid, info) in enumerate(sorted_tracks[:10]):
            print(f"  Track {tid}: {info['total_frames']} frames")
    
    new_id = 1
    merged_count = 0
    
    for tid, info in sorted_tracks:
        if tid in merge_map:
            continue
        
        # This track becomes a primary consolidated track
        merge_map[tid] = new_id
        primary_frames = info['frames']
        primary_bbox = track_avg_bbox.get(tid)
        
        if verbose and new_id <= max_robots:
            print(f"\nConsolidated Robot {new_id} (primary track {tid}, {info['total_frames']} frames):")
        
        # Find mergeable tracks (non-overlapping, similar size)
        for other_tid, other_info in sorted_tracks:
            if other_tid in merge_map or other_tid == tid:
                continue
            
            # Check temporal overlap
            overlap = compute_track_overlap(primary_frames, other_info['frames'])
            
            if overlap < 0.2:  # Not overlapping much
                # Check size similarity
                other_bbox = track_avg_bbox.get(other_tid)
                if primary_bbox and other_bbox:
                    sim = compute_bbox_similarity(primary_bbox, other_bbox)
                    
                    if sim > size_threshold:  # Similar size
                        merge_map[other_tid] = new_id
                        merged_count += 1
                        
                        if verbose and new_id <= max_robots:
                            print(f"  + Merged track {other_tid} ({other_info['total_frames']} frames, "
                                  f"gap={min(other_info['frames']) - max(primary_frames) if max(primary_frames) < min(other_info['frames']) else 'overlap'}, "
                                  f"size_sim={sim:.2f})")
                        
                        # Extend primary frame set for future merges
                        primary_frames = primary_frames | other_info['frames']
        
        new_id += 1
        
        # Stop creating new consolidated tracks once we have enough
        if new_id > max_robots * 2:  # Allow 2x for safety
            break
    
    # Assign remaining tracks to next available IDs
    for tid in track_info.keys():
        if tid not in merge_map:
            merge_map[tid] = new_id
            new_id += 1
    
    num_consolidated = len(set(merge_map.values()))
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Consolidation complete:")
        print(f"  Original tracks: {num_original}")
        print(f"  Merged tracks: {merged_count}")
        print(f"  Final consolidated tracks: {num_consolidated}")
        print(f"{'='*70}")
    
    # Rewrite tracks with merged IDs
    with open(out_jsonl, 'w', encoding='utf-8') as f_out:
        for frame_data in frames_data:
            new_tracks = []
            
            for track in frame_data.get('tracks', []):
                if track['class_name'] == 'robot':
                    old_id = track['id']
                    track['id'] = merge_map.get(old_id, old_id)
                
                new_tracks.append(track)
            
            frame_data['tracks'] = new_tracks
            f_out.write(json.dumps(frame_data) + '\n')
    
    if verbose:
        print(f"\nMerged tracks saved to {out_jsonl}")
        
        # Print consolidated track summary
        consolidated_info = defaultdict(lambda: {'fragments': 0, 'total_frames': 0})
        for old_id, new_id in merge_map.items():
            consolidated_info[new_id]['fragments'] += 1
            consolidated_info[new_id]['total_frames'] += track_info[old_id]['total_frames']
        
        print(f"\nTop 10 consolidated robot tracks:")
        sorted_consolidated = sorted(
            consolidated_info.items(),
            key=lambda x: x[1]['total_frames'],
            reverse=True
        )
        
        for new_id, info in sorted_consolidated[:10]:
            print(f"  Robot {new_id}: {info['fragments']} fragments merged, "
                  f"{info['total_frames']} total frames")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Merge fragmented robot tracks into consolidated IDs"
    )
    parser.add_argument("--tracks", required=True, help="Input tracks JSONL file")
    parser.add_argument("--out", required=True, help="Output merged tracks JSONL file")
    parser.add_argument("--max_robots", type=int, default=6, 
                       help="Expected number of robots (default: 6 for FRC)")
    parser.add_argument("--size_threshold", type=float, default=0.6,
                       help="Min bbox similarity to merge (0-1, default: 0.6)")
    parser.add_argument("--quiet", action="store_true", help="Suppress detailed output")
    args = parser.parse_args()
    
    merge_tracks(
        Path(args.tracks), 
        Path(args.out), 
        max_robots=args.max_robots,
        size_threshold=args.size_threshold,
        verbose=not args.quiet
    )


if __name__ == "__main__":
    main()
