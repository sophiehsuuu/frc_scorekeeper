"""
Interactive ROI Polygon Editor for FRC 2026

Draw polygons for scoring zones (HUB, starting zones, climb zones)
Click to add points, press keys to finish/undo/save.

Keys:
  [n] - Start new polygon (finish current one)
  [u] - Undo last point
  [r] - Reset current polygon
  [d] - Delete last completed polygon
  [s] - Save and quit
  [q] - Quit without saving
  [ESC] - Quit without saving

Options:
  --fresh       Do not load existing ROIs from --out; start empty and redraw all.
  --video_rect  Crop frame to X Y W H (e.g. 0 0 2546 906) when only part of the frame shows the field.
"""
import argparse
import sys
import io
import cv2
import numpy as np
import yaml
from pathlib import Path

if sys.platform == 'win32':
	sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
	sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


class ROIEditor:
    MAX_DISPLAY = 1400  # max width or height so full frame fits on screen

    def __init__(self, frame, existing_rois=None, start_at_index=0):
        self.frame = frame.copy()
        self.height, self.width = frame.shape[:2]
        # Scale down for display so full frame is always visible
        scale = min(self.MAX_DISPLAY / max(self.width, self.height), 1.0)
        self.scale = scale
        self.display_size = (int(self.width * scale), int(self.height * scale))
        self.display = cv2.resize(self.frame, self.display_size)

        # Polygons: {name: [(x1,y1), (x2,y2), ...]} in original frame coordinates
        self.completed_polygons = existing_rois or {}
        self.current_polygon = []
        self.current_name = None
        
        # Drawing state
        self.colors = {
            'blue_hub': (255, 0, 0),           # Blue
            'red_hub': (0, 0, 255),            # Red
            'blue_starting': (255, 200, 0),    # Cyan
            'red_starting': (0, 200, 255),     # Orange
            'blue_climb_low': (180, 255, 0),   # Light green
            'blue_climb_mid': (255, 255, 0),   # Yellow
            'blue_climb_high': (255, 0, 255),  # Magenta
            'red_climb_low': (0, 180, 100),    # Dark green
            'red_climb_mid': (0, 255, 255),    # Cyan
            'red_climb_high': (200, 0, 200),   # Purple
        }
        
        self.roi_names = [
            'blue_hub',
            'red_hub',
            'blue_starting',
            'red_starting',
            'blue_climb_low',
            'blue_climb_mid',
            'blue_climb_high',
            'red_climb_low',
            'red_climb_mid',
            'red_climb_high',
        ]
        
        self.current_roi_idx = start_at_index
        self.current_name = self.roi_names[self.current_roi_idx]
        
        # Mark already-drawn ROIs as completed
        for name in self.roi_names[:start_at_index]:
            if name not in self.completed_polygons:
                self.completed_polygons[name] = []  # Empty placeholder
    
    def get_color(self, name):
        return self.colors.get(name, (255, 255, 255))
    
    def _to_display_pts(self, points):
        """Convert original-frame coords to display coords for drawing."""
        return [(int(x * self.scale), int(y * self.scale)) for x, y in points]

    def draw_polygons(self):
        """Redraw all polygons on display frame (scaled to fit screen)."""
        self.display = cv2.resize(self.frame, self.display_size)
        line_w = max(1, int(2 * self.scale))
        rad = max(2, int(5 * self.scale))
        font_scale = 0.5 * self.scale if self.scale < 1 else 0.5

        # Draw completed polygons (points stored in original coords)
        for name, points in self.completed_polygons.items():
            if len(points) > 0:
                pts = self._to_display_pts(points)
                color = self.get_color(name)
                overlay = self.display.copy()
                if len(pts) >= 3:
                    cv2.fillPoly(overlay, [np.array(pts)], color)
                    cv2.addWeighted(overlay, 0.3, self.display, 0.7, 0, self.display)
                if len(pts) >= 2:
                    cv2.polylines(self.display, [np.array(pts)], True, color, line_w)
                for i, (x, y) in enumerate(pts):
                    cv2.circle(self.display, (x, y), rad, color, -1)
                    cv2.putText(self.display, str(i+1), (x+max(4, int(10*self.scale)), y-max(4, int(10*self.scale))),
                               cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, line_w))
                if len(pts) > 0:
                    cx = int(sum(x for x, y in pts) / len(pts))
                    cy = int(sum(y for x, y in pts) / len(pts))
                    cv2.putText(self.display, name, (cx, cy),
                               cv2.FONT_HERSHEY_SIMPLEX, min(0.8, 0.5 + 0.3*self.scale), color, max(1, line_w))

        # Draw current polygon being edited
        if len(self.current_polygon) > 0:
            pts = self._to_display_pts(self.current_polygon)
            color = self.get_color(self.current_name)
            for i in range(len(pts) - 1):
                cv2.line(self.display, pts[i], pts[i+1], color, line_w)
            for i, (x, y) in enumerate(pts):
                cv2.circle(self.display, (x, y), rad, color, -1)
                cv2.putText(self.display, str(i+1), (x+max(4, int(10*self.scale)), y-max(4, int(10*self.scale))),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, line_w))
        
        # Draw help text
        self.draw_help()
    
    def draw_help(self):
        """Draw instruction overlay (scaled to display)."""
        s = self.scale
        x0, y0 = max(1, int(10*s)), max(1, int(10*s))
        x1, y1 = min(self.display_size[0]-1, int(600*s)), min(self.display_size[1]-1, int(220*s))
        cv2.rectangle(self.display, (x0, y0), (x1, y1), (0, 0, 0), -1)
        y = int(35 * s)
        line_h = max(12, int(20 * s))
        font_scale = max(0.35, 0.5 * s)
        lines = [
            f"Drawing: {self.current_name} ({self.current_roi_idx + 1}/{len(self.roi_names)})",
            f"Points: {len(self.current_polygon)}",
            "",
            "Click to add points",
            "[n] Next ROI (finish current)",
            "[u] Undo last point",
            "[r] Reset current polygon",
            "[d] Delete last completed",
            "[s] Save and quit",
            "[q/ESC] Quit without saving",
        ]
        for i, line in enumerate(lines):
            color = (0, 255, 255) if i == 0 else (255, 255, 255)
            cv2.putText(self.display, line, (max(2, int(20*s)), y + i*line_h),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, int(s)))
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks (x,y are in display coords; store in original frame coords)."""
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = x / self.scale
            orig_y = y / self.scale
            self.current_polygon.append((orig_x, orig_y))
            self.draw_polygons()
            cv2.imshow('ROI Editor', self.display)
    
    def next_roi(self):
        """Finish current polygon and move to next ROI."""
        if len(self.current_polygon) >= 3:
            self.completed_polygons[self.current_name] = self.current_polygon.copy()
            print(f"✅ Saved {self.current_name} with {len(self.current_polygon)} points")
        elif len(self.current_polygon) > 0:
            print(f"⚠️  Skipped {self.current_name} (need at least 3 points)")
        
        self.current_polygon = []
        
        # Move to next ROI
        self.current_roi_idx = (self.current_roi_idx + 1) % len(self.roi_names)
        self.current_name = self.roi_names[self.current_roi_idx]
        
        print(f"\n📍 Now drawing: {self.current_name}")
    
    def undo_point(self):
        """Remove last point from current polygon."""
        if len(self.current_polygon) > 0:
            self.current_polygon.pop()
            self.draw_polygons()
            cv2.imshow('ROI Editor', self.display)
    
    def reset_current(self):
        """Clear current polygon."""
        self.current_polygon = []
        self.draw_polygons()
        cv2.imshow('ROI Editor', self.display)
    
    def delete_last_completed(self):
        """Delete the most recently completed polygon."""
        if self.completed_polygons:
            deleted = list(self.completed_polygons.keys())[-1]
            del self.completed_polygons[deleted]
            print(f"🗑️  Deleted {deleted}")
            self.draw_polygons()
            cv2.imshow('ROI Editor', self.display)
    
    def run(self):
        """Main editor loop."""
        cv2.namedWindow('ROI Editor')
        cv2.setMouseCallback('ROI Editor', self.mouse_callback)
        
        print("="*70)
        print("🎯 ROI Polygon Editor")
        print("="*70)
        print(f"Drawing ROIs for FRC 2026 field")
        print(f"Starting with: {self.current_name}")
        print("\nROIs to draw:")
        for i, name in enumerate(self.roi_names, 1):
            print(f"  {i}. {name}")
        print("\n" + "="*70)
        
        self.draw_polygons()
        cv2.imshow('ROI Editor', self.display)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('n'):  # Next ROI
                self.next_roi()
                self.draw_polygons()
                cv2.imshow('ROI Editor', self.display)
            
            elif key == ord('u'):  # Undo
                self.undo_point()
            
            elif key == ord('r'):  # Reset
                self.reset_current()
            
            elif key == ord('d'):  # Delete last completed
                self.delete_last_completed()
            
            elif key == ord('s'):  # Save and quit
                if len(self.current_polygon) >= 3:
                    self.completed_polygons[self.current_name] = self.current_polygon
                print("\n✅ Saving...")
                break
            
            elif key == ord('q') or key == 27:  # Quit
                print("\n❌ Quit without saving")
                cv2.destroyAllWindows()
                return None
        
        cv2.destroyAllWindows()
        return self.completed_polygons


def pixel_to_field_coords(pixel_points, width, height, field_w=16.54, field_h=8.07):
    """Convert pixel coordinates to field meters (simple scaling)."""
    field_points = []
    for x, y in pixel_points:
        # Normalize to 0-1, then scale to field size
        fx = (x / width) * field_w
        fy = ((height - y) / height) * field_h  # Flip Y (image top=0, field bottom=0)
        field_points.append([round(fx, 2), round(fy, 2)])
    return field_points


def load_existing_rois(yaml_path, frame_width, frame_height, field_w=16.54, field_h=8.07):
    """Load existing ROIs from YAML and convert to pixel coordinates."""
    if not Path(yaml_path).exists():
        return {}
    
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    pixel_rois = {}
    
    # Extract ROIs from config
    rois = config.get('rois', {})
    
    # Blue alliance ROIs
    blue = rois.get('blue', {})
    if 'hub' in blue and 'polygons' in blue['hub']:
        for poly in blue['hub']['polygons']:
            pixel_rois['blue_hub'] = field_to_pixel_coords(poly, frame_width, frame_height, field_w, field_h)
            break
    
    if 'starting_zone' in blue and 'polygons' in blue['starting_zone']:
        for poly in blue['starting_zone']['polygons']:
            pixel_rois['blue_starting'] = field_to_pixel_coords(poly, frame_width, frame_height, field_w, field_h)
            break
    
    for level in ['low', 'mid', 'high']:
        key = f'climb_{level}'
        if key in blue and 'polygons' in blue[key]:
            for poly in blue[key]['polygons']:
                pixel_rois[f'blue_climb_{level}'] = field_to_pixel_coords(poly, frame_width, frame_height, field_w, field_h)
                break
    
    # Red alliance ROIs
    red = rois.get('red', {})
    if 'hub' in red and 'polygons' in red['hub']:
        for poly in red['hub']['polygons']:
            pixel_rois['red_hub'] = field_to_pixel_coords(poly, frame_width, frame_height, field_w, field_h)
            break
    
    if 'starting_zone' in red and 'polygons' in red['starting_zone']:
        for poly in red['starting_zone']['polygons']:
            pixel_rois['red_starting'] = field_to_pixel_coords(poly, frame_width, frame_height, field_w, field_h)
            break
    
    for level in ['low', 'mid', 'high']:
        key = f'climb_{level}'
        if key in red and 'polygons' in red[key]:
            for poly in red[key]['polygons']:
                pixel_rois[f'red_climb_{level}'] = field_to_pixel_coords(poly, frame_width, frame_height, field_w, field_h)
                break
    
    return pixel_rois


def field_to_pixel_coords(field_points, width, height, field_w=16.54, field_h=8.07):
    """Convert field coordinates to pixel coordinates."""
    pixel_points = []
    for fx, fy in field_points:
        # Scale from field to 0-1, then to pixels
        x = int((fx / field_w) * width)
        y = int(height - (fy / field_h) * height)  # Flip Y
        pixel_points.append((x, y))
    return pixel_points


def save_rois_to_yaml(polygons, output_path, frame_width, frame_height):
    """Save ROI polygons to YAML config, merging with existing ROIs."""
    field_w = 16.54
    field_h = 8.07
    
    # Load existing config if it exists
    existing_config = {}
    if Path(output_path).exists():
        with open(output_path, 'r') as f:
            existing_config = yaml.safe_load(f) or {}
    
    # Convert pixel coords to field coords
    field_polygons = {}
    for name, points in polygons.items():
        if len(points) >= 3:  # Only save valid polygons
            field_polygons[name] = pixel_to_field_coords(points, frame_width, frame_height, field_w, field_h)
    
    # Build YAML structure (keep existing or create new)
    config = existing_config if existing_config else {
        'coords_mode': 'field_meters',
        'field_size_m': {'x': field_w, 'y': field_h},
        'camera': {
            'layout': 'rebuilt_2026',
            'view': 'main',
            'frame_size': [frame_width, frame_height],
            'video_rect': [0, 0, frame_width, frame_height],
            'homography': [[0.01, 0.0, 0.0], [0.0, -0.01, field_h], [0.0, 0.0, 1.0]]
        },
        'rois': {
            'blue': {},
            'red': {}
        }
    }
    
    # Ensure rois structure exists
    if 'rois' not in config:
        config['rois'] = {'blue': {}, 'red': {}}
    
    # Assign polygons to alliances
    if 'blue_hub' in field_polygons:
        config['rois']['blue']['hub'] = {'polygons': [field_polygons['blue_hub']]}
    if 'red_hub' in field_polygons:
        config['rois']['red']['hub'] = {'polygons': [field_polygons['red_hub']]}
    
    if 'blue_starting' in field_polygons:
        config['rois']['blue']['starting_zone'] = {'polygons': [field_polygons['blue_starting']]}
    if 'red_starting' in field_polygons:
        config['rois']['red']['starting_zone'] = {'polygons': [field_polygons['red_starting']]}
    
    # Climb zones (per alliance)
    if 'blue_climb_low' in field_polygons:
        config['rois']['blue']['climb_low'] = {'polygons': [field_polygons['blue_climb_low']]}
    if 'blue_climb_mid' in field_polygons:
        config['rois']['blue']['climb_mid'] = {'polygons': [field_polygons['blue_climb_mid']]}
    if 'blue_climb_high' in field_polygons:
        config['rois']['blue']['climb_high'] = {'polygons': [field_polygons['blue_climb_high']]}
    
    if 'red_climb_low' in field_polygons:
        config['rois']['red']['climb_low'] = {'polygons': [field_polygons['red_climb_low']]}
    if 'red_climb_mid' in field_polygons:
        config['rois']['red']['climb_mid'] = {'polygons': [field_polygons['red_climb_mid']]}
    if 'red_climb_high' in field_polygons:
        config['rois']['red']['climb_high'] = {'polygons': [field_polygons['red_climb_high']]}
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print(f"✅ Saved ROIs to: {output_path}")
    print(f"\nSaved {len(polygons)} ROI polygons:")
    for name, points in polygons.items():
        print(f"  - {name}: {len(points)} points")


def main():
    parser = argparse.ArgumentParser(description="Interactive ROI Polygon Editor")
    parser.add_argument("--video", required=True, help="Input video file")
    parser.add_argument("--out", default="configs/2026_field_rois.yaml", help="Output YAML file")
    parser.add_argument("--frame_time", type=float, default=30.0, help="Frame time (seconds) to use")
    parser.add_argument("--start_at", type=int, default=0, help="Start at ROI index (0-9)")
    parser.add_argument("--video_rect", nargs=4, type=int, default=None,
                        metavar=("X", "Y", "W", "H"),
                        help="Crop frame to this region (top-left X Y, width W, height H). Use when only part of the frame shows the field (e.g. 0 0 1920 540 for top half).")
    parser.add_argument("--fresh", action="store_true",
                        help="Do not load existing ROIs from --out; start empty and redraw all.")
    
    args = parser.parse_args()
    
    # Load video and extract frame
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {args.video}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_num = int(args.frame_time * fps)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError(f"Cannot read frame at {args.frame_time}s")
    
    # Optional crop to the region that shows the field (e.g. top panel only)
    if args.video_rect is not None:
        x, y, w, h = args.video_rect
        frame = frame[y:y+h, x:x+w]
        print(f"Cropped to video_rect ({x},{y}) {w}x{h})")
    
    print(f"Loaded frame at {args.frame_time}s ({frame_num})")
    print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}")
    
    # Load existing ROIs only if file exists and not --fresh
    existing_pixel_rois = {}
    if not args.fresh and Path(args.out).exists():
        print(f"Loading existing ROIs from: {args.out}")
        existing_pixel_rois = load_existing_rois(args.out, frame.shape[1], frame.shape[0])
        print(f"Found {len(existing_pixel_rois)} existing ROIs")
    elif args.fresh:
        print("Starting fresh (--fresh): no existing ROIs loaded.")
    
    # Run editor
    editor = ROIEditor(frame, existing_rois=existing_pixel_rois, start_at_index=args.start_at)
    polygons = editor.run()
    
    if polygons:
        save_rois_to_yaml(polygons, args.out, frame.shape[1], frame.shape[0])
    else:
        print("No changes saved.")


if __name__ == "__main__":
    main()
