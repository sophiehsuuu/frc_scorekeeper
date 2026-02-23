"""
Interactive label reviewer - click to delete bad labels, navigate frames.

Controls:
- Click on bounding box: Delete that label
- 'd' or Right Arrow: Next frame
- 'a' or Left Arrow: Previous frame
- 's': Save current labels
- 'q' or ESC: Save and quit
- 'r': Reset current frame (undo all deletions for this frame)
"""
import argparse
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional


class LabelEditor:
    def __init__(self, images_dir: Path, labels_dir: Path):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        
        # Get all image files
        self.image_files = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
        if not self.image_files:
            raise ValueError(f"No images found in {images_dir}")
        
        self.current_idx = 0
        self.current_labels = []
        self.original_labels = []
        self.current_frame = None
        self.deleted_count = 0
        
        print(f"Loaded {len(self.image_files)} images")
        
    def load_frame(self):
        """Load current frame and its labels"""
        img_path = self.image_files[self.current_idx]
        label_path = self.labels_dir / (img_path.stem + ".txt")
        
        # Read image
        self.current_frame = cv2.imread(str(img_path))
        if self.current_frame is None:
            raise ValueError(f"Cannot read image: {img_path}")
        
        # Read labels
        self.current_labels = []
        self.original_labels = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        x, y, w, h = map(float, parts[1:])
                        self.current_labels.append((class_id, x, y, w, h))
                        self.original_labels.append((class_id, x, y, w, h))
        
        print(f"\n[{self.current_idx + 1}/{len(self.image_files)}] {img_path.name} - {len(self.current_labels)} labels")
    
    def save_labels(self):
        """Save current labels to file"""
        img_path = self.image_files[self.current_idx]
        label_path = self.labels_dir / (img_path.stem + ".txt")
        
        with open(label_path, 'w') as f:
            for class_id, x, y, w, h in self.current_labels:
                f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        
        print(f"Saved {len(self.current_labels)} labels to {label_path.name}")
    
    def denormalize_box(self, x, y, w, h) -> Tuple[int, int, int, int]:
        """Convert YOLO normalized coords to pixel coords"""
        height, width = self.current_frame.shape[:2]
        
        cx_px = int(x * width)
        cy_px = int(y * height)
        w_px = int(w * width)
        h_px = int(h * height)
        
        x1 = cx_px - w_px // 2
        y1 = cy_px - h_px // 2
        x2 = cx_px + w_px // 2
        y2 = cy_px + h_px // 2
        
        return x1, y1, x2, y2
    
    def draw_labels(self) -> np.ndarray:
        """Draw all labels on frame"""
        vis = self.current_frame.copy()
        
        for i, (class_id, x, y, w, h) in enumerate(self.current_labels):
            x1, y1, x2, y2 = self.denormalize_box(x, y, w, h)
            
            # Draw box in green
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label index (for debugging)
            cv2.putText(vis, str(i), (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Add instructions
        h, w = vis.shape[:2]
        cv2.putText(vis, f"Frame {self.current_idx + 1}/{len(self.image_files)} | Labels: {len(self.current_labels)} | Deleted: {self.deleted_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, "Click box to delete | A/D: prev/next | S: save | Q: quit | R: reset", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis
    
    def find_clicked_label(self, x_click: int, y_click: int) -> Optional[int]:
        """Find which label was clicked"""
        for i, (class_id, x, y, w, h) in enumerate(self.current_labels):
            x1, y1, x2, y2 = self.denormalize_box(x, y, w, h)
            
            # Check if click is inside this box
            if x1 <= x_click <= x2 and y1 <= y_click <= y2:
                return i
        
        return None
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks"""
        if event == cv2.EVENT_LBUTTONDOWN:
            label_idx = self.find_clicked_label(x, y)
            if label_idx is not None:
                deleted_label = self.current_labels.pop(label_idx)
                self.deleted_count += 1
                print(f"Deleted label {label_idx}: {deleted_label}")
                
                # Redraw
                vis = self.draw_labels()
                cv2.imshow("Label Editor", vis)
    
    def reset_frame(self):
        """Reset current frame to original labels"""
        self.current_labels = self.original_labels.copy()
        print(f"Reset to {len(self.current_labels)} original labels")
    
    def run(self):
        """Main interactive loop"""
        cv2.namedWindow("Label Editor")
        cv2.setMouseCallback("Label Editor", self.mouse_callback)
        
        self.load_frame()
        
        while True:
            vis = self.draw_labels()
            cv2.imshow("Label Editor", vis)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                self.save_labels()
                print("\nSaving and quitting...")
                break
            
            elif key == ord('d') or key == 83:  # D or Right arrow
                # Save current and move to next
                self.save_labels()
                if self.current_idx < len(self.image_files) - 1:
                    self.current_idx += 1
                    self.load_frame()
                else:
                    print("Already at last frame")
            
            elif key == ord('a') or key == 81:  # A or Left arrow
                # Save current and move to previous
                self.save_labels()
                if self.current_idx > 0:
                    self.current_idx -= 1
                    self.load_frame()
                else:
                    print("Already at first frame")
            
            elif key == ord('s'):  # S
                self.save_labels()
            
            elif key == ord('r'):  # R
                self.reset_frame()
        
        cv2.destroyAllWindows()
        print(f"\n✅ Total labels deleted: {self.deleted_count}")


def main():
    ap = argparse.ArgumentParser(description="Interactive label editor - click to delete bad labels")
    ap.add_argument("--data_dir", required=True, help="Directory containing images/ and labels/ folders")
    args = ap.parse_args()
    
    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"
    
    if not images_dir.exists():
        raise ValueError(f"Images directory not found: {images_dir}")
    if not labels_dir.exists():
        raise ValueError(f"Labels directory not found: {labels_dir}")
    
    editor = LabelEditor(images_dir, labels_dir)
    editor.run()


if __name__ == "__main__":
    main()
