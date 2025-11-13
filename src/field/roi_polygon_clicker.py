import argparse, json
from pathlib import Path

import cv2
import numpy as np
import yaml

# ------------------------- Homography utils -------------------------

def compute_h_from_correspondences(pixel_pts_px, field_pts_m):
    px = np.array(pixel_pts_px, dtype=np.float32)
    fp = np.array(field_pts_m, dtype=np.float32)
    if len(px) != len(fp) or len(px) < 4:
        raise ValueError("Need >=4 pixel/field correspondences with equal counts.")
    H, _ = cv2.findHomography(px, fp, cv2.RANSAC, 3.0)
    return H

def load_camera_entry(cameras_json, layout, view=None):
    with open(cameras_json, "r", encoding="utf-8") as f:
        cams = json.load(f)

    node = cams.get(layout)
    if node is None:
        raise SystemExit(f"Layout '{layout}' not found in {cameras_json}")

    if isinstance(node, dict) and view and isinstance(node.get(view), dict):
        ent = node[view]
        frame_size = node.get("frame_size") or node.get("video_size")
        H = None
        if "homography" in ent and ent["homography"]:
            H = np.array(ent["homography"], dtype=np.float64)
        elif "pixel_points_px" in node and "field_points_m" in node:
            H = compute_h_from_correspondences(node["pixel_points_px"], node["field_points_m"])
        video_rect = ent.get("video_rect", [0, 0, frame_size[0], frame_size[1]]) if frame_size else None
        return frame_size, H, video_rect

    frame_size = node.get("video_size") or node.get("frame_size")
    H = None
    if "homography" in node:
        H = np.array(node["homography"], dtype=np.float64)
    elif "pixel_points_px" in node and "field_points_m" in node:
        H = compute_h_from_correspondences(node["pixel_points_px"], node["field_points_m"])
    video_rect = node.get("video_rect", [0, 0, frame_size[0], frame_size[1]] if frame_size else None)
    return frame_size, H, video_rect

def imgpts_to_field(pts_px, H):
    pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    homo = np.hstack([pts, ones])
    t = (H @ homo.T).T
    t = t[:, :2] / t[:, 2:3]
    return t

def field_to_norm(pts_field, field_w, field_h):
    pts = np.asarray(pts_field, dtype=np.float32)
    return np.stack([pts[:,0] / field_w, pts[:,1] / field_h], axis=1)

# ------------------------- UI -------------------------

class PolySession:
    def __init__(self, window, image):
        self.window = window
        self.img0 = image
        self.reset()

    def reset(self):
        self.polys = []
        self.cur = []
        self.msg = "L-click:add | 'u':undo | 'n':new poly | ENTER:close poly | 's':save | 'q':quit"

    def draw(self):
        vis = self.img0.copy()
        # (No black overlay — keep the view clean)
        for poly in self.polys:
            for j in range(len(poly)):
                cv2.circle(vis, tuple(poly[j]), 4, (0,255,0), -1)
                cv2.line(vis, tuple(poly[j]), tuple(poly[(j+1)%len(poly)]), (0,255,0), 2)

        for j in range(len(self.cur)):
            cv2.circle(vis, tuple(self.cur[j]), 4, (0,200,255), -1)
            if j > 0:
                cv2.line(vis, tuple(self.cur[j-1]), tuple(self.cur[j]), (0,200,255), 2)

        cv2.imshow(self.window, vis)


    def on_click(self, x, y): self.cur.append((x,y))
    def undo(self):
        if self.cur: self.cur.pop()
        elif self.polys: self.polys.pop()
    def next_poly(self):
        if len(self.cur) >= 3:
            self.polys.append(self.cur.copy()); self.cur=[]
            self.msg = f"New polygon. Count: {len(self.polys)}"
        else:
            self.msg = "Need >=3 points before starting a new polygon."
    def finish_current(self):
        if len(self.cur) >= 3:
            self.polys.append(self.cur.copy()); self.cur=[]
            self.msg = f"Closed polygon. Count: {len(self.polys)}"
        else:
            self.msg = "Need >=3 points to close polygon."

# ------------------------- Main -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--view", default="")
    ap.add_argument("--field_w", type=float, default=16.46)
    ap.add_argument("--field_h", type=float, default=8.23)
    ap.add_argument("--coords_mode", choices=["field_meters","field_norm"], default="field_meters")
    ap.add_argument("--roi_key", required=True, help="e.g., reef_L2_branches, processor_opening")
    ap.add_argument("--alliance", choices=["blue","red"], default="blue",
                    help="Save under 'blue' or 'red'. Run twice (once per side).")
    ap.add_argument("--out", default="configs/2025_field_rois.yaml")
    ap.add_argument("--crop_from_camera", action="store_true")
    args = ap.parse_args()

    frame_size, H, video_rect = load_camera_entry(args.cameras, args.layout, args.view if args.view else None)
    if H is None:
        raise SystemExit("No homography available. Provide homography or 4-pt mapping in cameras.json.")

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Failed to read image: {args.image}")

    crop_offset = (0,0)
    if args.crop_from_camera and video_rect is not None:
        x,y,w,h = map(int, video_rect)
        img = img[y:y+h, x:x+w].copy()
        crop_offset = (x,y)

    win = f"ROI clicker: {args.roi_key} ({args.alliance})"
    sess = PolySession(win, img)

    def mouse_cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            sess.on_click(x, y)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, mouse_cb)

    while True:
        sess.draw()
        k = cv2.waitKey(1) & 0xFF
        if k == ord('u'): sess.undo()
        elif k == ord('n'): sess.next_poly()
        elif k == 13: sess.finish_current()  # ENTER
        elif k == ord('s'):
            if sess.cur: sess.finish_current()
            if not sess.polys:
                sess.msg = "No polygons to save."
                continue

            field_polys = []
            for poly in sess.polys:
                pts_img = [(p[0]+crop_offset[0], p[1]+crop_offset[1]) for p in poly]
                pts_field = imgpts_to_field(pts_img, H)
                if args.coords_mode == "field_norm":
                    pts_field = field_to_norm(pts_field, args.field_w, args.field_h)
                field_polys.append([[float(a), float(b)] for a,b in pts_field])

            outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            if outp.exists():
                with open(outp, "r", encoding="utf-8") as f:
                    try: data = yaml.safe_load(f) or {}
                    except Exception: data = {}

            data.setdefault("coords_mode", args.coords_mode)
            if args.coords_mode == "field_meters":
                data["field_size_m"] = {"x": args.field_w, "y": args.field_h}
            data.setdefault("camera", {"layout": args.layout, "view": args.view if args.view else ""})
            data.setdefault("rois", {})
            data["rois"].setdefault("blue", {})
            data["rois"].setdefault("red", {})

            data["rois"][args.alliance][args.roi_key] = {"polygons": field_polys}

            with open(outp, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            sess.msg = f"Saved {len(field_polys)} polygon(s) → {args.out}  (alliance: {args.alliance})"
        elif k == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
