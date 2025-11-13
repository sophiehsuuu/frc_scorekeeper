import argparse, json, os
from pathlib import Path
import cv2
import numpy as np

def compute_homography(px_pts, field_pts):
    px = np.array(px_pts, np.float32)
    fp = np.array(field_pts, np.float32)
    if len(px) != len(fp) or len(px) < 4:
        raise ValueError("Need at least 4 corresponding points with equal counts (>=4).")
    H, _ = cv2.findHomography(px, fp, cv2.RANSAC, 3.0)
    return H

def draw_panel(img, pts, msg_lines):
    out = img.copy()
    # Draw clicked points
    for i, (x, y) in enumerate(pts):
        cv2.circle(out, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(out, str(i + 1), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    # Header / help box
    box_w = min(760, out.shape[1] - 16)
    cv2.rectangle(out, (8, 8), (8 + box_w, 140), (0, 0, 0), -1)
    lines = []
    if isinstance(msg_lines, str):
        lines = [msg_lines]
    elif msg_lines:
        lines = list(msg_lines)
    for i, t in enumerate(lines[:5]):
        cv2.putText(out, t, (16, 28 + 24 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65 if i == 0 else 0.6,
                    (0, 255, 255) if i == 0 else (255, 255, 255), 1, cv2.LINE_AA)
    return out

def preview_grid(img, H, field_w, field_h, step=1.0):
    xs = np.arange(0, field_w + 1e-6, step)
    ys = np.arange(0, field_h + 1e-6, step)
    vis = img.copy()
    Hinv = np.linalg.inv(H)

    def proj_field_line(pts2):
        ones = np.ones((pts2.shape[0], 1), np.float32)
        homo = np.hstack([pts2.astype(np.float32), ones])
        t = (Hinv @ homo.T).T
        t = t[:, :2] / t[:, 2:3]
        return t.astype(int)

    # Vertical (x = const)
    for x in xs:
        line = np.column_stack([np.full_like(ys, x), ys])
        p = proj_field_line(line)
        for i in range(len(p) - 1):
            cv2.line(vis, tuple(p[i]), tuple(p[i + 1]), (0, 255, 255), 1)

    # Horizontal (y = const)
    for y in ys:
        line = np.column_stack([xs, np.full_like(xs, y)])
        p = proj_field_line(line)
        for i in range(len(p) - 1):
            cv2.line(vis, tuple(p[i]), tuple(p[i + 1]), (255, 200, 0), 1)

    return vis

def select_roi_window(window_title, base_img, overlay_msg):
    cv2.namedWindow(window_title)
    cv2.imshow(window_title, draw_panel(base_img, [], overlay_msg))
    r = cv2.selectROI(window_title, base_img, fromCenter=False, showCrosshair=False)
    cv2.destroyWindow(window_title)
    x, y, w, h = map(int, r)
    if w == 0 or h == 0:
        raise SystemExit(f"Canceled: ROI width/height is zero for '{window_title}'.")
    return x, y, w, h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Paused broadcast frame (PNG/JPG).")
    ap.add_argument("--layout", required=True, help="Layout key (e.g., einstein_reefscapes).")
    ap.add_argument("--top_view", default="top_fullfield", help="View key for top panel.")
    ap.add_argument("--bottom_left_view", default="bottom_left", help="View key for bottom-left panel.")
    ap.add_argument("--bottom_right_view", default="bottom_right", help="View key for bottom-right panel.")
    ap.add_argument("--out", default="configs/cameras.json", help="Where to save cameras JSON.")
    ap.add_argument("--field_w", type=float, default=16.46, help="Field width in meters (X).")
    ap.add_argument("--field_h", type=float, default=8.23, help="Field height in meters (Y).")
    args = ap.parse_args()

    # Load image
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Failed to read image: {args.image}")
    H_img, W_img = img.shape[:2]

    # === Step 1: drag ROI for TOP panel ===
    top_msg = [
        "Drag a rectangle around the TOP field panel (wide full-field view).",
        "Make the rectangle tight to the top panel (exclude the two smaller bottom feeds).",
        "Press ENTER to confirm."
    ]
    x, y, w, h = select_roi_window("select TOP panel", img, top_msg)
    crop = img[y:y + h, x:x + w].copy()

    # === Step 2: guided corner clicks on TOP panel ===
    prompts = [
        "Click #1: Bottom-left field corner (TOP panel)",
        "Click #2: Bottom-right field corner (TOP panel)",
        "Click #3: Top-right field corner (TOP panel)",
        "Click #4: Top-left field corner (TOP panel)",
        "[Enter]=next/finish  [u]=undo  [r]=reset  [q]=quit"
    ]
    pts = []

    def on_mouse(event, px, py, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((px, py))

    cv2.namedWindow("calibrate TOP")
    cv2.setMouseCallback("calibrate TOP", on_mouse, None)

    while True:
        status = prompts[ len(pts) ] if len(pts) < 4 else "All anchors clicked. Press ENTER to continue."
        overlay = [
            "Corner picking (guided):",
            "You’ll see a prompt telling you what to click next.",
            "Click these four field geometry corners in order:",
            "1) BL  2) BR  3) TR  4) TL",
            status
        ]
        cv2.imshow("calibrate TOP", draw_panel(crop, pts, overlay))
        k = cv2.waitKey(1) & 0xFF
        if k == ord('u') and pts:
            pts.pop()
        elif k == ord('r'):
            pts.clear()
        elif k == ord('q'):
            cv2.destroyAllWindows()
            return
        elif k == 13:  # Enter
            if len(pts) >= 4:
                break

    cv2.destroyWindow("calibrate TOP")

    # === Step 3: field coordinates (defaults provided; Enter to accept) ===
    defaults = [
        (0.0, 0.0),
        (args.field_w, 0.0),
        (args.field_w, args.field_h),
        (0.0, args.field_h),
    ]
    field_pts = []
    print("\nEnter FIELD coordinates (meters) for each clicked point in the SAME order.")
    print("Press Enter to accept the default in [brackets].  Format:  x y\n")
    for i, (px, py) in enumerate(pts):
        dx, dy = defaults[i] if i < 4 else (0.0, 0.0)
        dstr = f"{dx:.3f} {dy:.3f}"
        s = input(f"Field coords for point #{i + 1} (pixel=({px},{py})) [{dstr}]: ").strip()
        if not s:
            field_pts.append((dx, dy))
        else:
            try:
                fx, fy = map(float, s.split())
            except Exception:
                print("  -> Invalid input; using default.")
                fx, fy = dx, dy
            field_pts.append((fx, fy))

    # === Step 4: compute H, preview grid ===
    H = compute_homography(pts, field_pts)
    print("\nHomography (3x3):")
    np.set_printoptions(precision=6, suppress=True)
    print(H)

    prev = preview_grid(crop, H, args.field_w, args.field_h, step=1.0)
    cv2.imshow("preview (grid overlaid)", prev)
    print("Close the preview window to save TOP view…")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Prepare JSON object
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if out_path.exists():
        try:
            data = json.load(open(out_path, "r"))
        except Exception:
            data = {}
    data.setdefault(args.layout, {})
    data[args.layout]["frame_size"] = [W_img, H_img]
    data[args.layout].setdefault("fps", 60)

    H_list = [[float(v) for v in row] for row in H]
    data[args.layout][args.top_view] = {
        "video_rect": [x, y, w, h],
        "homography": H_list,
        "usage": "reef + barge scoring"
    }

    # === Step 5: drag ROI for BOTTOM-LEFT panel ===
    bl_msg = [
        "Drag a rectangle around the BOTTOM-LEFT panel.",
        "Make the rectangle tight to the panel. Press ENTER to confirm."
    ]
    blx, bly, blw, blh = select_roi_window("select BOTTOM-LEFT panel", img, bl_msg)

    data[args.layout][args.bottom_left_view] = {
        "video_rect": [blx, bly, blw, blh],
        "roi_only": True,
        "usage": "bottom-left panel (feeder/processor, etc.)"
    }

    # === Step 6: drag ROI for BOTTOM-RIGHT panel ===
    br_msg = [
        "Drag a rectangle around the BOTTOM-RIGHT panel.",
        "Make the rectangle tight to the panel. Press ENTER to confirm."
    ]
    brx, bry, brw, brh = select_roi_window("select BOTTOM-RIGHT panel", img, br_msg)

    data[args.layout][args.bottom_right_view] = {
        "video_rect": [brx, bry, brw, brh],
        "roi_only": True,
        "usage": "bottom-right panel (feeder/processor, etc.)"
    }

    # Save JSON
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n[OK] wrote {out_path}")
    print(f"Saved views under [{args.layout}]:")
    print(f"  - {args.top_view}         video_rect = [{x}, {y}, {w}, {h}]  + homography")
    print(f"  - {args.bottom_left_view} video_rect = [{blx}, {bly}, {blw}, {blh}]  (roi_only)")
    print(f"  - {args.bottom_right_view} video_rect = [{brx}, {bry}, {brw}, {brh}]  (roi_only)")
    print("Done.")

if __name__ == "__main__":
    main()
