# src/field/homography_clicker.py
# Usage (top panel, full image or with --video_rect crop):
#   python src/field/homography_clicker.py \
#       --image data/raw/einstein_frame.png \
#       --layout einstein_reefscapes \
#       --view top_fullfield \
#       --video_rect 0 0 1152 440
#
# Keys:
#   [Enter]=finish (after all required clicks)  [u]=undo  [r]=reset  [q]=quit
#
# Tips:
#   - By default we guide you through 4 corners of the field in order:
#       1) bottom-left  2) bottom-right  3) top-right  4) top-left
#   - You can change field size with --field_w/--field_h (meters).
#   - If you want to supply your own step-by-step prompts, set --anchor_plan custom
#     and provide a JSON file with names & default coords via --anchor_json.

import argparse, json, os
from pathlib import Path

import cv2
import numpy as np

PIX_POINTS = []   # (x, y) in image/crop space

DEFAULT_ANCHORS = [
    # (human_prompt, default_field_xy)
    ("Click #1: bottom-left field corner (top panel)", (0.00, 0.00)),
    ("Click #2: bottom-right field corner (top panel)", (16.46, 0.00)),
    ("Click #3: top-right field corner (top panel)",   (16.46, 8.23)),
    ("Click #4: top-left field corner (top panel)",    (0.00, 8.23)),
]

def draw_help(img, pts, next_msg=""):
    out = img.copy()

    # already-clicked points
    for i, (x, y) in enumerate(pts):
        cv2.circle(out, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(out, f"{i+1}", (x+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

    # header panel
    cv2.rectangle(out, (8, 8), (min(8+680, out.shape[1]-8), 112), (0,0,0), -1)
    lines = [
        "CLICK guided anchors in order.",
        "[Enter]=finish  [u]=undo  [r]=reset  [q]=quit",
        next_msg if next_msg else ""
    ]
    for i, t in enumerate(lines):
        cv2.putText(out, t, (16, 30 + 24*i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65 if i == 2 else 0.6,
                    (255,255,255) if i < 2 else (0,255,255), 1, cv2.LINE_AA)
    return out


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        PIX_POINTS.append((x, y))


def compute_homography(px_pts, field_pts):
    px = np.array(px_pts, dtype=np.float32)
    fp = np.array(field_pts, dtype=np.float32)
    if len(px) != len(fp) or len(px) < 4:
        raise ValueError("Need at least 4 corresponding points with equal counts.")
    H, mask = cv2.findHomography(px, fp, cv2.RANSAC, 3.0)
    return H, mask


def preview_homography(img, H, grid_step=1.0, field_w=16.46, field_h=8.23):
    """Draw a meter grid projected back to image for sanity."""
    xs = np.arange(0, field_w + 1e-6, grid_step)
    ys = np.arange(0, field_h + 1e-6, grid_step)

    def proj_field_to_img(pts):
        pts = np.asarray(pts, dtype=np.float32)
        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
        homo = np.hstack([pts, ones])
        Hinv = np.linalg.inv(H)
        t = (Hinv @ homo.T).T
        t = t[:, :2] / t[:, 2:3]
        return t

    vis = img.copy()
    # verticals
    for x in xs:
        line = np.column_stack([np.full_like(ys, x), ys])
        ip = proj_field_to_img(line).astype(int)
        for i in range(len(ip)-1):
            cv2.line(vis, tuple(ip[i]), tuple(ip[i+1]), (0,255,255), 1)
    # horizontals
    for y in ys:
        line = np.column_stack([xs, np.full_like(xs, y)])
        ip = proj_field_to_img(line).astype(int)
        for i in range(len(ip)-1):
            cv2.line(vis, tuple(ip[i]), tuple(ip[i+1]), (255,200,0), 1)
    return vis


def save_cameras_json(out_path, layout, view, video_rect, H, frame_size):
    out = {}
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            try:
                out = json.load(f)
            except json.JSONDecodeError:
                out = {}
    if layout not in out:
        out[layout] = {}
    out[layout]["frame_size"] = frame_size
    out[layout].setdefault("fps", 60)

    H_list = [[float(x) for x in row] for row in H]
    out[layout][view] = {
        "video_rect": video_rect,
        "homography": H_list,
        "usage": "reef + barge scoring"
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[OK] wrote homography to {out_path} under {layout}/{view}")


def load_anchor_plan(args):
    """
    Returns a list of (prompt, default_xy) tuples.
    If --anchor_plan custom and --anchor_json provided, load from JSON like:
      {"anchors":[{"prompt":"...", "x":0.0, "y":0.0}, ...]}
    """
    if args.anchor_plan == "custom":
        if not args.anchor_json:
            raise SystemExit("--anchor_plan custom requires --anchor_json")
        with open(args.anchor_json, "r") as f:
            js = json.load(f)
        anchors = []
        for i, a in enumerate(js.get("anchors", []), 1):
            prompt = a.get("prompt", f"Click #{i}: anchor")
            anchors.append((prompt, (float(a["x"]), float(a["y"]))))
        if len(anchors) < 4:
            raise SystemExit("Custom anchor plan needs at least 4 anchors.")
        return anchors
    else:
        # default: corners in order BL -> BR -> TR -> TL
        # but adapt to field size if user changed --field_w/--field_h
        bl = (0.0, 0.0)
        br = (args.field_w, 0.0)
        tr = (args.field_w, args.field_h)
        tl = (0.0, args.field_h)
        return [
            ("Click #1: bottom-left field corner (top panel)", bl),
            ("Click #2: bottom-right field corner (top panel)", br),
            ("Click #3: top-right field corner (top panel)", tr),
            ("Click #4: top-left field corner (top panel)", tl),
        ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to a paused broadcast frame (PNG/JPG).")
    ap.add_argument("--layout", required=True, help="Key under which to save (e.g., einstein_reefscapes).")
    ap.add_argument("--view", required=True, help="Subkey (e.g., top_fullfield).")
    ap.add_argument("--video_rect", nargs=4, type=int, default=None,
                    help="x y w h crop inside the frame for this view (default: full image).")
    ap.add_argument("--field_w", type=float, default=16.46, help="Field width in meters (X).")
    ap.add_argument("--field_h", type=float, default=8.23, help="Field height in meters (Y).")
    ap.add_argument("--anchor_plan", choices=["corners","custom"], default="corners",
                    help="Guided sequence of points to click.")
    ap.add_argument("--anchor_json", default=None,
                    help="JSON file with anchors if --anchor_plan custom.")
    ap.add_argument("--out", default="configs/cameras.json")
    args = ap.parse_args()

    anchors = load_anchor_plan(args)  # [(prompt, (x,y)), ...]

    img0 = cv2.imread(args.image)
    if img0 is None:
        raise SystemExit(f"Failed to read image: {args.image}")

    H_img, W_img = img0.shape[:2]
    if args.video_rect is None:
        x, y, w, h = 0, 0, W_img, H_img
    else:
        x, y, w, h = args.video_rect
    crop = img0[y:y+h, x:x+w].copy()
    frame_size = [W_img, H_img]

    cv2.namedWindow("click anchors")
    cv2.setMouseCallback("click anchors", on_mouse)

    msg = anchors[len(PIX_POINTS)][0] if len(PIX_POINTS) < len(anchors) else "All anchors clicked. Press [Enter]."
    while True:
        # update prompt based on how many clicks we have
        if len(PIX_POINTS) < len(anchors):
            msg = anchors[len(PIX_POINTS)][0]
        else:
            msg = "All anchors clicked. Press [Enter] to continue."

        vis = draw_help(crop, PIX_POINTS, msg)
        cv2.imshow("click anchors", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('u') and PIX_POINTS:
            PIX_POINTS.pop()
        elif k == ord('r'):
            PIX_POINTS.clear()
        elif k == 13:  # Enter
            if len(PIX_POINTS) >= 4:
                # allow finishing early if user only wants 4 points
                break
        elif k == ord('q'):
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    # Collect field coords (with defaults shown and editable)
    print("\nEnter FIELD coordinates (meters) for each clicked point, in the SAME order.")
    print("Press Enter to accept the default shown in [brackets].  Format:  x y")
    field_pts = []
    for i, (px, py) in enumerate(PIX_POINTS):
        default_xy = anchors[i][1] if i < len(anchors) else (0.0, 0.0)
        default_str = f"{default_xy[0]:.3f} {default_xy[1]:.3f}"
        while True:
            s = input(f"Field coords for point #{i+1} (pixel=({px},{py})) [{default_str}]: ").strip()
            if not s:
                fx, fy = default_xy
                field_pts.append((fx, fy))
                break
            try:
                fx, fy = map(float, s.split())
                field_pts.append((fx, fy))
                break
            except Exception:
                print("  -> Please enter two numbers: x y (or press Enter to keep default)")

    H, mask = compute_homography(PIX_POINTS, field_pts)
    print("\nHomography (3x3):")
    np.set_printoptions(precision=6, suppress=True)
    print(H)

    prev = preview_homography(crop, H, grid_step=1.0, field_w=args.field_w, field_h=args.field_h)
    cv2.imshow("homography preview (grid overlaid)", prev)
    print("Close the preview window to save.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    save_cameras_json(args.out, args.layout, args.view, [x, y, w, h], H, frame_size)


if __name__ == "__main__":
    main()
