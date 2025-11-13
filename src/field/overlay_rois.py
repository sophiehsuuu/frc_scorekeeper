import argparse, json
from pathlib import Path
import cv2

def select_roi(window, img, title):
    cv2.namedWindow(window)
    vis = img.copy()
    cv2.rectangle(vis, (8, 8), (min(8+520, vis.shape[1]-8), 80), (0,0,0), -1)
    cv2.putText(vis, f"Drag ROI for: {title}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(vis, "ENTER=confirm  ESC=cancel", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
    cv2.imshow(window, vis)
    r = cv2.selectROI(window, img, fromCenter=False, showCrosshair=False)
    cv2.destroyWindow(window)
    x, y, w, h = map(int, r)
    if w == 0 or h == 0:
        raise SystemExit(f"Canceled: {title} ROI is empty.")
    return [x, y, w, h]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Same frame you used for calibration.")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", default="configs/overlays.json")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Failed to read {args.image}")

    rois = {}
    rois["clock"]      = select_roi("clock",      img, "MATCH CLOCK")
    rois["blue_score"] = select_roi("blue_score", img, "BLUE SCORE")
    rois["red_score"]  = select_roi("red_score",  img, "RED SCORE")

    Path("configs").mkdir(parents=True, exist_ok=True)
    out = {}
    try:
        with open(args.out, "r") as f: out = json.load(f)
    except Exception:
        out = {}
    out[args.layout] = rois
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[OK] wrote {args.out} under layout '{args.layout}'")
    for k,v in rois.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
