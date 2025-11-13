import argparse, json, re, time
from pathlib import Path
import cv2, pytesseract

# If Tesseract isn't on PATH, uncomment and set this:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def load_overlays(path, layout):
    with open(path, "r") as f:
        js = json.load(f)
    if layout not in js:
        raise SystemExit(f"Layout '{layout}' not found in {path}. Run overlay_rois.py first.")
    rois = js[layout]
    for k in ["clock","blue_score","red_score"]:
        if k not in rois:
            raise SystemExit(f"Missing ROI '{k}' in {path} for layout '{layout}'.")
    return rois

def ocr_digits(img, whitelist="0123456789:"):
    """Try normal and inverted threshold; return best-looking digits."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    best_text = ""
    best_score = -1

    for inv in (False, True):
        mode = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        th = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)[1]
        txt = pytesseract.image_to_string(
            th, config=f"--psm 7 -c tessedit_char_whitelist={whitelist}"
        ).strip()
        score = sum(ch.isdigit() for ch in txt)
        if score > best_score:
            best_score = score
            best_text = txt
    return best_text

def parse_clock(s):
    m = re.search(r"(\d{1,2}):(\d{2})", s or "")
    return f"{int(m.group(1))}:{m.group(2)}" if m else None

def parse_int(s):
    m = re.search(r"(\d{1,3})", s or "")
    return int(m.group(1)) if m else None

def draw_roi(frame, rect, label, value, color, thick=2):
    x,y,w,h = rect
    cv2.rectangle(frame, (x,y), (x+w, y+h), color, thick)
    pad = 6
    text = f"{label}: {value if value is not None else '??'}"
    (tw,th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    box_y = max(0, y - th - pad*2)
    cv2.rectangle(frame, (x, box_y), (x+tw+pad*2, box_y+th+pad*2), (0,0,0), -1)
    cv2.putText(frame, text, (x+pad, box_y+th+pad),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to match video (mp4).")
    ap.add_argument("--overlays", default="configs/overlays.json")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--stride", type=int, default=2, help="OCR every N frames.")
    ap.add_argument("--show_scale", type=float, default=1.0, help="Resize preview window.")
    ap.add_argument("--save_csv", default="", help="Optional: path to save a csv of changes.")
    args = ap.parse_args()

    rois = load_overlays(args.overlays, args.layout)
    r_clock = rois["clock"]; r_blue = rois["blue_score"]; r_red = rois["red_score"]

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    out_csv = None
    if args.save_csv:
        Path(args.save_csv).parent.mkdir(parents=True, exist_ok=True)
        out_csv = open(args.save_csv, "w", encoding="utf-8")
        out_csv.write("frame,clock,blue,red,event\n")

    last_clock = last_blue = last_red = None
    frame_i = 0
    t0 = time.time()

    print("[Controls] q: quit   space: pause/play   s: save frame")

    paused = False
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok: break
            frame_i += 1
        else:
            # show same frame while paused
            pass

        # Only OCR every N frames (but draw boxes every frame)
        need_ocr = (frame_i % args.stride == 0) or paused

        clock_val = last_clock
        blue_val  = last_blue
        red_val   = last_red
        event = ""

        if need_ocr:
            def crop(r):
                x,y,w,h=r; return frame[y:y+h, x:x+w]

            clock_txt = ocr_digits(crop(r_clock), "0123456789:")
            blue_txt  = ocr_digits(crop(r_blue),  "0123456789")
            red_txt   = ocr_digits(crop(r_red),   "0123456789")

            clock_val = parse_clock(clock_txt)
            blue_val  = parse_int(blue_txt)
            red_val   = parse_int(red_txt)

            # Highlight changes
            if blue_val is not None and blue_val != last_blue:
                event += f"BLUE+{blue_val - (last_blue or 0)} "
                last_blue = blue_val
            if red_val is not None and red_val != last_red:
                event += f"RED+{red_val - (last_red or 0)} "
                last_red = red_val
            if clock_val is not None and clock_val != last_clock:
                last_clock = clock_val

            if out_csv and event:
                out_csv.write(f"{frame_i},{clock_val},{blue_val},{red_val},{event.strip()}\n")

        # Draw overlays (green if changed this step, grey otherwise)
        c_blue = (0, 255, 0) if "BLUE+" in event else (180, 180, 180)
        c_red  = (0, 255, 0) if "RED+" in event  else (180, 180, 180)
        c_clk  = (0, 255, 255) if clock_val != last_clock else (180,180,180)

        draw_roi(frame, r_clock, "CLOCK", clock_val, (0, 255, 255))
        draw_roi(frame, r_blue,  "BLUE",  blue_val,  c_blue)
        draw_roi(frame, r_red,   "RED",   red_val,   c_red)

        # FPS (rough)
        dt = max(1e-6, time.time() - t0); t0 = time.time()
        cv2.putText(frame, f"frame {frame_i}   stride={args.stride}",
                    (12, frame.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

        # Show
        if args.show_scale != 1.0:
            frame_show = cv2.resize(frame, None, fx=args.show_scale, fy=args.show_scale)
        else:
            frame_show = frame
        cv2.imshow("OCR Preview", frame_show)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):  # pause/play
            paused = not paused
        elif key == ord('s'):
            base_out = Path(__file__).resolve().parents[1] / "outputs" / "frames"
            base_out.mkdir(parents=True, exist_ok=True)
            out_path = str(base_out / f"ocr_preview_{frame_i}.png")
            cv2.imwrite(out_path, frame)
            print(f"[saved] {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    if out_csv: out_csv.close()
    print("[done]")

if __name__ == "__main__":
    main()