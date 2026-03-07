"""
Bind FRC team numbers to robot track IDs.

--bind_on tracks (default): Need --tracks. Assign track ID -> team (checkpoints or playback).
  The pipeline (run_pipeline_dual_model.py) runs this automatically after tracking.

--bind_on detections: Assign team to each detection box; saves to detection_bindings JSON.
  Two sub-modes:
    (V1) Without --detections_file: runs robot.pt at every L press. Detections can be at
         any video frame, but if that frame has no track later the binding may be unused.
    (V2) With --detections_file <detections.jsonl>: loads saved detections from the JSONL.
         On L press, snaps to the nearest frame in that file and uses those detections.
         After running ByteTrack on the SAME detections file, every binding is guaranteed
         to have a matching track. Run resolve_detection_bindings.py afterwards.

Step 1 (popup): asks for the 6 team numbers (Red 1-3, Blue 1-3).
Step 2: binding UI (detections or tracks, checkpoints or playback).

Usage:
  # Bind on tracks (playback – pipeline runs this by default)
  python scripts/bind_teams_checkpoints.py --tracks outputs/tracks/week1final1.jsonl --video raw/week1final1.mp4 --match_id week1final1 --mode playback

  # Correct binding: watch video (tracks + team overlay), press L to relabel
  python scripts/bind_teams_checkpoints.py --tracks outputs/tracks/week1final1.jsonl --video raw/week1final1.mp4 --match_id week1final1 --mode correct

  # V2 detections-first: bind on saved detection file (guaranteed frame alignment with tracker)
  python scripts/bind_teams_checkpoints.py --video raw/week1final1.mp4 --match_id week1final1 --bind_on detections --detections_file outputs/detections/week1final1.jsonl
"""
import argparse
import bisect
import json
import os
import sys
import io
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from utils.video import VideoReader  # type: ignore  # noqa: E402
from ultralytics import YOLO  # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# Popup helpers
# ---------------------------------------------------------------------------

def _tk_photoimage_from_bgr(img_bgr, max_w: int = 880, max_h: int = 520):
    """Convert a BGR numpy array to a tkinter PhotoImage (no PIL required)."""
    import tkinter as tk
    h, w = img_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
    # Write to a temp PNG then let tkinter read it (supports PNG in Tk 8.6+)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    cv2.imwrite(tmp.name, img_bgr)
    photo = tk.PhotoImage(file=tmp.name)
    os.unlink(tmp.name)
    return photo


def ask_teams_popup(prefill_red: List[str] = None,
                    prefill_blue: List[str] = None) -> Optional[Dict[str, List[str]]]:
    """
    Show a popup with 6 text fields for team numbers.
    Returns {"red": ["1234","5678","9012"], "blue": [...]} or None if cancelled.
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError:
        return None

    result: Dict[str, List[str]] = {}
    root = tk.Tk()
    root.title("Team Lineup")
    root.resizable(False, False)

    w, h = 320, 290
    root.update_idletasks()
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")

    tk.Label(root, text="Enter the 6 team numbers for this match",
             font=("Arial", 11, "bold"), pady=8).pack()

    frame = tk.Frame(root)
    frame.pack(padx=20, pady=4)

    entries: Dict[str, tk.Entry] = {}
    pr = list(prefill_red or ["", "", ""])
    pb = list(prefill_blue or ["", "", ""])

    for i, (label, key, color, prefill) in enumerate([
        ("Red 1:",  "r1", "#cc0000", pr[0]),
        ("Red 2:",  "r2", "#cc0000", pr[1]),
        ("Red 3:",  "r3", "#cc0000", pr[2]),
        ("Blue 1:", "b1", "#0000cc", pb[0]),
        ("Blue 2:", "b2", "#0000cc", pb[1]),
        ("Blue 3:", "b3", "#0000cc", pb[2]),
    ]):
        tk.Label(frame, text=label, fg=color, width=10, anchor="e").grid(
            row=i, column=0, padx=6, pady=4)
        e = tk.Entry(frame, width=14)
        e.insert(0, prefill)
        e.grid(row=i, column=1, padx=6, pady=4)
        entries[key] = e

    cancelled = [False]

    def on_ok() -> None:
        red_vals  = [entries[k].get().strip() for k in ("r1", "r2", "r3")]
        blue_vals = [entries[k].get().strip() for k in ("b1", "b2", "b3")]
        if not all(red_vals) or not all(blue_vals):
            messagebox.showerror("Missing teams", "Please fill in all 6 team numbers.")
            return
        result["red"]  = red_vals
        result["blue"] = blue_vals
        root.destroy()

    def on_cancel() -> None:
        cancelled[0] = True
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_cancel)
    btn = tk.Frame(root)
    btn.pack(pady=10)
    tk.Button(btn, text="OK",     width=10, command=on_ok,
              bg="#28a745", fg="white", font=("Arial", 10, "bold")).pack(side="left", padx=8)
    tk.Button(btn, text="Cancel", width=10, command=on_cancel).pack(side="left", padx=8)
    root.lift()
    root.focus_force()
    root.mainloop()

    return None if (cancelled[0] or not result) else result


def ask_teams_terminal(prefill_red=None, prefill_blue=None) -> Optional[Dict[str, List[str]]]:
    """Fallback terminal input for team lineup."""
    print("\n=== TEAM LINEUP ===")
    print("Enter 3 team numbers comma-separated, e.g.  1234,5678,9012")
    try:
        red_s  = input("Red teams:  ").strip()
        blue_s = input("Blue teams: ").strip()
    except KeyboardInterrupt:
        print("\n[ABORT]")
        return None
    red_vals  = [v.strip() for v in red_s.split(",")  if v.strip()]
    blue_vals = [v.strip() for v in blue_s.split(",") if v.strip()]
    if len(red_vals) != 3 or len(blue_vals) != 3:
        print("[ERROR] Need exactly 3 Red and 3 Blue team numbers.")
        return None
    return {"red": red_vals, "blue": blue_vals}


def _team_menubutton(parent, var, teams: Dict[str, List[str]], default: str = "— skip —", width: int = 12):
    """Menubutton with menu: skip (black), red teams (red text), blue teams (blue text). Displayed value uses same color."""
    import tkinter as tk
    red_list = teams.get("red") or []
    blue_list = teams.get("blue") or []

    def fg_for(val: str) -> str:
        if val in red_list:
            return "#cc0000"
        if val in blue_list:
            return "#0000cc"
        return "black"

    current = var.get() if var.get() else default
    mb = tk.Menubutton(parent, text=current, width=width, relief="raised", anchor="w", fg=fg_for(current))
    menu = tk.Menu(mb, tearoff=0)

    def set_val(val: str) -> None:
        var.set(val)
        mb["text"] = val
        mb["fg"] = fg_for(val)

    menu.add_command(label="— skip —", command=lambda: set_val("— skip —"))
    for t in red_list:
        menu.add_command(label=t, foreground="#cc0000", command=lambda t=t: set_val(t))
    for t in blue_list:
        menu.add_command(label=t, foreground="#0000cc", command=lambda t=t: set_val(t))
    mb["menu"] = menu
    return mb


def show_checkpoint_popup(
    img_bgr,
    active_ids: List[int],
    teams: Dict[str, List[str]],
    checkpoint_label: str,
    prefill: Optional[Dict[str, Dict[str, str]]] = None,
    orphan_detections: Optional[List[Tuple[int, int, int, int, float]]] = None,
) -> Optional[Tuple[Dict[str, Dict[str, str]], List[Dict]]]:
    """
    Show a popup with:
      - the video frame (with robot boxes) on the left
      - a dropdown per robot ID (green boxes with track IDs)
      - optional: dropdowns for "No track 1", "No track 2" (cyan boxes with no track)

    prefill: optional {"red": {"3": "9483"}, "blue": {...}} to pre-fill track assignment.
    orphan_detections: optional list of (x1,y1,x2,y2,conf) for detections with no matching track; user can label these too.
    Returns (mapping, orphan_bindings) or None if skipped. orphan_bindings = [{"xyxy": [x1,y1,x2,y2], "team": "1234"}, ...].
    """
    try:
        import tkinter as tk
    except ImportError:
        return None

    result: Dict[str, Dict[str, str]] = {}
    orphan_bindings: List[Dict] = []
    cancelled = [False]
    orphans = orphan_detections or []

    root = tk.Tk()
    root.title(f"Checkpoint {checkpoint_label} — Assign Teams to Robot IDs")

    photo = _tk_photoimage_from_bgr(img_bgr)
    img_lbl = tk.Label(root, image=photo, bd=2, relief="sunken")
    img_lbl.grid(row=0, column=0, rowspan=40, padx=8, pady=8, sticky="n")

    right = tk.Frame(root, padx=12)
    right.grid(row=0, column=1, sticky="n", pady=8)

    tk.Label(right, text=f"Checkpoint: {checkpoint_label}",
             font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 6))
    tk.Label(right, text="Red:  " + "  ".join(teams["red"]),
             fg="#cc0000", font=("Arial", 9)).pack(anchor="w")
    tk.Label(right, text="Blue: " + "  ".join(teams["blue"]),
             fg="#0000cc", font=("Arial", 9)).pack(anchor="w", pady=(0, 10))
    tk.Label(right, text="For each robot ID (green), pick its team number\n(leave '— skip —' if unsure):",
             justify="left", wraplength=220).pack(anchor="w", pady=(0, 8))

    combos: Dict[int, tk.StringVar] = {}
    for rid in active_ids:
        row = tk.Frame(right)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=f"ID {rid}:", width=8, anchor="e", font=("Arial", 10)).pack(side="left")
        default_val = "— skip —"
        if prefill:
            for ally in ("red", "blue"):
                if str(rid) in (prefill.get(ally) or {}):
                    default_val = prefill[ally][str(rid)]
                    break
        var = tk.StringVar(value=default_val)
        _team_menubutton(row, var, teams, default=default_val, width=12).pack(side="left", padx=4)
        combos[rid] = var

    orphan_combos: List[tk.StringVar] = []
    if orphans:
        tk.Label(right, text="Detections with no track (cyan boxes):\nAssign team so the system can link them to tracks.",
                 justify="left", wraplength=220, fg="#555").pack(anchor="w", pady=(12, 4))
        for i in range(len(orphans)):
            row = tk.Frame(right)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=f"No track {i + 1}:", width=10, anchor="e", font=("Arial", 10)).pack(side="left")
            var = tk.StringVar(value="— skip —")
            _team_menubutton(row, var, teams, default="— skip —", width=12).pack(side="left", padx=4)
            orphan_combos.append(var)

    def on_ok() -> None:
        for rid, var in combos.items():
            val = var.get()
            if val == "— skip —":
                continue
            if val in teams["red"]:
                result.setdefault("red",  {})[str(rid)] = val
            else:
                result.setdefault("blue", {})[str(rid)] = val
        for i, var in enumerate(orphan_combos):
            val = var.get()
            if val == "— skip —" or i >= len(orphans):
                continue
            x1, y1, x2, y2, _ = orphans[i]
            alliance = "red" if val in teams["red"] else "blue"
            orphan_bindings.append({"xyxy": [int(x1), int(y1), int(x2), int(y2)], "team": val, "alliance": alliance})
        root.destroy()

    def on_skip() -> None:
        cancelled[0] = True
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_skip)

    btn = tk.Frame(right)
    btn.pack(pady=14)
    tk.Button(btn, text="OK",   width=9, command=on_ok,
              bg="#28a745", fg="white", font=("Arial", 10, "bold")).pack(side="left", padx=6)
    tk.Button(btn, text="Skip", width=9, command=on_skip).pack(side="left", padx=6)

    root.lift()
    root.focus_force()
    root.mainloop()

    return None if cancelled[0] else (result, orphan_bindings)


def show_detection_binding_popup(
    img_bgr,
    det_boxes: List[Tuple[int, int, int, int, float]],
    teams: Dict[str, List[str]],
    checkpoint_label: str,
) -> Optional[List[Dict]]:
    """
    Popup: assign team to each detection box (no track IDs). Red/blue team numbers in colored dropdown.
    Returns [{"xyxy": [x1,y1,x2,y2], "team": "9483"}, ...] for each box assigned, or None if skipped.
    """
    try:
        import tkinter as tk
    except ImportError:
        return None

    if not det_boxes:
        return None

    result: List[Dict] = []
    cancelled = [False]

    root = tk.Tk()
    root.title(f"Checkpoint {checkpoint_label} — Assign team to each detection (binding before tracking)")

    photo = _tk_photoimage_from_bgr(img_bgr)
    img_lbl = tk.Label(root, image=photo, bd=2, relief="sunken")
    img_lbl.grid(row=0, column=0, rowspan=40, padx=8, pady=8, sticky="n")

    right = tk.Frame(root, padx=12)
    right.grid(row=0, column=1, sticky="n", pady=8)

    tk.Label(right, text=f"Checkpoint: {checkpoint_label}",
             font=("Arial", 11, "bold")).pack(anchor="w", pady=(0, 6))
    tk.Label(right, text="Red:  " + "  ".join(teams["red"]), fg="#cc0000", font=("Arial", 9)).pack(anchor="w")
    tk.Label(right, text="Blue: " + "  ".join(teams["blue"]), fg="#0000cc", font=("Arial", 9)).pack(anchor="w", pady=(0, 10))
    tk.Label(right, text="Assign team to each detection. Run tracking after; bindings will map to track IDs.",
             justify="left", wraplength=220).pack(anchor="w", pady=(0, 8))

    combos: List[tk.StringVar] = []
    for i in range(len(det_boxes)):
        row = tk.Frame(right)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=f"Detection {i + 1}:", width=12, anchor="e", font=("Arial", 10)).pack(side="left")
        var = tk.StringVar(value="— skip —")
        _team_menubutton(row, var, teams, default="— skip —", width=12).pack(side="left", padx=4)
        combos.append(var)

    def on_ok() -> None:
        for i, var in enumerate(combos):
            val = var.get()
            if val == "— skip —":
                continue
            x1, y1, x2, y2, _ = det_boxes[i]
            result.append({"xyxy": [int(x1), int(y1), int(x2), int(y2)], "team": val})
        root.destroy()

    def on_skip() -> None:
        cancelled[0] = True
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_skip)
    btn = tk.Frame(right)
    btn.pack(pady=14)
    tk.Button(btn, text="OK", width=9, command=on_ok,
              bg="#28a745", fg="white", font=("Arial", 10, "bold")).pack(side="left", padx=6)
    tk.Button(btn, text="Skip", width=9, command=on_skip).pack(side="left", padx=6)
    root.lift()
    root.focus_force()
    root.mainloop()

    return None if cancelled[0] else result


# ---------------------------------------------------------------------------
# Track / video helpers
# ---------------------------------------------------------------------------

def load_detections_by_frame(
    detections_jsonl: Path,
) -> Dict[int, List[Tuple[int, int, int, int, float]]]:
    """Load robot detections from a dual_model_infer.py JSONL into {frame_num: [(x1,y1,x2,y2,conf), ...]}."""
    by_frame: Dict[int, List[Tuple[int, int, int, int, float]]] = {}
    with open(detections_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            frame = int(data.get("frame_num", 0))
            robots = [
                (
                    int(d["xyxy"][0]), int(d["xyxy"][1]),
                    int(d["xyxy"][2]), int(d["xyxy"][3]),
                    float(d.get("confidence", 0.0)),
                )
                for d in data.get("detections", [])
                if d.get("class_name", "").lower() == "robot" and d.get("xyxy")
            ]
            if robots:
                by_frame[frame] = robots
    return by_frame


def load_tracks_by_frame(tracks_jsonl: Path) -> Dict[int, List[Dict]]:
    by_frame: Dict[int, List[Dict]] = {}
    with open(tracks_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            frame = int(js["frame"])
            by_frame[frame] = js.get("tracks", []) or []
    return by_frame


def compute_checkpoints(duration_s: float, num: int = 5) -> List[float]:
    out = {round(7.0, 2)}
    if duration_s > 0:
        fracs = [0.20, 0.40, 0.60, 0.80] if num >= 5 else [
            0.15 + i * (0.70 / max(1, num - 2)) for i in range(max(0, num - 1))
        ]
        for f in fracs:
            out.add(round(max(0.0, f * duration_s), 2))
    return sorted(out)


def draw_tracks(img, tracks: List[Dict]) -> None:
    for tr in tracks:
        x1, y1, x2, y2 = tr["xyxy"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {tr['id']}"
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_tracks_with_teams(
    img, tracks: List[Dict],
    binding: Dict[str, Dict[str, str]],
    teams: Dict[str, List[str]],
) -> None:
    """Draw track boxes with team number; red alliance in red, blue in blue, unbound in green."""
    red_set = set(teams.get("red") or [])
    blue_set = set(teams.get("blue") or [])
    for tr in tracks:
        tid = str(tr["id"])
        x1, y1, x2, y2 = tr["xyxy"]
        team = None
        color_bgr = (0, 255, 0)  # green = unbound
        if (binding.get("red") or {}).get(tid):
            team = binding["red"][tid]
            color_bgr = (0, 0, 255)  # BGR red
        elif (binding.get("blue") or {}).get(tid):
            team = binding["blue"][tid]
            color_bgr = (255, 0, 0)  # BGR blue
        label = f"ID {tid}: {team}" if team else f"ID {tid}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 2)
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def draw_detection_boxes(img, det_boxes: List[Tuple[int, int, int, int, float]], color=(255, 255, 0)) -> None:
    """Draw raw YOLO/robot.pt detection boxes (no track ID). So binding popup always shows detections."""
    for (x1, y1, x2, y2, conf) in det_boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{conf:.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, f"{conf:.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_detection_boxes_with_indices(img, det_boxes: List[Tuple[int, int, int, int, float]], color=(255, 255, 0)) -> None:
    """Draw detection boxes labeled as Detection 1, 2, 3... for binding UI."""
    for i, (x1, y1, x2, y2, conf) in enumerate(det_boxes):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"D{i + 1}"
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_no_track_indices(img, det_boxes: List[Tuple[int, int, int, int, float]], color=(255, 255, 0)) -> None:
    """Draw detection boxes (no track) labeled N1, N2... so user can match to popup."""
    for i, (x1, y1, x2, y2, _) in enumerate(det_boxes):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"N{i + 1}"
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def parse_rect_xyxy(s: str) -> Optional[Tuple[int, int, int, int]]:
    try:
        parts = [int(v.strip()) for v in s.split(",")]
        if len(parts) != 4:
            return None
        x1, y1, x2, y2 = parts
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None
    except Exception:
        return None


def _scale_for_display(img, max_w: int = 1280, max_h: int = 800):
    """Scale image to fit within max_w x max_h for display."""
    h, w = img.shape[:2]
    if w <= max_w and h <= max_h:
        return img
    scale = min(max_w / w, max_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def run_playback_bind(
    video_path: str,
    tracks_path: Path,
    tr_by_frame: Dict[int, List[Dict]],
    teams: Dict[str, List[str]],
    binding: Dict[str, Dict[str, str]],
    out_path: Path,
    robot_model,
    rect_gate: Optional[Tuple[int, int, int, int]],
    args,
) -> None:
    """
    Video playback mode: play video, press L at any frame to show detections
    and open the binding popup (assign track IDs to teams).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0
    paused = False
    show_detections = True

    print("\n=== Playback binding ===")
    print("  [Space] Pause / Play")
    print("  [L]     Show detections and bind at this frame (assign IDs to teams)")
    print("  [D]     Toggle detection boxes overlay")
    print("  [Q]     Quit and save binding")
    print()

    cv2.namedWindow("Bind teams (L=label here, Space=pause, Q=quit)", cv2.WINDOW_NORMAL)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read first frame.")
        cap.release()
        return

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if total_frames > 0 and frame_idx >= total_frames - 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue
                break
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # Get tracks for this frame
        tracks = [tr for tr in tr_by_frame.get(frame_idx, [])
                  if tr.get("class_name", "").lower() == "robot"]
        if rect_gate:
            rx1, ry1, rx2, ry2 = rect_gate
            tracks = [tr for tr in tracks
                      if rx1 <= 0.5 * (tr["xyxy"][0] + tr["xyxy"][2]) <= rx2
                      and ry1 <= 0.5 * (tr["xyxy"][1] + tr["xyxy"][3]) <= ry2]
        if args.min_conf > 0.0:
            tracks = [tr for tr in tracks
                      if float(tr.get("conf", 0.0)) >= args.min_conf]

        display = frame.copy()
        if show_detections and tracks:
            draw_tracks(display, tracks)

        t_s = frame_idx / fps if fps > 0 else 0.0
        cv2.putText(display, f"t={t_s:.1f}s  frame={frame_idx}  [L]abel (IDs + no-track) [Space] [D]etect [Q]uit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        vis = _scale_for_display(display)
        cv2.imshow("Bind teams (L=label here, Space=pause, Q=quit)", vis)

        wait_ms = 0 if paused else max(1, int(1000 / (fps or 30)))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break
        if key == ord(" "):
            paused = not paused
            continue
        if key == ord("d") or key == ord("D"):
            show_detections = not show_detections
            continue
        if key == ord("l") or key == ord("L"):
            # Bind at this frame: run robot.pt, get tracks (current or nearest frame), match to detections
            img = frame.copy()
            det_results = robot_model.predict(
                source=img,
                conf=args.conf_robot,
                imgsz=args.imgsz,
                iou=args.iou,
                max_det=args.max_det_robot,
                verbose=False,
            )
            det_boxes: List[Tuple[int, int, int, int, float]] = []
            if det_results and det_results[0].boxes is not None:
                for box in det_results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf.item())
                    det_boxes.append((int(x1), int(y1), int(x2), int(y2), conf))

            # If no tracks at this frame (e.g. stride), use nearest frame that has tracks so we get dropdowns
            tracks_for_bind = tracks
            if not tracks_for_bind and tr_by_frame:
                keys = sorted(tr_by_frame.keys())
                pos = bisect.bisect_left(keys, frame_idx)
                cands: List[int] = []
                if pos < len(keys):
                    cands.append(keys[pos])
                if pos > 0:
                    cands.append(keys[pos - 1])
                if cands:
                    nearest_frame = min(cands, key=lambda k: abs(k - frame_idx))
                    tracks_for_bind = [tr for tr in tr_by_frame.get(nearest_frame, [])
                                       if tr.get("class_name", "").lower() == "robot"]
                    if rect_gate:
                        rx1, ry1, rx2, ry2 = rect_gate
                        tracks_for_bind = [tr for tr in tracks_for_bind
                                           if rx1 <= 0.5 * (tr["xyxy"][0] + tr["xyxy"][2]) <= rx2
                                           and ry1 <= 0.5 * (tr["xyxy"][1] + tr["xyxy"][3]) <= ry2]
                    if tracks_for_bind:
                        print(f"[INFO] Frame {frame_idx} has no tracks; using tracks from frame {nearest_frame} for dropdowns")

            # Always draw robot.pt detections (cyan)
            draw_detection_boxes(img, det_boxes, color=(255, 255, 0))

            matched_tracks: List[Dict] = []
            if tracks_for_bind and det_boxes:
                # Match tracks to YOLO boxes: by IoU when track boxes are from same frame, else by position (left-to-right)
                if tracks == tracks_for_bind:
                    # Same frame: IoU match
                    for tr in tracks_for_bind:
                        tbox = tuple(tr["xyxy"])
                        best_iou = 0.0
                        best_box = None
                        for db in det_boxes:
                            iou = iou_xyxy(tbox, db[:4])
                            if iou > best_iou:
                                best_iou = iou
                                best_box = db
                        if best_box and best_iou >= 0.3:
                            x1, y1, x2, y2, _ = best_box
                            tr_copy = dict(tr)
                            tr_copy["xyxy"] = [x1, y1, x2, y2]
                            matched_tracks.append(tr_copy)
                else:
                    # Tracks from another frame: assign by position (sort by center x)
                    def box_center_x(b: Tuple) -> float:
                        return (b[0] + b[2]) / 2.0
                    sorted_det = sorted(enumerate(det_boxes), key=lambda p: box_center_x(p[1]))
                    sorted_tr = sorted(tracks_for_bind, key=lambda t: (t["xyxy"][0] + t["xyxy"][2]) / 2.0)
                    for i, (_, db) in enumerate(sorted_det):
                        if i >= len(sorted_tr):
                            break
                        tr = sorted_tr[i]
                        x1, y1, x2, y2, _ = db
                        tr_copy = dict(tr)
                        tr_copy["xyxy"] = [x1, y1, x2, y2]
                        matched_tracks.append(tr_copy)

            # Overlay track IDs (green) so user sees which box is which ID in the dropdowns
            draw_tracks(img, matched_tracks)
            active_ids = sorted(int(tr["id"]) for tr in matched_tracks)

            # Detections with no matching track (cyan boxes without green ID): user can label so we can link to tracks later
            unmatched_detections: List[Tuple[int, int, int, int, float]] = []
            for db in det_boxes:
                used = any(
                    iou_xyxy(db[:4], tuple(tr["xyxy"])) >= 0.3
                    for tr in matched_tracks
                )
                if not used:
                    unmatched_detections.append(db)
            # Sort left-to-right so "No track 1", "No track 2" match visual order
            unmatched_detections.sort(key=lambda b: (b[0] + b[2]) / 2.0)
            if unmatched_detections:
                draw_no_track_indices(img, unmatched_detections, color=(255, 255, 0))

            label = f"~{t_s:.1f}s (frame {frame_idx})"
            print(f"[INFO] Binding at {label} — IDs: {active_ids}" + (
                f" — {len(unmatched_detections)} detection(s) with no track (label as No track 1, 2…)" if unmatched_detections else ""
            ))

            out = show_checkpoint_popup(img, active_ids, teams, label, orphan_detections=unmatched_detections or None)
            if out is not None:
                mapping, orphan_bindings = out
                for ally in ("red", "blue"):
                    for k, v in (mapping.get(ally) or {}).items():
                        binding.setdefault(ally, {})[str(k)] = str(v)
                if orphan_bindings:
                    binding.setdefault("orphan_bindings_by_frame", {})[str(frame_idx)] = orphan_bindings
                out_path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
                print(f"      Saved → {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    out_path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
    print(f"\n[OK] Team binding saved → {out_path}")


def run_playback_bind_detections(
    video_path: str,
    teams: Dict[str, List[str]],
    detection_bindings_path: Path,
    robot_model,
    args,
) -> None:
    """
    Bind on raw detections first (no tracks). Play video, press L to assign team to each
    detection box. Saves to detection_bindings JSON. (Resolving to track IDs is not in the default pipeline.)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0
    paused = False

    # Load existing bindings if any
    detection_bindings: List[Dict] = []
    if detection_bindings_path.exists():
        try:
            data = json.loads(detection_bindings_path.read_text(encoding="utf-8"))
            detection_bindings = data.get("bindings", [])
        except Exception:
            pass

    print("\n=== Binding on DETECTIONS (run tracking after, then resolve) ===")
    print("  [Space] Pause / Play")
    print("  [L]     Show detections and assign team to each box (Detection 1, 2, ...)")
    print("  [Q]     Quit and save detection bindings")
    print()

    cv2.namedWindow("Bind detections (L=label, Space=pause, Q=quit)", cv2.WINDOW_NORMAL)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read first frame.")
        cap.release()
        return

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if total_frames > 0 and frame_idx >= total_frames - 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue
                break
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        t_s = frame_idx / fps if fps > 0 else 0.0

        display = frame.copy()
        cv2.putText(display, f"t={t_s:.1f}s  frame={frame_idx}  [L]abel [Space] [Q]uit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        vis = _scale_for_display(display)
        cv2.imshow("Bind detections (L=label, Space=pause, Q=quit)", vis)

        wait_ms = 0 if paused else max(1, int(1000 / (fps or 30)))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break
        if key == ord(" "):
            paused = not paused
            continue
        if key == ord("l") or key == ord("L"):
            img = frame.copy()
            det_results = robot_model.predict(
                source=img,
                conf=args.conf_robot,
                imgsz=args.imgsz,
                iou=args.iou,
                max_det=args.max_det_robot,
                verbose=False,
            )
            det_boxes: List[Tuple[int, int, int, int, float]] = []
            if det_results and det_results[0].boxes is not None:
                for box in det_results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf.item())
                    det_boxes.append((int(x1), int(y1), int(x2), int(y2), conf))

            draw_detection_boxes_with_indices(img, det_boxes, color=(255, 255, 0))
            label = f"~{t_s:.1f}s (frame {frame_idx})"
            assigned = show_detection_binding_popup(img, det_boxes, teams, label)
            if assigned:
                for item in assigned:
                    detection_bindings.append({
                        "frame": frame_idx,
                        "xyxy": item["xyxy"],
                        "team": item["team"],
                    })
                detection_bindings_path.parent.mkdir(parents=True, exist_ok=True)
                out_data = {"teams": teams, "bindings": detection_bindings}
                detection_bindings_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
                print(f"      Saved {len(assigned)} bindings → {detection_bindings_path}")

    cap.release()
    cv2.destroyAllWindows()
    detection_bindings_path.parent.mkdir(parents=True, exist_ok=True)
    out_data = {"teams": teams, "bindings": detection_bindings}
    detection_bindings_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\n[OK] Detection bindings saved → {detection_bindings_path}")
    print("      Detection bindings saved. Default pipeline uses bind-on-tracks; use --bind_on tracks for full flow.")


def run_playback_bind_detections_from_file(
    video_path: str,
    teams: Dict[str, List[str]],
    detection_bindings_path: Path,
    detections_by_frame: Dict[int, List[Tuple[int, int, int, int, float]]],
) -> None:
    """
    V2: Bind on saved detections from a JSONL file. On L press, the UI snaps to the
    nearest frame present in the detection file and shows those detections. Every
    labeled detection is therefore guaranteed to have a matching track when ByteTrack
    runs on the same detection file.

    Saves detection_bindings.json (same format as V1) so resolve_detection_bindings.py
    can produce team_binding.json.
    """
    import bisect as _bisect

    frames_sorted = sorted(detections_by_frame.keys())
    if not frames_sorted:
        print("[ERROR] No robot detections found in the detections file.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0
    paused = False

    detection_bindings: List[Dict] = []
    if detection_bindings_path.exists():
        try:
            data = json.loads(detection_bindings_path.read_text(encoding="utf-8"))
            detection_bindings = data.get("bindings", [])
        except Exception:
            pass

    print("\n=== V2: Binding on saved detections (guaranteed frame alignment with tracker) ===")
    print(f"  Detection file contains {len(frames_sorted)} frames with robot detections.")
    print("  [Space]  Pause / Play")
    print("  [L]      Snap to nearest detection-file frame, assign teams")
    print("  [Q]      Quit and save")
    print()

    cv2.namedWindow("Bind detections-from-file (L=label, Space=pause, Q=quit)", cv2.WINDOW_NORMAL)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read first frame.")
        cap.release()
        return

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if total_frames > 0 and frame_idx >= total_frames - 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue
                break
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        t_s = frame_idx / fps if fps > 0 else 0.0

        display = frame.copy()
        cv2.putText(
            display,
            f"t={t_s:.1f}s  frame={frame_idx}  [L]abel (from detection file) [Space] [Q]uit",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )
        vis = _scale_for_display(display)
        cv2.imshow("Bind detections-from-file (L=label, Space=pause, Q=quit)", vis)

        wait_ms = 0 if paused else max(1, int(1000 / (fps or 30)))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break
        if key == ord(" "):
            paused = not paused
            continue
        if key == ord("l") or key == ord("L"):
            # Snap to nearest detection-file frame
            pos = _bisect.bisect_left(frames_sorted, frame_idx)
            cands: List[int] = []
            if pos < len(frames_sorted):
                cands.append(frames_sorted[pos])
            if pos > 0:
                cands.append(frames_sorted[pos - 1])
            if not cands:
                print("[INFO] No detection frames available.")
                continue
            snap_frame = min(cands, key=lambda k: abs(k - frame_idx))
            det_boxes = detections_by_frame[snap_frame]

            # Seek video to the snapped frame so the image matches the detections
            cap.set(cv2.CAP_PROP_POS_FRAMES, snap_frame)
            ret2, snap_img = cap.read()
            if not ret2:
                snap_img = frame.copy()
            # Restore position so playback continues naturally
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

            img = snap_img.copy()
            draw_detection_boxes_with_indices(img, det_boxes, color=(255, 255, 0))
            snap_t = snap_frame / fps if fps > 0 else 0.0
            label = f"~{snap_t:.1f}s (frame {snap_frame})"
            print(f"[INFO] Binding at detection-file frame {snap_frame} — {len(det_boxes)} robot(s)")

            assigned = show_detection_binding_popup(img, det_boxes, teams, label)
            if assigned:
                for item in assigned:
                    detection_bindings.append({
                        "frame": snap_frame,
                        "xyxy": item["xyxy"],
                        "team": item["team"],
                    })
                detection_bindings_path.parent.mkdir(parents=True, exist_ok=True)
                out_data = {"teams": teams, "bindings": detection_bindings}
                detection_bindings_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
                print(f"      Saved {len(assigned)} binding(s) → {detection_bindings_path}")

    cap.release()
    cv2.destroyAllWindows()
    detection_bindings_path.parent.mkdir(parents=True, exist_ok=True)
    out_data = {"teams": teams, "bindings": detection_bindings}
    detection_bindings_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\n[OK] Detection bindings saved → {detection_bindings_path}")
    print("      Next: run ByteTrack on the same detection file, then resolve_detection_bindings.py")


def run_playback_correct(
    video_path: str,
    tracks_path: Path,
    tr_by_frame: Dict[int, List[Dict]],
    teams: Dict[str, List[str]],
    binding: Dict[str, Dict[str, str]],
    out_path: Path,
    rect_gate: Optional[Tuple[int, int, int, int]],
    args,
) -> None:
    """
    Correction mode: play video with track+team overlay (red/blue by alliance).
    Press L to open the same binding popup and relabel track IDs at this frame; saves to team_binding.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0
    paused = False

    print("\n=== Correct team binding (watch video, press L to relabel at current frame) ===")
    print("  [Space] Pause / Play")
    print("  [L]     Open binding popup to change team for track IDs at this frame")
    print("  [Q]     Quit and save")
    print()

    cv2.namedWindow("Correct binding (L=relabel, Space=pause, Q=quit)", cv2.WINDOW_NORMAL)

    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Could not read first frame.")
        cap.release()
        return

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                if total_frames > 0 and frame_idx >= total_frames - 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    continue
                break
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        tracks = [tr for tr in tr_by_frame.get(frame_idx, [])
                  if tr.get("class_name", "").lower() == "robot"]
        if rect_gate:
            rx1, ry1, rx2, ry2 = rect_gate
            tracks = [tr for tr in tracks
                      if rx1 <= 0.5 * (tr["xyxy"][0] + tr["xyxy"][2]) <= rx2
                      and ry1 <= 0.5 * (tr["xyxy"][1] + tr["xyxy"][3]) <= ry2]
        if args.min_conf > 0.0:
            tracks = [tr for tr in tracks
                      if float(tr.get("conf", 0.0)) >= args.min_conf]

        display = frame.copy()
        draw_tracks_with_teams(display, tracks, binding, teams)
        t_s = frame_idx / fps if fps > 0 else 0.0
        cv2.putText(display, f"t={t_s:.1f}s  frame={frame_idx}  [L] relabel [Space] [Q]uit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        vis = _scale_for_display(display)
        cv2.imshow("Correct binding (L=relabel, Space=pause, Q=quit)", vis)

        wait_ms = 0 if paused else max(1, int(1000 / (fps or 30)))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break
        if key == ord(" "):
            paused = not paused
            continue
        if key == ord("l") or key == ord("L"):
            if not tracks:
                print("[INFO] No robot tracks at this frame.")
                continue
            img = frame.copy()
            draw_tracks_with_teams(img, tracks, binding, teams)
            active_ids = sorted(int(tr["id"]) for tr in tracks)
            label = f"~{t_s:.1f}s (frame {frame_idx}) — correct"
            print(f"[INFO] Correcting at {label} — IDs: {active_ids}")
            out = show_checkpoint_popup(img, active_ids, teams, label, prefill=binding)
            if out is not None:
                mapping, _ = out
                for rid in active_ids:
                    binding.setdefault("red", {}).pop(str(rid), None)
                    binding.setdefault("blue", {}).pop(str(rid), None)
                for ally in ("red", "blue"):
                    for k, v in (mapping.get(ally) or {}).items():
                        binding.setdefault(ally, {})[str(k)] = str(v)
                out_path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
                print(f"      Saved → {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    out_path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
    print(f"\n[OK] Team binding saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Bind team numbers to track IDs or to raw detections.")
    ap.add_argument("--tracks", "--tracks_jsonl", dest="tracks", default="",
                    help="Tracks JSONL (required for --bind_on tracks; omit for --bind_on detections)")
    ap.add_argument("--video", required=True, help="Video path")
    ap.add_argument("--match_id", default="",
                    help="Match ID (default: stem of --tracks filename)")
    ap.add_argument("--out_json", default="",
                    help="Output binding JSON (default: outputs/identity/team_binding.json)")
    ap.add_argument("--bind_on", choices=["tracks", "detections"], default="tracks",
                    help="tracks=bind track IDs to teams (need --tracks). detections=bind raw detections first, run tracking after, then resolve.")
    ap.add_argument("--detections_file", default="",
                    help="(V2, --bind_on detections only) Path to saved detections JSONL. "
                         "When set, L snaps to the nearest frame in this file instead of running robot.pt live. "
                         "Guarantees every binding has a matching track when ByteTrack runs on the same file.")
    ap.add_argument("--mode", choices=["checkpoints", "playback", "correct"], default="checkpoints",
                    help="checkpoints=popup at fixed timestamps; playback=play video, press L to bind; correct=watch video with team overlay, press L to relabel")
    ap.add_argument("--skip_checkpoints", action="store_true",
                    help="Only save team lineup; skip checkpoint frame binding")
    ap.add_argument("--timestamps", default="",
                    help="Comma-separated checkpoint timestamps in seconds")
    ap.add_argument("--num_checkpoints", type=int, default=5)
    ap.add_argument("--min_conf", type=float, default=0.0)
    ap.add_argument("--rect", default="",
                    help="Optional XYXY region filter 'x1,y1,x2,y2'")
    # Robot model used *only* for clean labeling overlays at checkpoints
    ap.add_argument("--robot_model", default="robot.pt",
                    help="Robot detection model path used for labeling UI (default robot.pt)")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="Robot model inference size for labeling (try 1280 for distant robots)")
    ap.add_argument("--conf_robot", type=float, default=0.4,
                    help="Robot confidence threshold for labeling overlays")
    ap.add_argument("--iou", type=float, default=0.5,
                    help="NMS IoU threshold for labeling detections")
    ap.add_argument("--max_det_robot", type=int, default=12,
                    help="Max robot detections per frame for labeling")
    args = ap.parse_args()

    tracks_path = Path(args.tracks) if args.tracks.strip() else None
    match_id    = args.match_id.strip() or (tracks_path.stem if tracks_path else "")
    out_path    = (Path(args.out_json) if args.out_json.strip()
                   else PROJECT_ROOT / "outputs" / "identity" / "team_binding.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Bind on DETECTIONS first: no tracks needed. Then run tracking, then resolve.
    # ------------------------------------------------------------------
    if args.bind_on == "detections":
        if not match_id:
            match_id = Path(args.video).stem
            print(f"[INFO] Using match_id from video stem: {match_id}")
        lineup_path = PROJECT_ROOT / "outputs" / "identity" / f"{match_id}_teams.json"
        prefill_red = prefill_blue = []
        if lineup_path.exists():
            try:
                ex = json.loads(lineup_path.read_text(encoding="utf-8"))
                prefill_red = [str(t) for t in (ex.get("red") or [])]
                prefill_blue = [str(t) for t in (ex.get("blue") or [])]
            except Exception:
                pass
        print("[INFO] Opening team lineup popup…")
        teams = ask_teams_popup(prefill_red, prefill_blue)
        if teams is None:
            teams = ask_teams_terminal(prefill_red, prefill_blue)
        if teams is None:
            print("[ABORT] No team lineup entered.")
            sys.exit(1)
        lineup_path.parent.mkdir(parents=True, exist_ok=True)
        lineup_path.write_text(json.dumps(teams, indent=2), encoding="utf-8")
        print(f"[OK] Lineup saved → {lineup_path}")
        try:
            robot_model = YOLO(args.robot_model)
        except Exception as e:
            print(f"[ERROR] Failed to load robot model '{args.robot_model}': {e}")
            sys.exit(1)
        detection_bindings_path = PROJECT_ROOT / "outputs" / "identity" / f"{match_id}_detection_bindings.json"

        if args.detections_file.strip():
            # V2: load detections from saved JSONL for guaranteed frame alignment
            det_file = Path(args.detections_file)
            if not det_file.exists():
                print(f"[ERROR] --detections_file not found: {det_file}")
                sys.exit(1)
            print(f"[INFO] V2 mode: loading detections from {det_file}")
            detections_by_frame = load_detections_by_frame(det_file)
            if not detections_by_frame:
                print("[ERROR] No robot detections found in the detections file.")
                sys.exit(1)
            run_playback_bind_detections_from_file(
                args.video, teams, detection_bindings_path, detections_by_frame
            )
        else:
            # V1: run robot.pt live at each L press
            run_playback_bind_detections(args.video, teams, detection_bindings_path, robot_model, args)
        return

    if not args.tracks.strip() or not Path(args.tracks).exists():
        print("[ERROR] --tracks required for --bind_on tracks. Provide outputs/tracks/<match>.jsonl")
        sys.exit(1)
    tracks_path = Path(args.tracks)

    # ------------------------------------------------------------------
    # STEP 1: Team lineup popup
    # ------------------------------------------------------------------
    lineup_path = PROJECT_ROOT / "outputs" / "identity" / f"{match_id}_teams.json"
    prefill_red:  List[str] = []
    prefill_blue: List[str] = []
    if lineup_path.exists():
        try:
            ex = json.loads(lineup_path.read_text(encoding="utf-8"))
            prefill_red  = [str(t) for t in (ex.get("red")  or [])]
            prefill_blue = [str(t) for t in (ex.get("blue") or [])]
        except Exception:
            pass

    print("[INFO] Opening team lineup popup…")
    teams = ask_teams_popup(prefill_red, prefill_blue)
    if teams is None:
        teams = ask_teams_terminal(prefill_red, prefill_blue)
    if teams is None:
        print("[ABORT] No team lineup entered.")
        sys.exit(1)

    lineup_path.parent.mkdir(parents=True, exist_ok=True)
    lineup_path.write_text(json.dumps(teams, indent=2), encoding="utf-8")
    print(f"[OK] Lineup saved → {lineup_path}")
    print(f"     Red:  {teams['red']}")
    print(f"     Blue: {teams['blue']}")

    if args.skip_checkpoints:
        print("[INFO] --skip_checkpoints: done.")
        return

    # ------------------------------------------------------------------
    # STEP 2: Binding (checkpoints or playback)
    # ------------------------------------------------------------------
    binding: Dict[str, Dict[str, str]] = {"blue": {}, "red": {}}
    if out_path.exists():
        try:
            binding = json.loads(out_path.read_text(encoding="utf-8")) or binding
        except Exception:
            pass

    tr_by_frame = load_tracks_by_frame(tracks_path)
    rect_gate: Optional[Tuple[int, int, int, int]] = (
        parse_rect_xyxy(args.rect.strip()) if args.rect.strip() else None
    )

    try:
        robot_model = YOLO(args.robot_model)
    except Exception as e:  # pragma: no cover - runtime environment dependent
        print(f"[ERROR] Failed to load robot model '{args.robot_model}': {e}")
        sys.exit(1)

    if args.mode == "playback":
        run_playback_bind(
            args.video, tracks_path, tr_by_frame, teams, binding, out_path,
            robot_model, rect_gate, args,
        )
        return

    if args.mode == "correct":
        run_playback_correct(
            args.video, tracks_path, tr_by_frame, teams, binding, out_path,
            rect_gate, args,
        )
        return

    # Checkpoint mode: popup at fixed timestamps
    with VideoReader(args.video) as vr:
        assert vr.info is not None
        fps        = vr.info.fps
        nf         = vr.info.frame_count
        duration_s = (nf / fps) if nf > 0 else 0.0

        if args.timestamps.strip():
            checkpoints: List[float] = [float(p.strip())
                                        for p in args.timestamps.split(",")
                                        if p.strip()]
            if not checkpoints:
                checkpoints = compute_checkpoints(duration_s, args.num_checkpoints)
        else:
            checkpoints = compute_checkpoints(duration_s, args.num_checkpoints)

        for t in checkpoints:
            target = max(0, int(round(t * fps)))
            frame  = target
            if frame not in tr_by_frame and tr_by_frame:
                keys = sorted(tr_by_frame.keys())
                pos  = bisect.bisect_left(keys, frame)
                cands: List[int] = []
                if pos < len(keys): cands.append(keys[pos])
                if pos > 0:         cands.append(keys[pos - 1])
                frame = min(cands, key=lambda k: abs(k - frame)) if cands else -1
            if frame < 0:
                continue

            img = None
            for i, fr in vr.frames():
                if i == frame:
                    img = fr.copy()
                    break
            if img is None:
                print(f"[WARN] Could not read frame {frame}")
                continue

            # Tracks from ByteTrack (IDs we will ultimately bind to)
            tracks = [tr for tr in tr_by_frame.get(frame, [])
                      if tr.get("class_name", "").lower() == "robot"]
            if rect_gate:
                rx1, ry1, rx2, ry2 = rect_gate
                tracks = [tr for tr in tracks
                          if rx1 <= 0.5*(tr["xyxy"][0]+tr["xyxy"][2]) <= rx2
                          and ry1 <= 0.5*(tr["xyxy"][1]+tr["xyxy"][3]) <= ry2]
            if args.min_conf > 0.0:
                tracks = [tr for tr in tracks
                          if float(tr.get("conf", 0.0)) >= args.min_conf]

            # ------------------------------------------------------------------
            # Fresh robot detections on the raw frame (for clean labeling)
            # ------------------------------------------------------------------
            det_results = robot_model.predict(
                source=img,
                conf=args.conf_robot,
                imgsz=args.imgsz,
                iou=args.iou,
                max_det=args.max_det_robot,
                verbose=False,
            )
            det_boxes: List[Tuple[int, int, int, int, float]] = []
            if det_results and det_results[0].boxes is not None:
                for box in det_results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf.item())
                    det_boxes.append(
                        (int(x1), int(y1), int(x2), int(y2), conf)
                    )

            # Match each track ID to the best YOLO robot detection
            matched_tracks: List[Dict] = []
            for tr in tracks:
                tbox = tuple(tr["xyxy"])  # type: ignore[arg-type]
                best_iou = 0.0
                best_box: Optional[Tuple[int, int, int, int, float]] = None
                for db in det_boxes:
                    d_xyxy = db[:4]  # type: ignore[index]
                    iou = iou_xyxy(tbox, d_xyxy)  # type: ignore[arg-type]
                    if iou > best_iou:
                        best_iou = iou
                        best_box = db
                # Require some overlap so we don't attach detections far away
                if best_box and best_iou >= 0.3:
                    x1, y1, x2, y2, _ = best_box
                    tr_copy = dict(tr)
                    tr_copy["xyxy"] = [x1, y1, x2, y2]
                    matched_tracks.append(tr_copy)

            # Draw all robot.pt detections (cyan), then track IDs (green) for matched
            draw_detection_boxes(img, det_boxes, color=(255, 255, 0))
            draw_tracks(img, matched_tracks)
            active_ids = sorted(int(tr["id"]) for tr in matched_tracks)
            label = f"~{t:.1f}s  (frame {frame})"
            print(f"[INFO] Showing checkpoint {label} — IDs: {active_ids}")

            out = show_checkpoint_popup(img, active_ids, teams, label)
            if out is None:
                print(f"[INFO] Skipped checkpoint {label}")
                continue
            mapping, _ = out
            for ally in ("red", "blue"):
                for k, v in (mapping.get(ally) or {}).items():
                    binding.setdefault(ally, {})[str(k)] = str(v)

    out_path.write_text(json.dumps(binding, indent=2), encoding="utf-8")
    print(f"\n[OK] Team binding saved → {out_path}")


if __name__ == "__main__":
    main()
