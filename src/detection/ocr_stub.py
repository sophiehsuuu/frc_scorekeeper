"""
OCR stub / pluggable interface for bumper team-number reading.

PURPOSE
-------
This module defines the interface that returns (team_id, team_conf) and an
optional appearance embedding for a given robot crop.  It ships as a stub so the
rest of the pipeline works end-to-end without a real OCR model; swap in a real
implementation later without touching any other file.

DETECTION SCHEMA
----------------
Every detection dict consumed by Tracker.update() may carry these optional fields:

    {
        # Required (always present from dual_model_infer.py):
        "xyxy":      [x1, y1, x2, y2],   # int pixels
        "conf":      float,               # YOLO detection confidence [0,1]
        "cls_name":  str,                 # "robot" | "FUEL"

        # Optional – filled by enrich_robot_detections() below:
        "team_id":   str | None,          # team number as string, e.g. "6328"
        "team_conf": float,               # OCR confidence [0,1]; 0 means no reading
        "embedding": list[float] | None,  # 1-D appearance vector (any length)
    }

The Tracker accumulates "team_conf" per "team_id" over many frames (score summing)
and locks a track's team once the sum passes team_lock_thresh and the ratio of
best-to-second-best exceeds team_ratio_thresh.  After lock, the team only changes
if the challenger's accumulated score exceeds the locked score by team_switch_margin.

HOW TO PLUG IN A REAL MODEL
----------------------------
Replace the body of `read_team_from_crop` with your own inference:

    from my_ocr_module import OcrModel
    _model = OcrModel("path/to/bumper_ocr.pt")

    def read_team_from_crop(crop: np.ndarray) -> tuple[str | None, float]:
        return _model.predict(crop)   # returns ("6328", 0.92)

You can also populate "embedding" from a ReID backbone:

    from my_reid_module import ReidModel
    _reid = ReidModel("path/to/reid.pt")

    def embed_crop(crop: np.ndarray) -> list[float] | None:
        return _reid.embed(crop).tolist()

STUB BEHAVIOUR
--------------
With no real model installed:
- `read_team_from_crop` returns (None, 0.0) so no team_conf evidence accumulates.
- `embed_crop` returns None so ReID similarity is always 0 (neutral).
- The tracker degrades gracefully to pure IoU/distance matching.
"""

from __future__ import annotations

from typing import Optional, List
import numpy as np


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def read_team_from_crop(crop: np.ndarray) -> tuple[Optional[str], float]:
    """
    Given a BGR crop of a robot bounding box, return (team_id, confidence).

    Parameters
    ----------
    crop : np.ndarray
        H x W x 3 BGR image of the robot region.

    Returns
    -------
    team_id : str | None
        Team number as a string (e.g. "6328"), or None if OCR not available.
    confidence : float
        OCR confidence in [0, 1].  0.0 means no reading (will be ignored by tracker).

    Notes
    -----
    Replace this stub body with a real OCR model call.  The stub always returns
    (None, 0.0) so no team evidence is injected; the tracker still works via IoU.
    """
    # --- STUB: no real OCR ---
    return (None, 0.0)


def embed_crop(crop: np.ndarray) -> Optional[List[float]]:
    """
    Given a BGR crop of a robot bounding box, return a 1-D appearance embedding
    vector suitable for cosine-similarity ReID, or None if no ReID model is available.

    Parameters
    ----------
    crop : np.ndarray
        H x W x 3 BGR image of the robot region.

    Returns
    -------
    embedding : list[float] | None
        Floating-point feature vector.  None means ReID is disabled (neutral weight).

    Notes
    -----
    Replace this stub body with a real ReID backbone call.  The stub returns None
    so cosine similarity is always 0 (neutral) in the tracker association score.
    """
    # --- STUB: no real ReID ---
    return None


def enrich_robot_detections(
    frame: np.ndarray,
    detections: list[dict],
    enable_ocr: bool = False,
    enable_reid: bool = False,
) -> list[dict]:
    """
    Optionally enrich robot detections with team_id/team_conf and embedding.

    This is the main entry point called from the detection pipeline.  It iterates
    over robot detections, crops each bounding box from the frame, calls the OCR
    and/or ReID stubs, and inserts the results back into the detection dict in-place.

    Only processes entries where cls_name == "robot".  Fuel entries are left
    unchanged (team_id / embedding are meaningless for fuel balls).

    Parameters
    ----------
    frame : np.ndarray
        Full BGR video frame at the current timestep.
    detections : list[dict]
        Detection dicts in the schema described at the top of this file.
        Modified in-place to add "team_id", "team_conf", "embedding".
    enable_ocr : bool
        Set True to call read_team_from_crop on each robot detection.
    enable_reid : bool
        Set True to call embed_crop on each robot detection.

    Returns
    -------
    detections : list[dict]
        Same list with optional fields added.
    """
    if not enable_ocr and not enable_reid:
        return detections

    h, w = frame.shape[:2]

    for det in detections:
        if (det.get("cls_name") or "").lower() != "robot":
            continue

        xyxy = det.get("xyxy") or det.get("bbox")
        if xyxy is None or len(xyxy) < 4:
            continue

        x1, y1, x2, y2 = (
            max(0, int(xyxy[0])),
            max(0, int(xyxy[1])),
            min(w, int(xyxy[2])),
            min(h, int(xyxy[3])),
        )
        if x2 <= x1 or y2 <= y1:
            continue

        crop = frame[y1:y2, x1:x2]

        if enable_ocr:
            team_id, team_conf = read_team_from_crop(crop)
            det["team_id"] = team_id
            det["team_conf"] = float(team_conf)

        if enable_reid:
            emb = embed_crop(crop)
            det["embedding"] = emb

    return detections
