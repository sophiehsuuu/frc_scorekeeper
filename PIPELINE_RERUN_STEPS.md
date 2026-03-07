# Full pipeline rerun – step by step (with debug)

Run all steps from the **project root**:  
`frc_scorekeeper_starter\frc_scorekeeper_starter`  
(the folder that contains `scripts/`, `src/`, `configs/`, `outputs/`).

**At a new venue (regional):** Label the field once before running any match — **homography** (`src/field/homography_clicker.py`) and **ROIs** (template: `create_field_rois_from_cameras.py`, or draw: `scripts/draw_roi_polygons.py`). See **QUICKSTART.md** → "Regional / new field workflow". Then run the full pipeline per match with that layout and ROIs file.

---

## Step 1: (Optional) Clear old outputs for a clean run

To force a fully fresh run and avoid reusing old tracks/events:

- Delete or rename:
  - `outputs/detections/week1final1.jsonl`
  - `outputs/tracks/week1final1.jsonl`
  - `outputs/events/week1final1.jsonl`
  - `outputs/events/week1final1.csv`
  - `outputs/metrics/week1final1_summary.csv`
- Keep:
  - `outputs/identity/week1final1_teams.json` (lineup)
  - `outputs/identity/team_binding.json` if you want to reuse binding (or delete it to re-bind in Step 4).

---

## Step 2: Detection (robot + fuel)

```bash
python src/detection/dual_model_infer.py ^
  --video raw/week1final1.mp4 ^
  --robot_model robot.pt ^
  --fuel_model fuels.pt ^
  --out outputs/detections/week1final1.jsonl ^
  --stride 3 ^
  --imgsz 640
```

- **Output:** `outputs/detections/week1final1.jsonl`
- On Windows PowerShell, use backticks `` ` `` instead of `^` for line continuation.

---

## Step 3: Tracking (one line per frame)

```bash
python src/tracking/bytetrack.py ^
  --detections outputs/detections/week1final1.jsonl ^
  --out outputs/tracks/week1final1.jsonl
```

- **Output:** `outputs/tracks/week1final1.jsonl` (one line per frame).
- If you see “Tracking frame 200… 400…” and then “Tracks saved”, the fix is in effect.

---

## Step 4: Bind teams (interactive)

```bash
python scripts/bind_teams_checkpoints.py ^
  --tracks outputs/tracks/week1final1.jsonl ^
  --video raw/week1final1.mp4 ^
  --match_id week1final1 ^
  --mode playback
```

- Play the video and press **L** at a frame where a robot is visible to assign it to a team (Red/Blue + number). Assign **all 6** robots for best score attribution.
- **Q** to quit and save.
- **Output:** updates `outputs/identity/team_binding.json`.

---

## Step 5: Events + summary (with debug)

```bash
python scripts/run_events_summary_only.py ^
  --match_id week1final1 ^
  --cameras configs/cameras.json ^
  --layout turkey ^
  --view top_fullfield ^
  --rois configs/turkey_field_rois.yaml ^
  --rules configs/2026_rules.yaml
```

- **Outputs:**
  - `outputs/events/week1final1.jsonl`
  - `outputs/events/week1final1.csv`
  - `outputs/metrics/week1final1_summary.csv`
  - **Debug:** `outputs/events/week1final1_builder_debug.json` and one line of debug stats in the console.

---

## Step 6: Check why scores are low (debug)

1. **Console**  
   After Step 5 you should see a line like:
   ```text
   [debug] frames=... fuel_appearances=... hub_hits=... skipped_scored=... skipped_hub_inactive=... emitted=...
   ```

2. **Debug file**  
   Open `outputs/events/week1final1_builder_debug.json`:

   - **frames_processed** – number of track frames (should be ~1692 if stride 3).
   - **fuel_ball_appearances** – total fuel detections across frames (large if detection is working).
   - **hub_hits_total** – ball center fell inside a hub ROI (if this is tiny, homography or ROIs are wrong).
   - **skipped_already_scored** – same ball already counted (dedup).
   - **skipped_hub_inactive** – ball in hub but hub not active for that alliance (period/auto_winner); check **sample_hub_inactive** for examples.
   - **emitted** – number of SCORE_hub events (should match event count in the CSV).

3. **How to interpret**
   - **Low hub_hits_total** → ball positions in field space rarely inside hub polygons (check homography / ROIs / camera layout).
   - **High skipped_hub_inactive** → hub active logic (periods, auto_winner) is filtering many potential scores; check `configs/2026_rules.yaml` and **sample_hub_inactive** (e.g. `period`, `red_hub_active`, `blue_hub_active`).
   - **Low fuel_ball_appearances** → detection or stride is reducing fuel tracks.

---

## One-command full pipeline (no optional clear)

From project root:

```bash
python scripts/run_pipeline_dual_model.py --match_id week1final1 --video raw/week1final1.mp4 --cameras configs/cameras.json --layout turkey --view top_fullfield --rois configs/turkey_field_rois.yaml --rules configs/2026_rules.yaml
```

- This runs: lineup prompt (if needed) → detection → tracking → bind (interactive) → events + summary.
- It does **not** delete old outputs; for a fully renewed run, do Step 1 manually first, then run this command.

---

## Summary

| Step | Command / action | Main output |
|------|-------------------|-------------|
| 1 (optional) | Delete/rename old outputs under `outputs/` | Clean run |
| 2 | `dual_model_infer.py` | `outputs/detections/week1final1.jsonl` |
| 3 | `bytetrack.py` | `outputs/tracks/week1final1.jsonl` |
| 4 | `bind_teams_checkpoints.py` (L to label, Q to quit) | `outputs/identity/team_binding.json` |
| 5 | `run_events_summary_only.py` | events CSV/JSONL, summary CSV, **builder_debug.json** |
| 6 | Open `week1final1_builder_debug.json` and console debug line | Reason for low scores |
