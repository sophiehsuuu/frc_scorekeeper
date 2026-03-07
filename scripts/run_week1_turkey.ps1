# Full pipeline for week1final1 on Turkey field
# Run from project root: frc_scorekeeper_starter
# Requires: team lineup (will prompt if outputs/identity/week1final1_teams.json missing)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path (Join-Path $root "raw\week1final1.mp4"))) {
    Write-Error "Video not found: $root\raw\week1final1.mp4"
}
Set-Location $root

# Step 0: Extract frame for homography (already done; re-run to refresh)
# python scripts/extract_frame.py --video raw/week1final1.mp4 --time_s 30 --out raw/week1final1_frame.png

# Optional: Refine homography (interactive - click 4 field corners)
# python src/field/homography_clicker.py --image raw/week1final1_frame.png --layout turkey --view top_fullfield --out configs/cameras.json
# Then: python scripts/create_field_rois_from_cameras.py --layout turkey --view top_fullfield --cameras configs/cameras.json --template configs/2026_field_rois.yaml --out configs/turkey_field_rois.yaml

# One pipeline: detection -> tracking -> bind (interactive) -> events + summary
python scripts/run_pipeline_dual_model.py `
  --match_id week1final1 `
  --video raw/week1final1.mp4 `
  --cameras configs/cameras.json `
  --layout turkey `
  --view top_fullfield `
  --rois configs/turkey_field_rois.yaml `
  --rules configs/2026_rules.yaml

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Done. Events: outputs/events/week1final1.jsonl, Summary: outputs/metrics/week1final1_summary.csv"
