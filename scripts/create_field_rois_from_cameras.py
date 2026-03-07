"""
Create a field ROIs YAML for a layout by taking the camera block from cameras.json
and the ROI polygons from a template ROIs file (e.g. 2026_field_rois.yaml).
Use this after running the homography clicker for a new field so that layout has
valid homography in cameras.json.

Usage:
  python scripts/create_field_rois_from_cameras.py --layout turkey --view top_fullfield --cameras configs/cameras.json --template configs/2026_field_rois.yaml --out configs/turkey_field_rois.yaml
"""
import argparse
import json
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description="Create field ROIs YAML from cameras.json + template")
    ap.add_argument("--layout", required=True, help="Layout key in cameras.json (e.g. turkey)")
    ap.add_argument("--view", default="top_fullfield", help="View key under layout")
    ap.add_argument("--cameras", required=True, help="configs/cameras.json")
    ap.add_argument("--template", required=True, help="Template ROIs YAML (e.g. 2026_field_rois.yaml)")
    ap.add_argument("--out", required=True, help="Output ROIs YAML path")
    args = ap.parse_args()

    cam_path = Path(args.cameras)
    if not cam_path.exists():
        raise SystemExit(f"Cameras file not found: {cam_path}")

    with open(cam_path, "r", encoding="utf-8") as f:
        cameras = json.load(f)

    if args.layout not in cameras:
        raise SystemExit(f"Layout '{args.layout}' not found in {cam_path}. Run homography_clicker first with --layout {args.layout}.")

    layout_data = cameras[args.layout]
    if args.view not in layout_data:
        raise SystemExit(f"View '{args.view}' not found under layout '{args.layout}' in {cam_path}.")

    view_data = layout_data[args.view]
    if "homography" not in view_data:
        raise SystemExit(f"Layout '{args.layout}' / view '{args.view}' has no homography. Run homography_clicker first.")

    frame_size = layout_data.get("frame_size", view_data.get("frame_size"))
    if not frame_size or len(frame_size) != 2:
        raise SystemExit(f"frame_size must be [w, h] in {cam_path} for layout '{args.layout}'.")

    video_rect = view_data.get("video_rect")
    if not video_rect or len(video_rect) != 4:
        video_rect = [0, 0, int(frame_size[0]), int(frame_size[1])]

    template_path = Path(args.template)
    if not template_path.exists():
        raise SystemExit(f"Template not found: {template_path}")

    with open(template_path, "r", encoding="utf-8") as f:
        template = yaml.safe_load(f) or {}

    if "rois" not in template:
        raise SystemExit(f"Template {template_path} must contain 'rois'.")

    config = {
        "coords_mode": template.get("coords_mode", "field_meters"),
        "field_size_m": template.get("field_size_m", {"x": 16.54, "y": 8.07}),
        "camera": {
            "layout": args.layout,
            "view": args.view,
            "frame_size": [int(frame_size[0]), int(frame_size[1])],
            "video_rect": [int(video_rect[0]), int(video_rect[1]), int(video_rect[2]), int(video_rect[3])],
            "homography": view_data["homography"],
        },
        "rois": template["rois"],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Created {out_path} for layout={args.layout} view={args.view}")


if __name__ == "__main__":
    main()
