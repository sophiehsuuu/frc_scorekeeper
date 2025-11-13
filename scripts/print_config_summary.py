import sys
from pathlib import Path

# Ensure we can import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.config import (  # type: ignore  # noqa: E402
	ConfigError,
	load_cameras_json,
	load_field_rois,
	load_overlays,
	load_rules,
)


def main() -> None:
	try:
		rules_path = PROJECT_ROOT / "configs" / "2025_rules.yaml"
		rules = load_rules(rules_path)

		field_path = PROJECT_ROOT / rules.rois_file
		field = load_field_rois(field_path)

		overlays_path = PROJECT_ROOT / "configs" / "overlays.json"
		over = load_overlays(overlays_path, rules.camera_layout)

		cameras_path = PROJECT_ROOT / "configs" / "cameras.json"
		cam = load_cameras_json(cameras_path, rules.camera_layout, rules.camera_view)

		print("=== Config Summary ===")
		print(f"Layout/View:     {rules.camera_layout} / {rules.camera_view}")
		print(f"Field size (m):  {field.field_size_m[0]} x {field.field_size_m[1]}")
		print(f"Frame size:      field={field.camera.frame_size}  cameras.json={cam.frame_size}")
		print(f"Video rect:      {field.camera.video_rect or 'full frame'}")
		print("Homography (row 1):", [round(x, 6) for x in field.camera.homography[0]])

		print("Overlays [x,y,w,h]:")
		for k in ("clock", "blue_score", "red_score"):
			print(f"  {k}: {over[k]}")

		print("Periods:")
		for p in rules.periods:
			print(f"  {p.name}: {p.start_s} → {p.end_s} (grace={p.grace_s})")

		# Collect roi_keys referenced by rules
		def collect_roi_keys() -> list[str]:
			keys: list[str] = []
			for so in rules.scoring_objects:
				rk = so.get("roi_key")
				if rk:
					keys.append(str(rk))
			for act in rules.robot_actions:
				rk = act.get("roi_key")
				if rk:
					keys.append(str(rk))
			return sorted(set(keys))

		print("ROI keys referenced by rules:", ", ".join(collect_roi_keys()))
		print("\nOK.")

	except ConfigError as e:
		print("[config error]", e)
		raise SystemExit(2)


if __name__ == "__main__":
	main()


