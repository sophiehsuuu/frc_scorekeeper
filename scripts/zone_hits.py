import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.config import load_rules, load_field_rois  # type: ignore  # noqa: E402


def point_in_poly(pt: Tuple[float, float], poly: Iterable[Tuple[float, float]]) -> bool:
	x, y = pt
	inside = False
	coords = list(poly)
	if len(coords) < 3:
		return False
	x0, y0 = coords[-1]
	for x1, y1 in coords:
		if ((y1 > y) != (y0 > y)) and (x < (x0 - x1) * (y - y1) / (y0 - y1 + 1e-12) + x1):
			inside = not inside
		x0, y0 = x1, y1
	return inside


def any_polygon_hit(pt: Tuple[float, float], polys: List[List[List[float]]]) -> bool:
	for poly in polys or []:
		if point_in_poly(pt, [(float(x), float(y)) for x, y in poly]):
			return True
	return False


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Compute per-frame zone membership for robots using field coordinates.")
	ap.add_argument("--tracks_field_jsonl", required=True, help="Input tracks with center_field_m (from tracks_to_field.py)")
	ap.add_argument("--rules", default=str(PROJECT_ROOT / "configs" / "2026_rules.yaml"))
	ap.add_argument("--field_rois", default=str(PROJECT_ROOT / "configs" / "2026_field_rois.yaml"))
	default_out = PROJECT_ROOT / "outputs" / "zones" / "zone_hits.csv"
	ap.add_argument("--out_csv", default=str(default_out))
	args = ap.parse_args()

	rules = load_rules(Path(args.rules))
	field = load_field_rois(Path(args.field_rois))

	# Collect roi_keys used by scoring_objects and robot_actions
	roi_keys: List[str] = []
	for so in rules.scoring_objects:
		rk = so.get("roi_key")
		if rk:
			roi_keys.append(str(rk))
	for act in rules.robot_actions:
		rk = act.get("roi_key")
		if rk:
			roi_keys.append(str(rk))
	roi_keys = sorted(set(roi_keys))

	rois = field.rois  # alliance-specific under 'blue'/'red' only

	out_path = Path(args.out_csv)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	with open(args.tracks_field_jsonl, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
		f_out.write("frame,id,team,alliance,roi_key,in_zone\n")

		for line in f_in:
			js = json.loads(line)
			frame_i = int(js["frame"])
			for t in js.get("tracks", []):
				team = t.get("team", "")
				alliance = t.get("alliance", "")
				cfm = t.get("center_field_m") or []
				if len(cfm) != 2:
					continue
				pt = (float(cfm[0]), float(cfm[1]))

				for rk in roi_keys:
					polys_lists: List[List[List[float]]] = []
					if alliance and (alliance in rois) and (rk in rois[alliance]):
						polys_lists = rois[alliance][rk].get("polygons", [])
					else:
						# No alliance on track: test both alliances' polygons
						for ally in ("blue", "red"):
							if ally in rois and rk in rois[ally]:
								polys_lists = rois[ally][rk].get("polygons", [])
								if any_polygon_hit(pt, polys_lists):
                                    # write once as in_zone if hit either side
									f_out.write(f"{frame_i},{t['id']},{team},{alliance},{rk},1\n")
									break
						else:
							# neither alliance has the roi key
							continue
						# if we already wrote due to hit, skip normal write
						if any_polygon_hit(pt, polys_lists):
							continue
					in_zone = 1 if any_polygon_hit(pt, polys_lists) else 0
					f_out.write(f"{frame_i},{t['id']},{team},{alliance},{rk},{in_zone}\n")

	print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
	main()


