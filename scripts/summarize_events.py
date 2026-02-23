import csv
from pathlib import Path
from typing import Dict, Tuple

import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from utils.config import load_rules  # type: ignore  # noqa: E402


def parse_points_map(s: str) -> Dict[str, float]:
	"""
	Parse a semicolon-separated mapping like:
	'SCORE_reef_L1_trough=2;SCORE_reef_L2_branches=3;SCORE_reef_L3_branches=4;SCORE_reef_L4_branches=5;SCORE_processor=1;SCORE_net=2'
	"""
	out: Dict[str, float] = {}
	for part in (s or "").split(";"):
		part = part.strip()
		if not part:
			continue
		if "=" not in part:
			continue
		k, v = part.split("=", 1)
		try:
			out[k.strip()] = float(v.strip())
		except Exception:
			pass
	return out


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Summarize per-team scoring counts (and optional points) from events.csv")
	ap.add_argument("--events_csv", default=str(PROJECT_ROOT / "outputs" / "events" / "events.csv"))
	ap.add_argument("--out_csv", default=str(PROJECT_ROOT / "outputs" / "metrics" / "team_summary.csv"))
	ap.add_argument("--points", default="", help="Optional mapping string, e.g. 'SCORE_reef_L1_trough=2;SCORE_processor=1;SCORE_net=2'")
	ap.add_argument("--rules", default=str(PROJECT_ROOT / "configs" / "2026_rules.yaml"), help="Rules file to infer default point values when --points not provided")
	args = ap.parse_args()

	points_map = parse_points_map(args.points)
	if not points_map:
		try:
			rules = load_rules(Path(args.rules))
			# Default to teleop base_points for summary
			for so in rules.scoring_objects:
				rk = str((so.get("roi_key") or "")).strip()
				bp = so.get("base_points") or {}
				teleop_pts = float(bp.get("teleop") or 0.0)
				ev = ""
				if rk == "processor_opening":
					ev = "SCORE_processor"
				elif rk == "net_perimeter":
					ev = "SCORE_net"
				elif rk:
					ev = f"SCORE_{rk}"
				if ev:
					points_map.setdefault(ev, teleop_pts)
		except Exception:
			points_map = points_map or {}

	# Final safety fallback if rules could not be read
	if not points_map:
		points_map = {
			"SCORE_reef_L1_trough": 2.0,
			"SCORE_reef_L2_branches": 3.0,
			"SCORE_reef_L3_branches": 4.0,
			"SCORE_reef_L4_branches": 5.0,
			"SCORE_processor": 6.0,
			"SCORE_net": 4.0,
		}

	def derived_points(ev: str) -> float:
		# Heuristic mapping by event name if not in points_map
		if ev == "SCORE_processor":
			return 6.0
		if ev == "SCORE_net":
			return 4.0
		if ev.startswith("SCORE_reef_L"):
			if "_L1_" in ev:
				return 2.0
			if "_L2_" in ev:
				return 3.0
			if "_L3_" in ev:
				return 4.0
			if "_L4_" in ev:
				return 5.0
		return 0.0

	in_path = Path(args.events_csv)
	out_path = Path(args.out_csv)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	# team -> stats
	stats: Dict[str, Dict[str, float]] = {}
	# track most recent alliance seen for team
	team_alliance: Dict[str, str] = {}
	# alliance totals (include events even when team missing)
	alliance_stats: Dict[str, Dict[str, float]] = {
		"blue": {"coral_L1":0.0,"coral_L2":0.0,"coral_L3":0.0,"coral_L4":0.0,"algae_processor":0.0,"algae_net":0.0,"events":0.0,"score":0.0},
		"red": {"coral_L1":0.0,"coral_L2":0.0,"coral_L3":0.0,"coral_L4":0.0,"algae_processor":0.0,"algae_net":0.0,"events":0.0,"score":0.0},
	}

	# Pre-populate all 6 teams from binding so they appear even with zero events
	bind_path = PROJECT_ROOT / "outputs" / "identity" / "team_binding.json"
	if bind_path.exists():
		try:
			import json as _json  # local alias to avoid shadow with csv
			tb = _json.loads(bind_path.read_text(encoding="utf-8"))
			for ally in ("blue","red"):
				for _, team_num in (tb.get(ally) or {}).items():
					team = str(team_num)
					team_alliance[team] = ally
					if team not in stats:
						stats[team] = {
							"coral_L1": 0.0, "coral_L2": 0.0, "coral_L3": 0.0, "coral_L4": 0.0,
							"algae_processor": 0.0, "algae_net": 0.0,
							"events": 0.0, "score": 0.0
						}
		except Exception:
			pass

	with open(in_path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			team = (row.get("team") or "").strip()
			alliance = (row.get("alliance") or "").strip()
			if team and alliance:
				team_alliance[team] = alliance
			event = (row.get("event") or "").strip()

			if team:
				ts = stats.setdefault(team, {
					"coral_L1": 0.0, "coral_L2": 0.0, "coral_L3": 0.0, "coral_L4": 0.0,
					"algae_processor": 0.0, "algae_net": 0.0,
					"events": 0.0, "score": 0.0
				})
			else:
				ts = None  # teamless; will count in alliance only

			# classify
			if event == "SCORE_reef_L1_trough":
				if ts is not None: ts["coral_L1"] += 1
				if alliance in alliance_stats: alliance_stats[alliance]["coral_L1"] += 1
			elif event == "SCORE_reef_L2_branches":
				if ts is not None: ts["coral_L2"] += 1
				if alliance in alliance_stats: alliance_stats[alliance]["coral_L2"] += 1
			elif event == "SCORE_reef_L3_branches":
				if ts is not None: ts["coral_L3"] += 1
				if alliance in alliance_stats: alliance_stats[alliance]["coral_L3"] += 1
			elif event == "SCORE_reef_L4_branches":
				if ts is not None: ts["coral_L4"] += 1
				if alliance in alliance_stats: alliance_stats[alliance]["coral_L4"] += 1
			elif event == "SCORE_processor":
				if ts is not None: ts["algae_processor"] += 1
				if alliance in alliance_stats: alliance_stats[alliance]["algae_processor"] += 1
			elif event == "SCORE_net":
				if ts is not None: ts["algae_net"] += 1
				if alliance in alliance_stats: alliance_stats[alliance]["algae_net"] += 1

			if ts is not None: ts["events"] += 1
			if alliance in alliance_stats: alliance_stats[alliance]["events"] += 1
			pts = points_map.get(event, derived_points(event))
			if pts:
				if ts is not None: ts["score"] += pts
				if alliance in alliance_stats: alliance_stats[alliance]["score"] += pts

	with open(out_path, "w", encoding="utf-8", newline="") as f_out:
		w = csv.writer(f_out)
		w.writerow([
			"team", "alliance",
			"coral_L1", "coral_L2", "coral_L3", "coral_L4",
			"algae_processor", "algae_net",
			"total_coral", "total_algae", "events", "score"
		])
		# If score is still zero but counts exist, derive from counts as a last resort
		def score_from_counts(ts: Dict[str, float]) -> float:
			return (
				2.0 * ts["coral_L1"]
				+ 3.0 * ts["coral_L2"]
				+ 4.0 * ts["coral_L3"]
				+ 5.0 * ts["coral_L4"]
				+ 6.0 * ts["algae_processor"]
				+ 4.0 * ts["algae_net"]
			)

		for team, ts in sorted(stats.items(), key=lambda kv: kv[0]):
			total_coral = ts["coral_L1"] + ts["coral_L2"] + ts["coral_L3"] + ts["coral_L4"]
			total_algae = ts["algae_processor"] + ts["algae_net"]
			if ts["score"] == 0.0 and (total_coral > 0 or total_algae > 0):
				ts["score"] = score_from_counts(ts)
			w.writerow([
				team, team_alliance.get(team, ""),
				int(ts["coral_L1"]), int(ts["coral_L2"]), int(ts["coral_L3"]), int(ts["coral_L4"]),
				int(ts["algae_processor"]), int(ts["algae_net"]),
				int(total_coral), int(total_algae), int(ts["events"]), int(ts["score"]),
			])
		# Add alliance totals rows
		for ally in ("blue","red"):
			ts = alliance_stats[ally]
			total_coral = ts["coral_L1"] + ts["coral_L2"] + ts["coral_L3"] + ts["coral_L4"]
			total_algae = ts["algae_processor"] + ts["algae_net"]
			if ts["score"] == 0.0 and (total_coral > 0 or total_algae > 0):
				ts["score"] = score_from_counts(ts)
			w.writerow([
				f"ALLIANCE_{ally.upper()}", ally,
				int(ts["coral_L1"]), int(ts["coral_L2"]), int(ts["coral_L3"]), int(ts["coral_L4"]),
				int(ts["algae_processor"]), int(ts["algae_net"]),
				int(total_coral), int(total_algae), int(ts["events"]), int(ts["score"]),
			])

	print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
	main()


