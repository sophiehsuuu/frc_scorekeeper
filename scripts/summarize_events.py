"""
Summarize per-team and per-alliance scoring from events.csv (2026 REBUILT game).

2026 events:
  SCORE_hub         - fuel ball scored in HUB (auto=2pts, teleop=1pt)
  tower_climb       - robot climbs tower at endgame (15pts)
  leave_starting_line - robot leaves starting line in auto (3pts)
"""
import csv
import json
from pathlib import Path
from typing import Dict
import sys
import io

if sys.platform == 'win32':
	sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
	sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))


EMPTY_STATS = lambda: {
	"fuel_auto": 0.0,
	"fuel_teleop": 0.0,
	"tower_climb": 0.0,
	"leave_line": 0.0,
	"events": 0.0,
	"score": 0.0,
}

# Points per event (2026 rules)
POINTS = {
	"SCORE_hub_auto":  2.0,
	"SCORE_hub":       1.0,   # teleop default
	"tower_climb":    15.0,
	"leave_starting_line": 3.0,
}

AUTO_END_S = 20.0


def main() -> None:
	import argparse
	ap = argparse.ArgumentParser(description="Summarize per-team scoring from events.csv (2026 REBUILT)")
	ap.add_argument("--events_csv", default=str(PROJECT_ROOT / "outputs" / "events" / "events.csv"))
	ap.add_argument("--out_csv", default=str(PROJECT_ROOT / "outputs" / "metrics" / "team_summary.csv"))
	ap.add_argument("--match_id", default="", help="Match ID (e.g. week1final1). When set, only the 6 teams from outputs/identity/<match_id>_teams.json are included.")
	ap.add_argument("--rules", default=str(PROJECT_ROOT / "configs" / "2026_rules.yaml"))
	args = ap.parse_args()

	in_path = Path(args.events_csv)
	out_path = Path(args.out_csv)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	# Per-team and per-alliance stats
	stats: Dict[str, Dict[str, float]] = {}
	team_alliance: Dict[str, str] = {}
	alliance_stats: Dict[str, Dict[str, float]] = {
		"blue": EMPTY_STATS(),
		"red":  EMPTY_STATS(),
	}

	identity_dir = PROJECT_ROOT / "outputs" / "identity"

	# When --match_id is set: use only that match's lineup (6 teams). Otherwise: use team_binding + lineup file.
	if args.match_id.strip():
		lineup_path = identity_dir / f"{args.match_id.strip()}_teams.json"
		if lineup_path.exists():
			try:
				lineup = json.loads(lineup_path.read_text(encoding="utf-8"))
				for ally in ("blue", "red"):
					for team_num in (lineup.get(ally) or []):
						team = str(team_num)
						team_alliance[team] = ally
						if team not in stats:
							stats[team] = EMPTY_STATS()
			except Exception:
				pass
		# If no lineup file, leave stats empty (only alliance rows will be written)
	else:
		# Pre-populate from team binding if it exists
		bind_path = identity_dir / "team_binding.json"
		if bind_path.exists():
			try:
				tb = json.loads(bind_path.read_text(encoding="utf-8"))
				for ally in ("blue", "red"):
					for _, team_num in (tb.get(ally) or {}).items():
						team = str(team_num)
						team_alliance[team] = ally
						if team not in stats:
							stats[team] = EMPTY_STATS()
			except Exception:
				pass
		# Also pre-populate from lineup file if it exists
		lineup_path = identity_dir / "week0final1_teams.json"
		if not lineup_path.exists():
			for f in identity_dir.glob("*_teams.json"):
				lineup_path = f
				break
		if lineup_path.exists():
			try:
				lineup = json.loads(lineup_path.read_text(encoding="utf-8"))
				for ally in ("blue", "red"):
					for team_num in (lineup.get(ally) or []):
						team = str(team_num)
						team_alliance[team] = ally
						if team not in stats:
							stats[team] = EMPTY_STATS()
			except Exception:
				pass

	with open(in_path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			team    = (row.get("team")     or "").strip()
			alliance = (row.get("alliance") or "").strip()
			event   = (row.get("event")    or "").strip()
			detail  = (row.get("detail")   or "").strip()

			# Try to get timestamp from frame (rough: frame/30 * fps estimate)
			# Events CSV may have a 'timestamp' column if builder added it
			t_s = None
			if "timestamp" in row:
				try:
					t_s = float(row["timestamp"])
				except Exception:
					pass

			if team and alliance:
				team_alliance[team] = alliance

			ts = stats.setdefault(team, EMPTY_STATS()) if team else None

			if event == "SCORE_hub":
				is_auto = (t_s is not None and t_s <= AUTO_END_S)
				pts = POINTS["SCORE_hub_auto"] if is_auto else POINTS["SCORE_hub"]
				fuel_key = "fuel_auto" if is_auto else "fuel_teleop"
				if ts is not None:
					ts[fuel_key] += 1
					ts["score"]  += pts
				if alliance in alliance_stats:
					alliance_stats[alliance][fuel_key] += 1
					alliance_stats[alliance]["score"]  += pts

			elif event == "tower_climb":
				pts = POINTS["tower_climb"]
				if ts is not None:
					ts["tower_climb"] += 1
					ts["score"]       += pts
				if alliance in alliance_stats:
					alliance_stats[alliance]["tower_climb"] += 1
					alliance_stats[alliance]["score"]       += pts

			elif event == "leave_starting_line":
				pts = POINTS["leave_starting_line"]
				if ts is not None:
					ts["leave_line"] += 1
					ts["score"]      += pts
				if alliance in alliance_stats:
					alliance_stats[alliance]["leave_line"] += 1
					alliance_stats[alliance]["score"]      += pts

			if ts is not None:
				ts["events"] += 1
			if alliance in alliance_stats:
				alliance_stats[alliance]["events"] += 1

	COLS = ["team", "alliance", "fuel_auto", "fuel_teleop", "total_fuel",
	        "tower_climb", "leave_line", "events", "score"]

	with open(out_path, "w", encoding="utf-8", newline="") as f_out:
		w = csv.writer(f_out)
		w.writerow(COLS)

		for team, ts in sorted(stats.items(), key=lambda kv: kv[0]):
			total_fuel = ts["fuel_auto"] + ts["fuel_teleop"]
			w.writerow([
				team, team_alliance.get(team, ""),
				int(ts["fuel_auto"]), int(ts["fuel_teleop"]), int(total_fuel),
				int(ts["tower_climb"]), int(ts["leave_line"]),
				int(ts["events"]), int(ts["score"]),
			])

		for ally in ("blue", "red"):
			ts = alliance_stats[ally]
			total_fuel = ts["fuel_auto"] + ts["fuel_teleop"]
			w.writerow([
				f"ALLIANCE_{ally.upper()}", ally,
				int(ts["fuel_auto"]), int(ts["fuel_teleop"]), int(total_fuel),
				int(ts["tower_climb"]), int(ts["leave_line"]),
				int(ts["events"]), int(ts["score"]),
			])

	print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
	main()
