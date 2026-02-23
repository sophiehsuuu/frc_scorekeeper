import csv
from pathlib import Path
import argparse
import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from analytics.db import connect, upsert_match, ensure_teams, upsert_team_match_stats  # type: ignore  # noqa: E402


def main() -> None:
	ap = argparse.ArgumentParser(description="Ingest outputs/metrics/team_summary.csv into a SQLite DB per match.")
	ap.add_argument("--match_id", required=True, help="Match identifier (e.g., HAW-QM13)")
	ap.add_argument("--video", default="", help="Optional video path to record with match")
	ap.add_argument("--summary_csv", default=str(PROJECT_ROOT / "outputs" / "metrics" / "team_summary.csv"))
	ap.add_argument("--db", default=str(PROJECT_ROOT / "outputs" / "db" / "metrics.sqlite"))
	args = ap.parse_args()

	csv_path = Path(args.summary_csv)
	if not csv_path.exists():
		raise SystemExit(f"Not found: {csv_path}")

	db_path = Path(args.db)
	con = connect(db_path)
	with con:
		upsert_match(con, args.match_id, args.video)

		teams = set()
		rows = []
		with open(csv_path, "r", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for row in reader:
				team = (row.get("team") or "").strip()
				# Skip alliance total rows
				if not team or team.startswith("ALLIANCE_"):
					continue
				alliance = (row.get("alliance") or "").strip()
				cL1 = int((row.get("coral_L1") or "0") or 0)
				cL2 = int((row.get("coral_L2") or "0") or 0)
				cL3 = int((row.get("coral_L3") or "0") or 0)
				cL4 = int((row.get("coral_L4") or "0") or 0)
				aP  = int((row.get("algae_processor") or "0") or 0)
				aN  = int((row.get("algae_net") or "0") or 0)
				tC  = int((row.get("total_coral") or "0") or 0)
				tA  = int((row.get("total_algae") or "0") or 0)
				ev  = int((row.get("events") or "0") or 0)
				sc  = int((row.get("score") or "0") or 0)
				teams.add(team)
				rows.append((args.match_id, team, alliance, cL1, cL2, cL3, cL4, aP, aN, tC, tA, ev, sc))

		ensure_teams(con, teams)
		upsert_team_match_stats(con, args.match_id, rows)

	print(f"[OK] Ingested {len(rows)} team rows into {db_path}")


if __name__ == "__main__":
	main()


