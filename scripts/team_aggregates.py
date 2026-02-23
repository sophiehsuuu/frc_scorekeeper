import argparse
from pathlib import Path
import sqlite3
import csv
import sys

# import from src/
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
	sys.path.insert(0, str(SRC_DIR))

from analytics.db import connect  # type: ignore  # noqa: E402


FIELDS = [
	"coral_L1",
	"coral_L2",
	"coral_L3",
	"coral_L4",
	"algae_processor",
	"algae_net",
	"total_coral",
	"total_algae",
	"events",
	"score",
]


def main() -> None:
	ap = argparse.ArgumentParser(description="Compute per-team min/max/avg across matches from the SQLite DB.")
	ap.add_argument("--db", default=str(PROJECT_ROOT / "outputs" / "db" / "metrics.sqlite"))
	ap.add_argument("--out_csv", default=str(PROJECT_ROOT / "outputs" / "metrics" / "team_aggregates.csv"))
	args = ap.parse_args()

	db_path = Path(args.db)
	con = connect(db_path)

	# Build SELECT with aggregates
	selects = []
	for f in FIELDS:
		selects.append(f"MIN({f}) AS {f}_min")
		selects.append(f"AVG({f}) AS {f}_avg")
		selects.append(f"MAX({f}) AS {f}_max")
	sql = f"""
	SELECT team, COUNT(*) as matches, {', '.join(selects)}
	FROM team_match_stats
	GROUP BY team
	ORDER BY team
	"""

	out_path = Path(args.out_csv)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	with con:
		cur = con.execute(sql)
		cols = [d[0] for d in cur.description]
		with open(out_path, "w", encoding="utf-8", newline="") as f:
			w = csv.writer(f)
			w.writerow(cols)
			for row in cur.fetchall():
				w.writerow(row)

	print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
	main()


