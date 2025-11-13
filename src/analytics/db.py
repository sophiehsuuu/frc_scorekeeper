from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Tuple


SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS matches (
  id TEXT PRIMARY KEY,
  video_path TEXT,
  created_ts DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS teams (
  team TEXT PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS team_match_stats (
  match_id TEXT NOT NULL,
  team TEXT NOT NULL,
  alliance TEXT,
  coral_L1 INTEGER DEFAULT 0,
  coral_L2 INTEGER DEFAULT 0,
  coral_L3 INTEGER DEFAULT 0,
  coral_L4 INTEGER DEFAULT 0,
  algae_processor INTEGER DEFAULT 0,
  algae_net INTEGER DEFAULT 0,
  total_coral INTEGER DEFAULT 0,
  total_algae INTEGER DEFAULT 0,
  events INTEGER DEFAULT 0,
  score INTEGER DEFAULT 0,
  PRIMARY KEY (match_id, team),
  FOREIGN KEY (match_id) REFERENCES matches(id) ON DELETE CASCADE,
  FOREIGN KEY (team) REFERENCES teams(team) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_team ON team_match_stats(team);
CREATE INDEX IF NOT EXISTS idx_match ON team_match_stats(match_id);
"""


def connect(db_path: Path) -> sqlite3.Connection:
	db_path.parent.mkdir(parents=True, exist_ok=True)
	con = sqlite3.connect(str(db_path))
	con.executescript(SCHEMA)
	return con


def upsert_match(con: sqlite3.Connection, match_id: str, video_path: str) -> None:
	con.execute(
		"INSERT INTO matches(id, video_path) VALUES(?, ?) ON CONFLICT(id) DO UPDATE SET video_path=excluded.video_path",
		(match_id, video_path),
	)


def ensure_teams(con: sqlite3.Connection, teams: Iterable[str]) -> None:
	con.executemany("INSERT OR IGNORE INTO teams(team) VALUES(?)", [(t,) for t in teams])


def upsert_team_match_stats(
	con: sqlite3.Connection,
	match_id: str,
	rows: Iterable[Tuple[str, str, int, int, int, int, int, int, int, int, int, int]],
) -> None:
	sql = """
	INSERT INTO team_match_stats (
	  match_id, team, alliance,
	  coral_L1, coral_L2, coral_L3, coral_L4,
	  algae_processor, algae_net,
	  total_coral, total_algae,
	  events, score
	) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	ON CONFLICT(match_id, team) DO UPDATE SET
	  alliance=excluded.alliance,
	  coral_L1=excluded.coral_L1,
	  coral_L2=excluded.coral_L2,
	  coral_L3=excluded.coral_L3,
	  coral_L4=excluded.coral_L4,
	  algae_processor=excluded.algae_processor,
	  algae_net=excluded.algae_net,
	  total_coral=excluded.total_coral,
	  total_algae=excluded.total_algae,
	  events=excluded.events,
	  score=excluded.score
	"""
	con.executemany(sql, rows)


