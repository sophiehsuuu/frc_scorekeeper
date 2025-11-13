import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import List


THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]


def run(cmd: List[str]) -> int:
	print(f"\n[RUN] {' '.join(cmd)}")
	return subprocess.run(cmd).returncode


def ask_teams() -> tuple[List[str], List[str]]:
	def ask_one(prompt: str) -> List[str]:
		while True:
			s = input(prompt).strip()
			parts = [p.strip() for p in s.split(",") if p.strip()]
			if len(parts) != 3 or len(set(parts)) != 3:
				print("Please enter exactly three unique team numbers, e.g. 4272,2910,1323")
				continue
			return parts
	blue = ask_one("Enter BLUE teams (comma-separated, e.g. 4272,2910,1323): ")
	red  = ask_one("Enter RED teams  (comma-separated, e.g. 2481,8044,3940): ")
	return blue, red


def compute_alt_checkpoints(duration_s: float) -> List[float]:
	# Prefer <100s; fallback to spread if duration shorter
	cands = [9.0, 18.0, 27.0, 42.0, 58.0, 73.0, 89.0]
	out = [t for t in cands if t <= max(10.0, duration_s - 1.0)]
	if len(out) >= 5:
		return out[:5]
	# pad with fractions if needed
	extra = []
	for f in (0.2, 0.35, 0.5, 0.65, 0.8):
		t = round(f * duration_s, 2)
		if t not in out:
			extra.append(t)
	out.extend(extra)
	return sorted(out)[:5]


def read_video_duration(video_path: Path) -> float:
	try:
		import cv2  # type: ignore
		cap = cv2.VideoCapture(str(video_path))
		if not cap.isOpened():
			return 0.0
		fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
		nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
		cap.release()
		return (nf / fps) if nf > 0 else 0.0
	except Exception:
		return 0.0


def summarize_zero_teams(summary_csv: Path, blue: List[str], red: List[str]) -> List[str]:
	zeros: List[str] = []
	if not summary_csv.exists():
		return zeros
	with open(summary_csv, "r", encoding="utf-8") as f:
		r = csv.DictReader(f)
		score_by_team = {row.get("team", ""): float(row.get("score") or 0.0) for row in r}
	for t in blue + red:
		if score_by_team.get(t, 0.0) <= 0.0:
			zeros.append(t)
	return zeros


def main() -> None:
	ap = argparse.ArgumentParser(description="One-click: ask teams → interactive binding → events → summary → optional rebind for zero-score teams.")
	ap.add_argument("--match_id", required=True)
	ap.add_argument("--video", required=True, help="Broadcast mp4")
	# Paths (defaults based on match_id)
	ap.add_argument("--tracks_jsonl", default="", help="Defaults to outputs/tracks/<match_id>.jsonl")
	ap.add_argument("--detections_jsonl", default="", help="Defaults to outputs/detections/<match_id>.jsonl")
	ap.add_argument("--zone_hits_csv", default="", help="Defaults to outputs/zones/<match_id>_zone_hits.csv")
	ap.add_argument("--rules", default=str(PROJECT_ROOT / "configs" / "2025_rules.yaml"))
	ap.add_argument("--field_rois", default=str(PROJECT_ROOT / "configs" / "2025_field_rois.yaml"))
	ap.add_argument("--out_events", default=str(PROJECT_ROOT / "outputs" / "events" / "events.csv"))
	ap.add_argument("--out_summary", default=str(PROJECT_ROOT / "outputs" / "metrics" / "team_summary.csv"))
	ap.add_argument("--db", default=str(PROJECT_ROOT / "outputs" / "db" / "metrics.sqlite"))
	ap.add_argument("--min_conf", type=float, default=0.55)
	args = ap.parse_args()

	match_id = args.match_id
	video = Path(args.video)
	def resolve_path(suggested: Path, fallbacks: list[Path]) -> Path:
		if suggested.exists():
			return suggested
		for fb in fallbacks:
			if fb.exists():
				return fb
		# try prefix match in the same directory as first fallback
		candidates: list[Path] = []
		for fb in fallbacks:
			if fb.parent.exists():
				candidates.extend(sorted(fb.parent.glob(fb.stem.split(match_id)[0] + f"{match_id}*.{fb.suffix.lstrip('.')}")))
		return candidates[0] if candidates else suggested

	# Resolve common output paths with sensible fallbacks
	tracks = Path(args.tracks_jsonl) if args.tracks_jsonl else resolve_path(
		PROJECT_ROOT / "outputs" / "tracks" / f"{match_id}.jsonl",
		[
			PROJECT_ROOT / "outputs" / "tracks" / f"{match_id}_tracks.jsonl",
			PROJECT_ROOT / "outputs" / "tracks" / f"{match_id}.jsonl",
		],
	)
	dets = Path(args.detections_jsonl) if args.detections_jsonl else resolve_path(
		PROJECT_ROOT / "outputs" / "detections" / f"{match_id}.jsonl",
		[
			PROJECT_ROOT / "outputs" / "detections" / f"{match_id}_yolov8s22.jsonl",
			PROJECT_ROOT / "outputs" / "detections" / f"{match_id}.jsonl",
		],
	)
	zones = Path(args.zone_hits_csv) if args.zone_hits_csv else resolve_path(
		PROJECT_ROOT / "outputs" / "zones" / f"{match_id}_zone_hits.csv",
		[
			PROJECT_ROOT / "outputs" / "zones" / f"{match_id}_zone_hits.csv",
			PROJECT_ROOT / "outputs" / "zones" / "zone_hits.csv",
		],
	)
	out_events = Path(args.out_events)
	out_summary = Path(args.out_summary)

	# 1) Ask teams
	blue, red = ask_teams()

	# 2) Interactive binding (5 checkpoints including 7s automatically)
	bind_cmd = [
		sys.executable, "scripts/bind_teams_ui.py",
		"--tracks_jsonl", str(tracks),
		"--video", str(video),
		"--match_id", match_id,
		"--teams_blue", ",".join(blue),
		"--teams_red", ",".join(red),
		"--min_conf", str(args.min_conf),
		"--num_checkpoints", "5",
	]
	if run(bind_cmd) != 0:
		raise SystemExit("Binding UI failed.")

	# 3) Events
	evt_cmd = [
		sys.executable, "scripts/events_from_jsonl.py",
		"--tracks_jsonl", str(tracks),
		"--detections_jsonl", str(dets),
		"--zone_hits_csv", str(zones),
		"--rules", args.rules,
		"--field_rois", args.field_rois,
		"--out_csv", str(out_events),
	]
	if run(evt_cmd) != 0:
		raise SystemExit("events_from_jsonl failed.")

	# 4) Summary
	sum_cmd = [
		sys.executable, "scripts/summarize_events.py",
		"--events_csv", str(out_events),
		"--out_csv", str(out_summary),
		"--rules", args.rules,
	]
	if run(sum_cmd) != 0:
		raise SystemExit("summarize_events failed.")

	# 5) Check zeros and optionally rebind at alt checkpoints
	zeros = summarize_zero_teams(out_summary, blue, red)
	if zeros:
		print(f"[INFO] Teams with 0 points: {', '.join(zeros)}")
		ans = input("Re-bind at alternative checkpoints (<100s)? [Y/n]: ").strip().lower()
		if ans in ("", "y", "yes"):
			dur = read_video_duration(video)
			ts = compute_alt_checkpoints(dur)
			print(f"[INFO] Alternative timestamps: {ts}")
			bind2_cmd = [
				sys.executable, "scripts/bind_teams_ui.py",
				"--tracks_jsonl", str(tracks),
				"--video", str(video),
				"--match_id", match_id,
				"--teams_blue", ",".join(blue),
				"--teams_red", ",".join(red),
				"--timestamps", ",".join(str(x) for x in ts),
				"--min_conf", str(args.min_conf),
			]
			if run(bind2_cmd) != 0:
				print("[WARN] Rebinding UI failed; continuing.")
			else:
				# Re-run events + summary
				if run(evt_cmd) != 0:
					print("[WARN] events_from_jsonl failed after rebind.")
				if run(sum_cmd) != 0:
					print("[WARN] summarize_events failed after rebind.")

	# 6) Optional DB ingest + aggregates
	ans2 = input("Ingest into DB and compute aggregates? [Y/n]: ").strip().lower()
	if ans2 in ("", "y", "yes"):
		ing_cmd = [
			sys.executable, "scripts/ingest_team_summary.py",
			"--match_id", match_id,
			"--video", str(video),
			"--summary_csv", str(out_summary),
			"--db", args.db,
		]
		run(ing_cmd)
		agg_cmd = [
			sys.executable, "scripts/team_aggregates.py",
			"--db", args.db,
			"--out_csv", str(PROJECT_ROOT / "outputs" / "metrics" / "team_aggregates.csv"),
		]
		run(agg_cmd)

	print(f"\n[OK] Done. Events → {out_events}\nTeam summary → {out_summary}")


if __name__ == "__main__":
	main()


