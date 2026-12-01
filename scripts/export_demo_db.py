"""Export the survey database and its snapshot pictures for the online dashboard demo.

What it does:
1. Copies data/bdroad.sqlite (path from configs/default.yaml) into deploy/bdroad_demo.sqlite
   with SQLite's backup API. The backup reads through SQLite itself, so rows that are
   still in the -wal side file are included, and the copy is a single self-contained file.
2. Copies every snapshot picture the database refers to into deploy/snapshots/,
   keeping the folder structure (deploy/snapshots/bdroad/session_0001/track_00003.jpg).
3. Rewrites the snapshot_path columns IN THE COPY ONLY so they point to those files,
   relative to the project folder (deploy/snapshots/...).
4. Prints row counts per table and per session, and the total size of deploy/.

The source database is opened read-only and is never changed. Videos and model
weights are not copied (too large for the repository).

Run from the project folder:
    python scripts/export_demo_db.py
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdroad.config import load_config  # noqa: E402

DEPLOY_DIR = ROOT / "deploy"
DEMO_DB = DEPLOY_DIR / "bdroad_demo.sqlite"
DEMO_SNAPSHOTS = DEPLOY_DIR / "snapshots"
MAX_FILE_MB = 50


def human(n_bytes: int) -> str:
    return f"{n_bytes / 1024 / 1024:.2f} MB"


def backup_database(source: Path, target: Path) -> None:
    """Single-file copy through the SQLite backup API (includes WAL contents)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for extra in (target, Path(f"{target}-wal"), Path(f"{target}-shm")):
        extra.unlink(missing_ok=True)
    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
        # Normal rollback journal: the copy stays one file with no -wal/-shm companions.
        dst.execute("PRAGMA journal_mode = DELETE")
        dst.commit()
    finally:
        dst.close()
        src.close()


def copy_snapshots(conn: sqlite3.Connection, snapshots_dir: Path) -> tuple[int, list[str]]:
    """Copy referenced pictures and rewrite the paths. Returns (files copied, missing paths)."""
    refs: set[str] = set()
    for table in ("detections", "hazards"):
        refs |= {r[0] for r in conn.execute(f"SELECT DISTINCT snapshot_path FROM {table} WHERE snapshot_path IS NOT NULL")}

    if DEMO_SNAPSHOTS.exists():
        shutil.rmtree(DEMO_SNAPSHOTS)   # only ever our own generated folder
    copied, missing, new_path = 0, [], {}
    for rel in sorted(refs):
        rel_posix = rel.replace("\\", "/")
        source = Path(rel_posix) if Path(rel_posix).is_absolute() else snapshots_dir / rel_posix
        if not source.is_file():
            missing.append(rel)
            continue
        # Keep the structure below data/snapshots; absolute paths keep only their file name part.
        try:
            inner = source.resolve().relative_to(snapshots_dir.resolve())
        except ValueError:
            inner = Path(source.name)
        target = DEMO_SNAPSHOTS / inner
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
        new_path[rel] = target.relative_to(ROOT).as_posix()

    for table in ("detections", "hazards"):
        for old, new in new_path.items():
            conn.execute(f"UPDATE {table} SET snapshot_path = ? WHERE snapshot_path = ?", (new, old))
    conn.commit()
    return copied, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="config file (default: configs/default.yaml)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    source = cfg.paths.database
    if not source.is_file():
        sys.exit(f"Survey database not found: {source}")

    print(f"Source database : {source}  (opened read-only)")
    print(f"Demo copy       : {DEMO_DB.relative_to(ROOT)}")
    backup_database(source, DEMO_DB)

    conn = sqlite3.connect(str(DEMO_DB))
    try:
        copied, missing = copy_snapshots(conn, cfg.paths.snapshots_dir)
        conn.execute("VACUUM")

        print("\nRows per table")
        for table in ("sessions", "detections", "hazards"):
            print(f"  {table:<11} {conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:>6}")

        print("\nPer session")
        print(f"  {'id':>3}  {'road':<45} {'km':>6} {'detections':>10} {'alerts':>6} {'snapshots':>9} {'hazards':>7}")
        rows = conn.execute(
            "SELECT s.id, s.road_name, s.distance_km, COUNT(d.id), COALESCE(SUM(d.alert_fired), 0), "
            "COUNT(DISTINCT d.snapshot_path), COUNT(DISTINCT d.hazard_id) "
            "FROM sessions s LEFT JOIN detections d ON d.session_id = s.id GROUP BY s.id ORDER BY s.id"
        ).fetchall()
        for sid, road, km, n_det, n_alert, n_snap, n_haz in rows:
            print(f"  {sid:>3}  {str(road)[:45]:<45} {km or 0:>6.2f} {n_det:>10} {n_alert:>6} {n_snap:>9} {n_haz:>7}")
    finally:
        conn.close()

    print(f"\nSnapshot pictures copied: {copied}")
    if missing:
        print(f"WARNING: {len(missing)} referenced picture(s) not found, shown as 'not available' online:")
        for m in missing[:20]:
            print(f"  {m}")

    files = [p for p in DEPLOY_DIR.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    biggest = max(files, key=lambda p: p.stat().st_size)
    print(f"\ndeploy/ total: {len(files)} files, {human(total)}")
    print(f"Largest file : {biggest.relative_to(ROOT).as_posix()} ({human(biggest.stat().st_size)})")
    too_big = [p for p in files if p.stat().st_size > MAX_FILE_MB * 1024 * 1024]
    if too_big:
        print(f"WARNING: files over {MAX_FILE_MB} MB (GitHub will warn or refuse):")
        for p in too_big:
            print(f"  {p.relative_to(ROOT).as_posix()} ({human(p.stat().st_size)})")


if __name__ == "__main__":
    main()
