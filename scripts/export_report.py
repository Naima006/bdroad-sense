"""Module 4 from the command line: write the CSV, GeoJSON and PDF reports.

    python scripts/export_report.py                      # survey database, all roads
    python scripts/export_report.py --road "Airport Road"
    python scripts/export_report.py --demo               # the generated demo database

Files are written to paths.reports_dir (data/reports).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from bdroad.config import load_config
from bdroad.report import export_csv, export_geojson, export_pdf, hazards_frame, sessions_frame
from bdroad.store import Store


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--road", default=None, help="limit the report to one road name")
    parser.add_argument("--demo", action="store_true", help="use the demo database (generated test data)")
    parser.add_argument("--db", type=Path, default=None, help="database file")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    db = args.db or (cfg.paths.demo_database if args.demo else cfg.paths.database)
    if not Path(db).exists():
        print(f"ERROR: no database at {db}. Process a drive first with apps/run_dashcam.py.", file=sys.stderr)
        return 2
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    tag = "all_roads" if args.road is None else "".join(ch if ch.isalnum() else "_" for ch in args.road)
    out = cfg.paths.reports_dir
    with Store(db) as store:
        sessions, hazards = sessions_frame(store), hazards_frame(store)
        if args.road is not None:
            if sessions.empty or args.road not in set(sessions["road_name"]):
                names = sorted(set(sessions["road_name"])) if not sessions.empty else []
                print(f"ERROR: no session with road name '{args.road}'. Known roads: {names}", file=sys.stderr)
                return 2
            sessions = sessions[sessions["road_name"] == args.road]
            hazards = hazards[hazards["road_name"] == args.road] if not hazards.empty else hazards
        files = [
            export_csv(hazards, out / f"hazards_{tag}_{stamp}.csv"),
            export_geojson(hazards, out / f"hazards_{tag}_{stamp}.geojson", sessions),
            export_pdf(store, cfg, out / f"report_{tag}_{stamp}.pdf", road=args.road),
        ]
    print(f"{len(sessions)} session(s), {len(hazards)} hazard(s). Written:")
    for f in files:
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
