"""Module 2: the dashcam alert app.

Reads a video file or a camera, detects and tracks road damage, checks the
forward hazard zone, scores severity, raises an alert (banner + beep) for
hazards in the vehicle's path, and logs every detection in the zone to the
database with its GPS position.

Examples (run from the project folder):
    # a survey drive: video + GPS track + the time of the first frame + road name
    python apps/run_dashcam.py --source data/videos/airport_road.mp4 --gpx data/gpx/airport_road.gpx ^
        --start-time "2026-11-20 10:15:03" --road "Airport Road"

    # the same video at real speed, as a live camera would deliver it (for demos)
    python apps/run_dashcam.py --source data/videos/airport_road.mp4 --mode realtime --no-log

    # webcam number 0 (alerts only; no GPS)
    python apps/run_dashcam.py --source 0

    # no window, save the annotated video
    python apps/run_dashcam.py --source data/videos/road.mp4 --no-display --save-video

    # generated test video with the scripted stand-in detector (software check only;
    # written to the separate demo database)
    python apps/run_dashcam.py --source data/videos/test_drive.mp4 --scripted

--start-time is local time (gps.timezone in the config, Asia/Dhaka) unless it
ends in Z or an offset such as +06:00. Press q or Esc in the window to stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bdroad.config import ConfigError, load_config
from bdroad.geo import parse_start_time, to_iso_utc
from bdroad.pipeline import RunSummary, VideoSourceError, run_session
from bdroad.store import Store


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="video file, or a camera number such as 0")
    parser.add_argument("--gpx", type=Path, default=None, help="GPX track recorded during the drive")
    parser.add_argument("--start-time", default=None,
                        help='time of the first video frame, e.g. "2026-11-20 10:15:03" (needed with --gpx)')
    parser.add_argument("--road", default=None, help="road name written to the session (used in reports)")
    parser.add_argument("--notes", default=None, help="free text stored with the session")
    parser.add_argument("--mode", choices=["offline", "realtime"], default=None,
                        help="offline = every frame (default for files); realtime = live speed, frames may be skipped "
                             "(always used for cameras)")
    parser.add_argument("--no-display", action="store_true", help="do not open the live window")
    parser.add_argument("--save-video", nargs="?", const="auto", default=None, metavar="FILE",
                        help="save the annotated video (default name: data/output/<source>_alerts.mp4)")
    parser.add_argument("--no-sound", action="store_true", help="no alert beep")
    parser.add_argument("--no-log", action="store_true", help="do not write anything to the database")
    parser.add_argument("--db", type=Path, default=None, help="database file (default: paths.database in the config)")
    parser.add_argument("--weights", type=Path, default=None, help="weights file (default: paths.weights in the config)")
    parser.add_argument("--imgsz", type=int, default=None, help="inference image size (default: model.imgsz)")
    parser.add_argument("--detect-every", type=int, default=None, help="run the detector on every N-th frame")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    parser.add_argument("--scripted", action="store_true",
                        help="SOFTWARE TEST ONLY: use the scripted stand-in detector instead of the model. "
                             "Works only on videos made by scripts/make_test_video.py; results go to the demo database")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/default.yaml)")
    return parser


def make_detector(cfg, args):
    """The real model, or the scripted stand-in when --scripted is given."""
    if args.scripted:
        from bdroad.synthetic import ScriptedDetector, drive_from_sidecar

        drive, _ = drive_from_sidecar(args.source)
        print("=" * 78)
        print("SCRIPTED TEST DETECTOR IN USE. No model is running. The boxes are the blobs the")
        print("test-video generator drew. This shows that the software works, nothing more.")
        print("=" * 78)
        return ScriptedDetector(drive)

    from bdroad.detector import Detector

    detector = Detector(cfg)
    print(f"Model:   {detector.model_name}")
    print(f"Weights: {cfg.paths.weights}  (sha256 {detector.weights_sha256[:12]}...)")
    print(f"Classes: {', '.join(f'{i} {n}' for i, n in detector.names.items())}  (order checked)")
    return detector


def print_summary(summary: RunSummary, totals: dict | None, scripted: bool, db_path: Path | None) -> None:
    print()
    print(f"Source: {summary.source}  {summary.frame_width}x{summary.frame_height}  "
          f"{summary.source_fps:g} FPS  mode={summary.mode}")
    total = f" of {summary.frames_in_source}" if summary.frames_in_source else ""
    print(f"Frames processed: {summary.frames_processed}{total}"
          f"{'  (stopped by user)' if summary.stopped_by_user else ''}")
    if scripted:
        print(f"Speed: {summary.fps:.1f} frames per second, but with the scripted detector NO MODEL RAN, "
              f"so this is not the system's speed.")
    else:
        print(f"Speed: {summary.fps:.1f} frames per second end to end on this machine")
    means = summary.stage_ms_mean()
    print("Average time per processed frame (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in means.items() if v >= 0.05))
    print(f"Alerts: {len(summary.alerts)}")
    for a in summary.alerts:
        print(f"  t={a.time_s:6.2f}s  track #{a.track_id}  {a.class_name}  {a.level}  confidence {a.confidence:.2f}")
    if summary.annotated_video:
        print(f"Annotated video ({summary.video_codec}): {summary.annotated_video}")

    if totals is None:
        print("Database: nothing stored (--no-log).")
        return
    print(f"Database: {db_path}")
    print(f"  session {totals['session_id']} ({totals['status']}): {totals['rows_written']} detection rows, "
          f"{totals['snapshots_written']} snapshot pictures saved")
    merge = totals.get("merge")
    if merge:
        print(f"  hazard map: {merge['observations']} tracked hazards with a position -> "
              f"{merge['new_hazards']} new hazards, {merge['updated_hazards']} existing hazards seen again")
    if totals.get("distance_km") is not None:
        print(f"  distance driven during the video: {totals['distance_km']:.3f} km")
        missing = totals["frames_without_gps"]
        if missing:
            print(f"  WARNING: {missing} of {totals['frames_logged']} frames had no GPS position.")
            print(f"           GPS track covers {totals['gps_start']} to {totals['gps_end']} (UTC).")
            print("           If nearly all frames are missing, the start time or its time zone is probably wrong.")
    else:
        print("  no GPS track was given, so detections have no position and will not appear on the map")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = None
    try:
        cfg = load_config(args.config)
        cfg = cfg.with_overrides(
            paths={"weights": args.weights.resolve() if args.weights else None},
            model={"imgsz": args.imgsz, "detect_every": args.detect_every},
        )
        is_camera = args.source.strip().isdigit()
        mode = args.mode or ("realtime" if is_camera else "offline")
        save_video = args.save_video
        if save_video == "auto":
            stem = f"camera{args.source}" if is_camera else Path(args.source).stem
            save_video = cfg.paths.output_dir / f"{stem}_alerts.mp4"

        gpx_path, start_text, road = args.gpx, args.start_time, args.road
        db_path = args.db.resolve() if args.db else cfg.paths.database
        if args.scripted:
            from bdroad.synthetic import drive_from_sidecar

            _, sidecar_start = drive_from_sidecar(args.source)
            # Generated data goes to its own database so it can never be mistaken for a real survey.
            db_path = args.db.resolve() if args.db else cfg.paths.demo_database
            if db_path == cfg.paths.database:
                raise ConfigError("--scripted results may not be written to the main survey database. "
                                  "Leave --db out to use the demo database.")
            auto_gpx = Path(args.source).parent.parent / "gpx" / (Path(args.source).stem + ".gpx")
            if gpx_path is None and auto_gpx.is_file():
                gpx_path = auto_gpx
            start_text = start_text or sidecar_start
            road = road or "Synthetic test road"
        if gpx_path is not None and start_text is None:
            raise ConfigError('--gpx needs --start-time (the time of the first video frame), '
                              'for example --start-time "2026-11-20 10:15:03"')
        start_utc = parse_start_time(start_text, cfg.gps.timezone) if start_text else None
        if start_utc is not None:
            print(f"First frame time: {to_iso_utc(start_utc)} (UTC)")

        detector = make_detector(cfg, args)
        if not args.no_log:
            store = Store(db_path)
        summary, totals = run_session(
            cfg, args.source, detector,
            store=store,
            gpx_path=gpx_path,
            video_start_utc=start_utc,
            road_name=road,
            notes=args.notes,
            mode=mode,
            display=not args.no_display,
            save_video=save_video,
            sound=False if args.no_sound else None,
            max_frames=args.max_frames,
            progress_every=100 if args.no_display else 0,
        )
    except (ConfigError, VideoSourceError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).")
        return 130
    finally:
        if store is not None:
            store.close()
    print_summary(summary, totals, scripted=args.scripted, db_path=None if args.no_log else db_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
