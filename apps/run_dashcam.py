"""Module 2: the dashcam alert app.

Reads a video file or a camera, detects and tracks road damage, checks the
forward hazard zone, scores severity, and raises an alert (banner + beep) for
hazards in the vehicle's path.

Examples (run from the project folder):
    # recorded video, every frame, live window
    python apps/run_dashcam.py --source data/videos/road.mp4

    # the same video played at real speed, as a live camera would deliver it
    python apps/run_dashcam.py --source data/videos/road.mp4 --mode realtime

    # webcam number 0
    python apps/run_dashcam.py --source 0

    # no window, save the annotated video
    python apps/run_dashcam.py --source data/videos/road.mp4 --no-display --save-video

    # generated test video with the scripted stand-in detector (software check only)
    python apps/run_dashcam.py --source data/videos/test_drive.mp4 --scripted

Press q or Esc in the window to stop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bdroad.config import ConfigError, load_config
from bdroad.pipeline import RunSummary, VideoSourceError, run_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="video file, or a camera number such as 0")
    parser.add_argument("--mode", choices=["offline", "realtime"], default=None,
                        help="offline = every frame (default for files); realtime = live speed, frames may be skipped "
                             "(always used for cameras)")
    parser.add_argument("--no-display", action="store_true", help="do not open the live window")
    parser.add_argument("--save-video", nargs="?", const="auto", default=None, metavar="FILE",
                        help="save the annotated video (default name: data/output/<source>_alerts.mp4)")
    parser.add_argument("--no-sound", action="store_true", help="no alert beep")
    parser.add_argument("--weights", type=Path, default=None, help="weights file (default: paths.weights in the config)")
    parser.add_argument("--imgsz", type=int, default=None, help="inference image size (default: model.imgsz)")
    parser.add_argument("--detect-every", type=int, default=None, help="run the detector on every N-th frame")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    parser.add_argument("--scripted", action="store_true",
                        help="SOFTWARE TEST ONLY: use the scripted stand-in detector instead of the model. "
                             "Works only on videos made by scripts/make_test_video.py")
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


def print_summary(summary: RunSummary, scripted: bool = False) -> None:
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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

        detector = make_detector(cfg, args)
        summary = run_video(
            cfg, args.source, detector,
            mode=mode,
            display=not args.no_display,
            save_video=save_video,
            sound=False if args.no_sound else None,
            max_frames=args.max_frames,
            progress_every=100 if args.no_display else 0,
        )
    except (ConfigError, VideoSourceError, FileNotFoundError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).")
        return 130
    print_summary(summary, scripted=args.scripted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
