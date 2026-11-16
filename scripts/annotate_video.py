"""Video in, annotated video out: the simplest way to see what the model detects.

No tracking, no hazard zone, no alerts, no database. Every frame is passed
through the detector and the boxes are drawn. Use it to check that a weights
file loads and to look at raw detections.

Examples (run from the project folder):
    python scripts/annotate_video.py --source data/videos/test_drive.mp4
    python scripts/annotate_video.py --source data/videos/road.mp4 --conf 0.25 --weights weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from bdroad.config import ConfigError, load_config
from bdroad.detector import ClassOrderError, Detector, WeightsNotFoundError
from bdroad.render import draw_plain_detections, draw_status, open_video_writer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="input video file")
    parser.add_argument("--output", type=Path, default=None, help="output file (default: data/output/<name>_annotated.mp4)")
    parser.add_argument("--weights", type=Path, default=None, help="weights file (default: paths.weights in the config)")
    parser.add_argument("--conf", type=float, default=None, help="lowest confidence to draw (default: alerts.min_confidence)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        conf = args.conf if args.conf is not None else cfg.alerts.min_confidence
        cfg = cfg.with_overrides(
            paths={"weights": args.weights.resolve() if args.weights else None},
            model={"conf": conf, "imgsz": args.imgsz},
        )
        detector = Detector(cfg)
    except (ConfigError, ClassOrderError, WeightsNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.source.is_file():
        print(f"ERROR: video not found: {args.source}", file=sys.stderr)
        return 2
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        print(f"ERROR: cannot open video: {args.source}", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_path = args.output or (cfg.paths.output_dir / f"{args.source.stem}_annotated.mp4")
    writer, codec = open_video_writer(out_path, fps, width, height, cfg.logging.video_codecs)

    print(f"Model:   {detector.model_name}")
    print(f"Classes: {detector.names}")
    print(f"Video:   {args.source.name}  {width}x{height}  {fps:g} FPS  {total} frames")
    n_frames = n_boxes = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and n_frames >= args.max_frames):
                break
            detections = detector.detect(frame)
            draw_plain_detections(frame, detections)
            draw_status(frame, [f"{detector.model_name}  conf>={conf:.2f}  frame {n_frames}"])
            writer.write(frame)
            n_frames += 1
            n_boxes += len(detections)
            if n_frames % 50 == 0:
                print(f"  {n_frames}/{total} frames")
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - started
    print(f"Done: {n_frames} frames, {n_boxes} boxes drawn, {elapsed:.1f} s "
          f"({n_frames / elapsed:.1f} frames per second including video writing).")
    print(f"Annotated video ({codec}): {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
