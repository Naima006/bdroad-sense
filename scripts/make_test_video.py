"""Generate a test "dashcam" video and a matching GPS track.

What it makes (in data/videos and data/gpx):
- a drawn road video with dark blobs standing in for damage,
- a GPX track of a made-up straight drive in Sylhet with matching times.

This is for checking that the software works. It is NOT real footage and it
says nothing about detection accuracy.

Examples (run from the project folder):
    python scripts/make_test_video.py
    python scripts/make_test_video.py --name test_drive_2 --speed 10 --gps-noise 2 --seed 5
    python scripts/make_test_video.py --from-images data/sample_images --name sample_slideshow
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bdroad.config import PROJECT_ROOT, load_config
from bdroad.geo import parse_start_time, to_iso_utc
from bdroad.render import open_video_writer
from bdroad.synthetic import SyntheticDrive

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def slideshow_video(image_dir: Path, out_path: Path, codecs: tuple[str, ...], width=1280, height=720, fps=30.0,
                    seconds_per_image=2.0) -> int:
    """Turn a folder of photos into a video: each photo scrolls slowly down the frame.

    Useful to see real boxes from the real model before dashcam footage exists.
    Close-up photos are not a dashcam view, so this is still not an accuracy test.
    """
    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not files:
        raise SystemExit(f"No images found in {image_dir}")
    writer, _ = open_video_writer(out_path, fps, width, height, codecs)
    n_per = int(seconds_per_image * fps)
    frames = 0
    try:
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"  skipped (cannot read): {f.name}")
                continue
            scale = width / img.shape[1]
            img = cv2.resize(img, (width, max(height + 1, int(img.shape[0] * scale))))
            travel = img.shape[0] - height
            for i in range(n_per):
                top = int(travel * (1 - i / max(1, n_per - 1)))   # scroll so the content moves down, like driving forward
                writer.write(np.ascontiguousarray(img[top:top + height]))
                frames += 1
    finally:
        writer.release()
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="test_drive", help="file name without extension (default: test_drive)")
    parser.add_argument("--start-time", default="2026-11-20 10:00:00",
                        help="time of the first frame; local time unless it ends in Z (default: 2026-11-20 10:00:00)")
    parser.add_argument("--duration", type=float, default=24.0, help="video length in seconds")
    parser.add_argument("--speed", type=float, default=8.0, help="vehicle speed in metres per second")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--gps-noise", type=float, default=0.0, help="random GPS error in metres (standard deviation)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-images", type=Path, default=None,
                        help="make a slideshow video from a folder of photos instead (no GPS track)")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    videos_dir = PROJECT_ROOT / "data" / "videos"
    gpx_dir = PROJECT_ROOT / "data" / "gpx"
    video_path = videos_dir / f"{args.name}.mp4"

    if args.from_images:
        n = slideshow_video(args.from_images, video_path, cfg.logging.video_codecs, args.width, args.height, args.fps)
        print(f"Slideshow video written: {video_path}  ({n} frames)")
        print("Try it:  python scripts/annotate_video.py --source", video_path)
        return 0

    start_utc = parse_start_time(args.start_time, cfg.gps.timezone)
    drive = SyntheticDrive(width=args.width, height=args.height, fps=args.fps, duration_s=args.duration,
                           speed_mps=args.speed, seed=args.seed)
    drive.write_video(video_path, cfg.logging.video_codecs)
    gpx_path = drive.write_gpx(gpx_dir / f"{args.name}.gpx", start_utc, noise_m=args.gps_noise)
    # A small note next to the video with the settings it was drawn from. The
    # alert app's --scripted option reads it to know where the blobs are.
    sidecar = video_path.with_suffix(".synthetic.json")
    sidecar.write_text(json.dumps({
        "what": "Settings of a GENERATED test video (not real footage).",
        "width": drive.width, "height": drive.height, "fps": drive.fps, "duration_s": drive.duration_s,
        "speed_mps": drive.speed_mps, "seed": drive.seed, "start_utc": to_iso_utc(start_utc),
    }, indent=2), encoding="utf-8")

    print("GENERATED TEST DATA (not real footage, not an accuracy test)")
    print(f"  video: {video_path}  ({drive.n_frames} frames, {drive.width}x{drive.height}, {drive.fps:g} FPS)")
    print(f"  GPS:   {gpx_path}")
    print(f"  first frame time (UTC): {to_iso_utc(start_utc)}")
    print()
    print("Run the alert app on it with the real model (it will find little or nothing on a drawn road):")
    print(f'  python apps/run_dashcam.py --source "{video_path}"')
    print("Or with the scripted stand-in detector, to watch the alert logic work:")
    print(f'  python apps/run_dashcam.py --source "{video_path}" --scripted')
    return 0


if __name__ == "__main__":
    sys.exit(main())
