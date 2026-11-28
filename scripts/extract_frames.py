"""
extract_frames.py - take still frames from a road video for annotation (BDRoad-Sense-Sylhet).

What it does
  1. Takes one frame every N seconds (default 2 s).
  2. Rejects frames that are blurry, washed out by glare, or too dark.
  3. Rejects frames that look almost the same as the last kept frame (vehicle stopped, e.g. traffic jam).
  4. Optional: with a GPX file, also rejects frames taken while the vehicle was slower than --min-speed.
  5. Saves kept frames as JPG and writes frames_log.csv (every frame checked, kept or why rejected,
     time in the video, and GPS position if a GPX file was given).

It never looks at model predictions, so the frames stay unbiased for test-road annotation.

Install once:   pip install opencv-python numpy
Run (examples):
  python extract_frames.py --video RoadB.mp4 --out frames_roadB
  python extract_frames.py --video RoadB.mp4 --out frames_roadB --gpx RoadB.gpx --video-start "2026-11-27 10:15:30"
    (--video-start = local Bangladesh time when the video started; Samsung puts it in the file name,
     e.g. 20261127_101530.mp4 -> "2026-11-27 10:15:30". The script tries to read it from the file name itself.)
"""
import argparse, csv, math, os, re, sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

BD = timezone(timedelta(hours=6))   # Bangladesh time


def sharpness(gray):
    """Higher = sharper. Variance of the Laplacian (edges)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def glare_fraction(gray):
    """Share of pixels that are almost pure white (sun glare, flash, overexposure)."""
    return float((gray >= 245).mean())


def dhash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def read_gpx(path):
    """Return a sorted list of (utc_datetime, lat, lon)."""
    pts = []
    for el in ET.parse(path).getroot().iter():
        if el.tag.endswith("trkpt"):
            t = next((c.text for c in el if c.tag.endswith("time")), None)
            if t:
                dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
                pts.append((dt.astimezone(timezone.utc), float(el.get("lat")), float(el.get("lon"))))
    pts.sort()
    return pts


def metres(a, b):
    R = 6371000.0
    la1, lo1, la2, lo2 = map(math.radians, (a[1], a[2], b[1], b[2]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def gps_at(pts, when):
    """Interpolated (lat, lon, speed m/s) at a UTC time, or None if outside the GPX track."""
    if not pts or when < pts[0][0] or when > pts[-1][0]:
        return None
    for a, b in zip(pts, pts[1:]):
        if a[0] <= when <= b[0]:
            dt = (b[0] - a[0]).total_seconds() or 1e-9
            f = (when - a[0]).total_seconds() / dt
            return (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), metres(a, b) / dt)
    return None


def start_from_name(video):
    m = re.search(r"(20\d{6})_(\d{6})", os.path.basename(video))
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=BD) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="folder for the kept frames")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between frames (default 2)")
    ap.add_argument("--min-sharpness", type=float, default=60.0, help="lower = blurrier is allowed (default 60)")
    ap.add_argument("--max-glare", type=float, default=0.20, help="max share of near-white pixels (default 0.20)")
    ap.add_argument("--min-brightness", type=float, default=40.0, help="mean grey level below this = too dark")
    ap.add_argument("--min-change", type=int, default=6, help="dhash bits that must differ from the last kept frame")
    ap.add_argument("--gpx", help="optional GPX file from the same trip")
    ap.add_argument("--video-start", help='local start time "YYYY-MM-DD HH:MM:SS" (read from file name if omitted)')
    ap.add_argument("--min-speed", type=float, default=1.5, help="m/s; slower frames are dropped when --gpx is given")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{a.video}: {n} frames, {fps:.2f} fps, {n / fps / 60:.1f} min")

    pts, start = [], None
    if a.gpx:
        pts = read_gpx(a.gpx)
        start = (datetime.strptime(a.video_start, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BD)
                 if a.video_start else start_from_name(a.video))
        if not start:
            sys.exit("With --gpx, give --video-start (the file name has no date and time in it).")
        print(f"GPX: {len(pts)} points, {pts[0][0].astimezone(BD):%H:%M:%S} to {pts[-1][0].astimezone(BD):%H:%M:%S} "
              f"(Bangladesh time) | video start {start:%H:%M:%S}")

    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    step = max(1, round(fps * a.every))
    last, kept, log = None, 0, []

    for idx in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])))
        s, g, b = sharpness(gray_small), glare_fraction(gray_small), float(gray_small.mean())
        h = dhash(gray_small)
        gps = gps_at(pts, (start + timedelta(seconds=t)).astimezone(timezone.utc)) if pts else None

        if s < a.min_sharpness:
            reason = "blurry"
        elif g > a.max_glare:
            reason = "glare"
        elif b < a.min_brightness:
            reason = "too dark"
        elif pts and gps is None:
            reason = "outside GPX track"
        elif pts and gps[2] < a.min_speed:
            reason = "vehicle stopped/slow"
        elif last is not None and int((h != last).sum()) < a.min_change:
            reason = "same as previous frame"
        else:
            reason = "kept"
            last, kept = h, kept + 1
            name = f"{stem}_t{int(t // 60):02d}m{int(t % 60):02d}s.jpg"
            cv2.imwrite(os.path.join(a.out, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        log.append({"video_time": f"{int(t // 60):02d}:{t % 60:05.2f}", "seconds": round(t, 2), "result": reason,
                    "sharpness": round(s, 1), "glare": round(g, 3), "brightness": round(b, 1),
                    "lat": round(gps[0], 6) if gps else "", "lon": round(gps[1], 6) if gps else "",
                    "speed_kmh": round(gps[2] * 3.6, 1) if gps else ""})

    cap.release()
    with open(os.path.join(a.out, "frames_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader(); w.writerows(log)
    counts = {}
    for r in log:
        counts[r["result"]] = counts.get(r["result"], 0) + 1
    print(f"Checked {len(log)} frames -> kept {kept}. Reasons: {counts}")
    print(f"Saved to {a.out}/ (see frames_log.csv). If too many are 'blurry', lower --min-sharpness (e.g. 40).")


if __name__ == "__main__":
    main()
