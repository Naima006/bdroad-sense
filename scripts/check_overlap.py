"""Check whether any training road drives over the same street as the test road (road B).

Usage (from the project folder):
    python scripts/check_overlap.py --test data/gpx/roadB.gpx --tracks data/gpx/roadD.gpx data/gpx/roadE.gpx ...

For each training track it prints the share of its GPS points that lie within
--radius metres of the test road, and the clock times (local) of those stretches.
0% everywhere means no leakage: the test road stays unseen.
"""
import argparse
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

NS = "{http://www.topografix.com/GPX/1/1}"


def load(path):
    pts = []
    for p in ET.parse(path).getroot().iter(NS + "trkpt"):
        t = p.find(NS + "time")
        tm = datetime.strptime(t.text[:19], "%Y-%m-%dT%H:%M:%S") + timedelta(hours=6) if t is not None else None
        pts.append((float(p.get("lat")), float(p.get("lon")), tm))
    return pts


def dist(a, b):
    r = 6371000
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def densify(pts, step=5.0):
    """Add points every `step` metres along the test track so gaps between GPS fixes are covered."""
    out = []
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(dist(a, b) // step))
        for i in range(n):
            f = i / n
            out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
    out.append(pts[-1][:2])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="GPX of the test road (road B)")
    ap.add_argument("--tracks", nargs="+", required=True, help="GPX files of the training roads")
    ap.add_argument("--radius", type=float, default=25.0, help="metres; GPS error on a phone is about 5-10 m")
    args = ap.parse_args()

    test = densify(load(args.test))
    print(f"Test road: {args.test} ({len(test)} reference points)\n")
    for path in args.tracks:
        pts = load(path)
        near = [min(dist(p, q) for q in test) <= args.radius for p in pts]
        share = 100 * sum(near) / len(pts)
        spans, start = [], None
        for p, n in zip(pts + [(0, 0, None)], near + [False]):
            if n and start is None:
                start = p[2]
            if not n and start is not None:
                spans.append(f"{start:%H:%M:%S}-{prev:%H:%M:%S}")
                start = None
            prev = p[2]
        verdict = "OK, no overlap" if share == 0 else "OVERLAP: frames from these times must not be used for training"
        print(f"{path}: {share:.0f}% of points within {args.radius:.0f} m of the test road -> {verdict}")
        for s in spans:
            print(f"    {s}")


if __name__ == "__main__":
    main()
