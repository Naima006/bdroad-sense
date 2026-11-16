"""GPS helpers: read a GPX track, line it up with video time, measure distances.

How video and GPS are lined up (PROJECT_CONTEXT section 6.5):
  frame time (UTC) = video start time (UTC) + frame index / frame rate
  position         = straight-line interpolation between the two GPS points
                     just before and just after that time

Limitations to state in the thesis:
- the logged position is the VEHICLE's position, a few metres before the damage;
- phone GPS is typically accurate to several metres.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class TrackPoint:
    t: float                 # seconds since 1970-01-01 UTC
    lat: float
    lon: float
    speed: float | None = None   # metres per second, when the logger recorded it


@dataclass(frozen=True)
class Position:
    lat: float
    lon: float
    speed_mps: float | None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in metres between two points on the Earth's surface."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


class GpsTrack:
    """A GPS track sorted by time, with position lookup by time."""

    def __init__(self, points: list[TrackPoint]):
        pts = sorted(points, key=lambda p: p.t)
        # Drop points with a repeated timestamp (some loggers write duplicates).
        cleaned: list[TrackPoint] = []
        for p in pts:
            if cleaned and p.t <= cleaned[-1].t:
                continue
            cleaned.append(p)
        if len(cleaned) < 2:
            raise ValueError("A GPS track needs at least two points with different times.")
        self.points = cleaned
        self._times = [p.t for p in cleaned]

    # ---- loading ------------------------------------------------------------------

    @classmethod
    def from_gpx(cls, path: str | Path) -> "GpsTrack":
        import gpxpy

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"GPX file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            gpx = gpxpy.parse(fh)
        points: list[TrackPoint] = []
        without_time = 0
        for track in gpx.tracks:
            for segment in track.segments:
                for p in segment.points:
                    if p.time is None:
                        without_time += 1
                        continue
                    when = p.time if p.time.tzinfo else p.time.replace(tzinfo=timezone.utc)
                    points.append(TrackPoint(t=when.timestamp(), lat=p.latitude, lon=p.longitude, speed=p.speed))
        if len(points) < 2:
            raise ValueError(
                f"{path.name} has {len(points)} track point(s) with a time stamp "
                f"({without_time} without). The GPS logger must record time for every point."
            )
        return cls(points)

    # ---- queries ------------------------------------------------------------------

    @property
    def start(self) -> datetime:
        return datetime.fromtimestamp(self._times[0], tz=timezone.utc)

    @property
    def end(self) -> datetime:
        return datetime.fromtimestamp(self._times[-1], tz=timezone.utc)

    def position_at(self, when: datetime | float, max_gap_s: float = float("inf")) -> Position | None:
        """Interpolated position at a time, or None when the time is outside the
        track or falls inside a GPS gap longer than max_gap_s."""
        t = when.timestamp() if isinstance(when, datetime) else float(when)
        if t < self._times[0] or t > self._times[-1]:
            return None
        i = bisect.bisect_right(self._times, t)
        if i >= len(self.points):       # exactly the last point
            i = len(self.points) - 1
        a, b = self.points[i - 1], self.points[i]
        gap = b.t - a.t
        if gap > max_gap_s:
            return None
        f = (t - a.t) / gap
        lat = a.lat + f * (b.lat - a.lat)
        lon = a.lon + f * (b.lon - a.lon)
        if a.speed is not None and b.speed is not None:
            speed = a.speed + f * (b.speed - a.speed)
        else:
            speed = haversine_m(a.lat, a.lon, b.lat, b.lon) / gap
        return Position(lat=lat, lon=lon, speed_mps=speed)

    def distance_km(self, start: datetime | float | None = None, end: datetime | float | None = None) -> float:
        """Distance driven along the track, optionally only between two times."""
        t0 = self._times[0] if start is None else (start.timestamp() if isinstance(start, datetime) else float(start))
        t1 = self._times[-1] if end is None else (end.timestamp() if isinstance(end, datetime) else float(end))
        t0 = max(t0, self._times[0])
        t1 = min(t1, self._times[-1])
        if t1 <= t0:
            return 0.0
        path = self.path_between(t0, t1)
        metres = sum(haversine_m(a[0], a[1], b[0], b[1]) for a, b in zip(path, path[1:]))
        return metres / 1000.0

    def path_between(self, t0: float, t1: float) -> list[tuple[float, float]]:
        """The (lat, lon) points of the route between two times, ends interpolated."""
        t0 = max(t0, self._times[0])
        t1 = min(t1, self._times[-1])
        if t1 <= t0:
            return []
        out: list[tuple[float, float]] = []
        first = self.position_at(t0)
        if first:
            out.append((first.lat, first.lon))
        for p in self.points:
            if t0 < p.t < t1:
                out.append((p.lat, p.lon))
        last = self.position_at(t1)
        if last:
            out.append((last.lat, last.lon))
        return out


# --------------------------------------------------------------------------- time


def parse_start_time(text: str, default_timezone: str) -> datetime:
    """Turn typed text into a UTC time.

    Accepted: "2026-11-20 10:15:03", "2026-11-20T10:15:03.5", with an optional
    "Z" or offset such as "+06:00" at the end. Without a zone, the time is taken
    to be local time in `default_timezone` (Asia/Dhaka in the default config).
    """
    cleaned = text.strip()
    if cleaned[-1:] in ("Z", "z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        when = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Cannot read the time '{text}'. Use the form 2026-11-20 10:15:03 "
            f"(local time) or 2026-11-20T04:15:03Z (UTC)."
        ) from exc
    if when.tzinfo is None:
        when = when.replace(tzinfo=ZoneInfo(default_timezone))
    return when.astimezone(timezone.utc)


def to_iso_utc(when: datetime) -> str:
    """UTC time as text for the database, e.g. 2026-11-20T04:15:03.500Z."""
    when = when.astimezone(timezone.utc)
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"


def from_iso_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def frame_time(video_start_utc: datetime, video_time_s: float) -> datetime:
    """UTC time of a frame, given how many seconds into the video it is."""
    return video_start_utc + timedelta(seconds=video_time_s)
