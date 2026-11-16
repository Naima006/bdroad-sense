from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from bdroad.geo import (
    GpsTrack,
    TrackPoint,
    frame_time,
    from_iso_utc,
    haversine_m,
    parse_start_time,
    to_iso_utc,
)

T0 = datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc).timestamp()

GPX_TEXT = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><name>t</name><trkseg>
    <trkpt lat="24.9000" lon="91.8700"><time>2026-11-20T04:00:00Z</time></trkpt>
    <trkpt lat="24.9010" lon="91.8700"><time>2026-11-20T04:00:10Z</time></trkpt>
    <trkpt lat="24.9020" lon="91.8700"><time>2026-11-20T04:00:20Z</time></trkpt>
  </trkseg></trk>
</gpx>
"""


def straight_track() -> GpsTrack:
    # Three points going north, 10 s apart.
    return GpsTrack(
        [
            TrackPoint(T0, 24.9000, 91.8700),
            TrackPoint(T0 + 10, 24.9010, 91.8700),
            TrackPoint(T0 + 20, 24.9020, 91.8700),
        ]
    )


def test_haversine_known_distances():
    assert haversine_m(24.9, 91.87, 24.9, 91.87) == 0.0
    # One degree of latitude is about 111.2 km everywhere.
    assert haversine_m(24.0, 91.0, 25.0, 91.0) == pytest.approx(111_195, rel=1e-3)
    # 0.001 degree of latitude is about 111 m.
    assert haversine_m(24.900, 91.87, 24.901, 91.87) == pytest.approx(111.2, abs=0.2)
    # Symmetric.
    assert haversine_m(24.9, 91.87, 24.95, 91.9) == pytest.approx(haversine_m(24.95, 91.9, 24.9, 91.87))


def test_interpolation_between_points():
    track = straight_track()
    mid = track.position_at(T0 + 5)
    assert mid.lat == pytest.approx(24.9005)
    assert mid.lon == pytest.approx(91.8700)
    quarter = track.position_at(T0 + 12.5)
    assert quarter.lat == pytest.approx(24.90125)


def test_exact_points_and_ends():
    track = straight_track()
    assert track.position_at(T0).lat == pytest.approx(24.9000)
    assert track.position_at(T0 + 10).lat == pytest.approx(24.9010)
    assert track.position_at(T0 + 20).lat == pytest.approx(24.9020)


def test_outside_track_gives_no_position():
    track = straight_track()
    assert track.position_at(T0 - 0.1) is None
    assert track.position_at(T0 + 20.1) is None


def test_long_gps_gap_gives_no_position():
    track = GpsTrack([TrackPoint(T0, 24.90, 91.87), TrackPoint(T0 + 60, 24.91, 91.87)])
    assert track.position_at(T0 + 30, max_gap_s=10) is None
    assert track.position_at(T0 + 30, max_gap_s=120) is not None


def test_speed_is_computed_when_logger_has_none():
    track = straight_track()
    # 111.2 m in 10 s
    assert track.position_at(T0 + 5).speed_mps == pytest.approx(11.12, abs=0.05)


def test_speed_is_interpolated_when_logger_has_it():
    track = GpsTrack([TrackPoint(T0, 24.90, 91.87, speed=4.0), TrackPoint(T0 + 10, 24.901, 91.87, speed=8.0)])
    assert track.position_at(T0 + 5).speed_mps == pytest.approx(6.0)


def test_distance_driven():
    track = straight_track()
    assert track.distance_km() == pytest.approx(0.2224, abs=0.001)
    assert track.distance_km(T0 + 5, T0 + 15) == pytest.approx(0.1112, abs=0.001)
    assert track.distance_km(T0 + 50, T0 + 60) == 0.0


def test_points_are_sorted_and_duplicates_dropped():
    track = GpsTrack(
        [
            TrackPoint(T0 + 10, 24.901, 91.87),
            TrackPoint(T0, 24.900, 91.87),
            TrackPoint(T0 + 10, 24.999, 91.87),   # same time again: ignored
        ]
    )
    assert len(track.points) == 2
    assert track.position_at(T0 + 5).lat == pytest.approx(24.9005)


def test_track_needs_two_points():
    with pytest.raises(ValueError):
        GpsTrack([TrackPoint(T0, 24.9, 91.87)])


def test_gpx_file_is_read(tmp_path):
    path = tmp_path / "t.gpx"
    path.write_text(GPX_TEXT, encoding="utf-8")
    track = GpsTrack.from_gpx(path)
    assert len(track.points) == 3
    assert track.start == datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc)
    assert track.end == datetime(2026, 11, 20, 4, 0, 20, tzinfo=timezone.utc)
    assert track.position_at(track.start + timedelta(seconds=15)).lat == pytest.approx(24.9015)


def test_gpx_without_times_is_rejected(tmp_path):
    path = tmp_path / "t.gpx"
    path.write_text(GPX_TEXT.replace("<time>2026-11-20T04:00:00Z</time>", "")
                    .replace("<time>2026-11-20T04:00:10Z</time>", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="time stamp"):
        GpsTrack.from_gpx(path)


def test_missing_gpx_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GpsTrack.from_gpx(tmp_path / "none.gpx")


def test_local_start_time_is_converted_to_utc():
    # Dhaka is 6 hours ahead of UTC all year.
    when = parse_start_time("2026-11-20 10:15:03", "Asia/Dhaka")
    assert when == datetime(2026, 11, 20, 4, 15, 3, tzinfo=timezone.utc)


def test_start_time_with_zone_is_respected():
    assert parse_start_time("2026-11-20T04:15:03Z", "Asia/Dhaka") == datetime(2026, 11, 20, 4, 15, 3, tzinfo=timezone.utc)
    assert parse_start_time("2026-11-20T10:15:03+06:00", "UTC") == datetime(2026, 11, 20, 4, 15, 3, tzinfo=timezone.utc)


def test_unreadable_start_time():
    with pytest.raises(ValueError, match="Cannot read the time"):
        parse_start_time("20 Nov, quarter past ten", "Asia/Dhaka")


def test_iso_round_trip_and_frame_time():
    start = datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc)
    # Frame 45 of a 30 FPS video is 1.5 s after the start.
    when = frame_time(start, 45 / 30)
    assert to_iso_utc(when) == "2026-11-20T04:00:01.500Z"
    assert from_iso_utc(to_iso_utc(when)) == when
