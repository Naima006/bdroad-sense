"""Checks on the generated test data itself (so later tests can rely on it)."""

from __future__ import annotations

from datetime import datetime, timezone

import cv2
import pytest

from bdroad.geo import GpsTrack, haversine_m
from bdroad.roi import HazardZone
from bdroad.synthetic import DEFAULT_HAZARDS, ScriptedDetector, SyntheticDrive

START = datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc)


def small_drive(**kw) -> SyntheticDrive:
    return SyntheticDrive(width=320, height=180, fps=10.0, **kw)


def test_video_file_has_expected_size_and_length(tmp_path):
    drive = small_drive(duration_s=2.0)
    path = drive.write_video(tmp_path / "v.mp4")
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 180
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == drive.n_frames == 20


def test_gpx_matches_the_drive(tmp_path):
    drive = small_drive()
    track = GpsTrack.from_gpx(drive.write_gpx(tmp_path / "t.gpx", START))
    # The track covers the whole video with a margin on both sides.
    assert track.start.timestamp() < START.timestamp()
    assert track.end.timestamp() > START.timestamp() + drive.duration_s
    # After 10 s at 8 m/s the vehicle is 80 m along the road.
    pos = track.position_at(START.timestamp() + 10.0)
    lat, lon = drive.position_at_distance(80.0)
    assert haversine_m(pos.lat, pos.lon, lat, lon) < 0.1
    assert pos.speed_mps == pytest.approx(8.0, abs=0.05)


def test_blobs_grow_and_move_down_as_they_get_nearer():
    drive = small_drive()
    pothole = DEFAULT_HAZARDS[0]            # 30 m along the road
    far = drive.hazard_box(pothole, 1.0)    # 22 m ahead
    near = drive.hazard_box(pothole, 3.0)   # 6 m ahead
    assert far is not None and near is not None
    assert near[3] > far[3]                                   # lower in the frame
    assert (near[2] - near[0]) > (far[2] - far[0])            # wider
    assert drive.hazard_box(pothole, 0.0) is not None         # exactly 30 m ahead: just visible
    assert drive.hazard_box(pothole, 3.5) is None             # 2 m ahead: already under the car


def test_scripted_detector_reports_the_drawn_blobs(cfg):
    drive = small_drive()
    detector = ScriptedDetector(drive)
    zone = HazardZone.from_fractions(cfg.zone.polygon, drive.width, drive.height)
    seen_in_zone, seen_anywhere = set(), set()
    for i in range(drive.n_frames):
        detector.frame_index = i
        for d in detector.track(None):
            seen_anywhere.add(d.track_id)
            if zone.contains_box(*d.box):
                seen_in_zone.add(d.track_id)
    assert seen_anywhere == {1, 2, 3, 4, 5, 6, 7}
    # Hazard 4 is on the roadside: drawn and "detected", but never inside the zone.
    assert seen_in_zone == {1, 2, 3, 5, 6, 7}


def test_weak_hazard_never_reaches_alert_confidence(cfg):
    drive = small_drive()
    confidences = [d.confidence for i in range(drive.n_frames) for d in drive.scripted_detections(i) if d.track_id == 6]
    assert confidences and max(confidences) < cfg.alerts.min_confidence
