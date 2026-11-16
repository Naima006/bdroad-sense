"""End-to-end software test: generated video + synthetic GPX -> rows in SQLite.

Uses the scripted stand-in detector, so every expected row is known exactly.
This checks GPS synchronisation and logging. It is not a detection-accuracy test.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import cv2
import pytest

from bdroad.geo import haversine_m
from bdroad.pipeline import VideoSourceError, run_session
from bdroad.store import Store
from bdroad.synthetic import SCRIPTED_MODEL_NAME, ScriptedDetector, SyntheticDrive

START = datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def drive() -> SyntheticDrive:
    return SyntheticDrive(width=320, height=180, fps=10.0)


@pytest.fixture(scope="module")
def files(drive, tmp_path_factory):
    folder = tmp_path_factory.mktemp("session")
    return drive.write_video(folder / "drive.mp4"), drive.write_gpx(folder / "drive.gpx", START)


@pytest.fixture()
def logged(cfg, drive, files):
    """Run one full session and hand back (store, summary, totals)."""
    video, gpx = files
    store = Store(cfg.paths.database)
    summary, totals = run_session(
        cfg, video, ScriptedDetector(drive), store=store, gpx_path=gpx, video_start_utc=START,
        road_name="Synthetic test road", notes="pytest",
    )
    yield store, summary, totals
    store.close()


def test_session_row_records_model_and_thresholds(logged, cfg, drive):
    store, summary, totals = logged
    s = store.session(totals["session_id"])
    assert s["status"] == "finished"
    assert s["road_name"] == "Synthetic test road"
    assert s["model_name"] == SCRIPTED_MODEL_NAME
    assert s["weights_sha256"]
    assert s["label_version"] == cfg.model.label_version
    assert s["conf_threshold"] == cfg.alerts.min_confidence
    assert s["detector_conf"] == cfg.model.conf
    assert s["imgsz"] == cfg.model.imgsz
    assert s["frame_rate"] == pytest.approx(10.0)
    assert s["n_frames"] == drive.n_frames
    assert s["video_start_utc"] == "2026-11-20T04:00:00.000Z"
    assert s["frames_without_gps"] == 0
    assert s["notes"] == "pytest"


def test_distance_and_route_come_from_the_gps_track(logged, drive):
    store, _, totals = logged
    s = store.session(totals["session_id"])
    # 8 m/s for 23.9 s of video (the last frame starts at 23.9 s).
    assert s["distance_km"] == pytest.approx(8.0 * 23.9 / 1000, abs=0.002)
    route = json.loads(s["route_json"])
    assert len(route) >= 20
    assert haversine_m(*route[0], *drive.position_at_distance(0.0)) < 0.5


def test_only_in_zone_detections_are_stored(logged):
    store, _, totals = logged
    rows = store.detections(session_id=totals["session_id"])
    assert len(rows) == totals["rows_written"] > 0
    assert all(r["in_zone"] == 1 for r in rows)
    # Hazard 4 is on the roadside and must never be stored.
    assert {r["track_id"] for r in rows} == {1, 2, 3, 5, 6, 7}


def test_every_row_has_the_vehicle_position_of_its_frame(logged, drive):
    store, _, totals = logged
    rows = store.detections(session_id=totals["session_id"])
    for r in rows[:: max(1, len(rows) // 40)]:
        expected = drive.position_at_distance(drive.vehicle_distance(r["video_time_s"]))
        assert haversine_m(r["latitude"], r["longitude"], *expected) < 0.2
        assert r["speed_mps"] == pytest.approx(8.0, abs=0.1)
        expected_time = START + timedelta(seconds=r["video_time_s"])
        assert r["utc_time"].startswith(expected_time.strftime("%Y-%m-%dT%H:%M:%S"))
        assert r["video_time_s"] == pytest.approx(r["frame_index"] / drive.fps)


def test_alert_is_marked_on_exactly_one_row_per_alerting_track(logged):
    store, summary, totals = logged
    rows = store.detections(session_id=totals["session_id"])
    alert_rows = [r for r in rows if r["alert_fired"]]
    assert sorted(r["track_id"] for r in alert_rows) == [1, 3]
    assert [a.track_id for a in summary.alerts] == [1, 3]
    assert all(r["class_name"] == "D40_Pothole" for r in alert_rows)


def test_severity_and_boxes_are_stored(logged, drive):
    store, _, totals = logged
    for r in store.detections(session_id=totals["session_id"]):
        assert 0.0 <= r["severity_score"] <= 1.0
        assert r["severity_level"] in ("LOW", "MEDIUM", "HIGH")
        assert 0 <= r["x1"] < r["x2"] <= drive.width
        assert 0 <= r["y1"] < r["y2"] <= drive.height
        assert r["class_id"] in (0, 1, 2, 3)


def test_snapshots_are_saved_for_confident_tracks_only(logged, cfg):
    store, _, totals = logged
    rows = store.detections(session_id=totals["session_id"])
    with_snapshot = {r["track_id"]: r["snapshot_path"] for r in rows if r["snapshot_path"]}
    # Track 6 never reaches confidence 0.25, so it gets no picture.
    assert set(with_snapshot) == {1, 2, 3, 5, 7}
    for rel in with_snapshot.values():
        picture = cfg.paths.snapshots_dir / rel
        assert picture.is_file()
        img = cv2.imread(str(picture))
        assert img is not None and img.shape[0] >= 4 and img.shape[1] >= 4


def test_wrong_start_time_is_reported_not_hidden(cfg, drive, files):
    video, gpx = files
    with Store(cfg.paths.database) as store:
        _, totals = run_session(
            cfg, video, ScriptedDetector(drive), store=store, gpx_path=gpx,
            video_start_utc=START + timedelta(hours=6),     # a typical time-zone mistake
        )
        assert totals["frames_without_gps"] == totals["frames_logged"] == drive.n_frames
        rows = store.detections(session_id=totals["session_id"])
        assert rows and all(r["latitude"] is None for r in rows)
        assert all(r["utc_time"] is not None for r in rows)
        assert store.session(totals["session_id"])["distance_km"] == 0.0


def test_gpx_without_start_time_is_refused(cfg, drive, files):
    video, gpx = files
    with Store(cfg.paths.database) as store:
        with pytest.raises(ValueError, match="start time"):
            run_session(cfg, video, ScriptedDetector(drive), store=store, gpx_path=gpx)
        assert store.sessions() == []          # no half-made session left behind


def test_missing_video_leaves_no_session(cfg, drive, tmp_path):
    with Store(cfg.paths.database) as store:
        with pytest.raises(VideoSourceError):
            run_session(cfg, tmp_path / "none.mp4", ScriptedDetector(drive), store=store)
        assert store.sessions() == []


def test_session_without_gps_still_logs_detections(cfg, drive, files):
    video, _ = files
    with Store(cfg.paths.database) as store:
        _, totals = run_session(cfg, video, ScriptedDetector(drive), store=store, max_frames=60)
        s = store.session(totals["session_id"])
        assert s["distance_km"] is None and s["gpx_path"] is None
        rows = store.detections(session_id=totals["session_id"])
        assert rows and all(r["latitude"] is None and r["utc_time"] is None for r in rows)


def test_nothing_is_stored_without_a_store(cfg, drive, files):
    video, _ = files
    summary, totals = run_session(cfg, video, ScriptedDetector(drive), max_frames=30)
    assert totals is None
    assert summary.frames_processed == 30
    assert not cfg.paths.database.exists()


def test_detect_every_two_logs_only_detector_frames(cfg, drive, files):
    video, gpx = files
    cfg2 = cfg.with_overrides(model={"detect_every": 2})
    with Store(cfg.paths.database) as store:
        _, totals = run_session(cfg2, video, ScriptedDetector(drive), store=store, gpx_path=gpx, video_start_utc=START)
        rows = store.detections(session_id=totals["session_id"])
        assert all(r["frame_index"] % 2 == 0 for r in rows)
        assert store.session(totals["session_id"])["detect_every"] == 2
