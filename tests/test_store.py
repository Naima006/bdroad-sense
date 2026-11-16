from __future__ import annotations

import sqlite3

import pytest

from bdroad.store import DETECTION_COLUMNS, Store


def det_row(session_id: int, **changes) -> dict:
    row = {
        "session_id": session_id,
        "track_id": 1,
        "frame_index": 0,
        "video_time_s": 0.0,
        "utc_time": "2026-11-20T04:00:00.000Z",
        "latitude": 24.9,
        "longitude": 91.87,
        "speed_mps": 8.0,
        "class_id": 2,
        "class_name": "D40_Pothole",
        "confidence": 0.6,
        "x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 90.0,
        "in_zone": 1,
        "severity_score": 0.4,
        "severity_level": "MEDIUM",
        "alert_fired": 0,
        "snapshot_path": None,
    }
    row.update(changes)
    assert set(row) == set(DETECTION_COLUMNS)
    return row


@pytest.fixture()
def store(tmp_path):
    with Store(tmp_path / "sub" / "t.sqlite") as s:
        yield s


def test_database_file_and_tables_are_created(tmp_path):
    path = tmp_path / "new_folder" / "t.sqlite"
    Store(path).close()
    assert path.is_file()
    con = sqlite3.connect(path)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert {"sessions", "detections", "hazards"} <= names


def test_session_round_trip(store):
    sid = store.create_session(
        video_path="v.mp4", road_name="Test Road", model_name="yolo11s", weights_sha256="abc",
        label_version="v1", conf_threshold=0.25, imgsz=640, frame_rate=30.0,
    )
    s = store.session(sid)
    assert s["road_name"] == "Test Road"
    assert s["weights_sha256"] == "abc"
    assert s["status"] == "running"
    assert s["created_utc"].endswith("Z")
    store.update_session(sid, status="finished", n_frames=100, distance_km=1.25)
    s = store.session(sid)
    assert (s["status"], s["n_frames"], s["distance_km"]) == ("finished", 100, 1.25)
    assert [x["id"] for x in store.sessions()] == [sid]


def test_unknown_session_field_is_rejected(store):
    with pytest.raises(KeyError):
        store.create_session(raod_name="typo")


def test_detection_round_trip(store):
    sid = store.create_session(road_name="R")
    store.add_detections([det_row(sid), det_row(sid, frame_index=1, confidence=0.7, alert_fired=1)])
    store.commit()
    rows = store.detections(session_id=sid)
    assert len(rows) == 2
    assert rows[1]["confidence"] == 0.7
    assert rows[0]["class_name"] == "D40_Pothole"
    assert rows[0]["hazard_id"] is None
    assert store.counts() == {"sessions": 1, "detections": 2, "alerts": 1, "hazards": 0}


def test_detections_without_position_are_stored_as_null(store):
    sid = store.create_session(road_name="R")
    store.add_detections([det_row(sid, latitude=None, longitude=None, speed_mps=None, utc_time=None)])
    store.commit()
    assert store.detections(session_id=sid)[0]["latitude"] is None
    assert store.detections(session_id=sid, only_located_in_zone=True) == []


def test_hazard_status_can_be_edited(store):
    hid = store.insert_hazard(class_name="D40_Pothole", latitude=24.9, longitude=91.87, status="open")
    store.set_hazard_status(hid, "repaired")
    assert store.hazard(hid)["status"] == "repaired"
    with pytest.raises(ValueError):
        store.set_hazard_status(hid, "fixed")


def test_deleting_a_session_removes_its_detections(store):
    a = store.create_session(road_name="A")
    b = store.create_session(road_name="B")
    store.add_detections([det_row(a), det_row(b)])
    store.commit()
    store.delete_session(a)
    assert [d["session_id"] for d in store.detections()] == [b]
    assert store.session(a) is None


def test_data_survives_reopening(tmp_path):
    path = tmp_path / "t.sqlite"
    with Store(path) as s:
        sid = s.create_session(road_name="R")
        s.add_detections([det_row(sid)])
    with Store(path) as s:
        assert len(s.detections()) == 1
