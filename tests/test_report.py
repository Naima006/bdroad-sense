"""Module 4 tests: summaries, ranking and export files, on hand-made database rows."""

from __future__ import annotations

import csv
import json

import pytest

from bdroad.dedup import merge_session
from bdroad.report import (
    export_csv,
    export_geojson,
    export_pdf,
    hazards_frame,
    priority_list,
    road_summary,
    session_trend,
    sessions_frame,
)
from bdroad.store import Store

from test_store import det_row

LAT, LON, M = 24.9, 91.87, 1 / 111_195
CLASSES = ["D00_Longitudinal_Crack", "D20_Alligator_Crack", "D40_Pothole", "Other_Surface_Damage"]


def add_track(store, sid, track, north_m, cls, level="LOW", score=0.2, minute=0):
    store.add_detections([
        det_row(sid, track_id=track, frame_index=f, confidence=0.5 + 0.1 * f, latitude=LAT + north_m * M,
                class_name=cls, class_id=CLASSES.index(cls), severity_level=level, severity_score=score,
                utc_time=f"2026-11-20T04:{minute:02d}:0{f}.000Z")
        for f in range(2)
    ])
    store.commit()


@pytest.fixture()
def store(cfg):
    """Two roads. Airport Road is driven twice (1.0 km and 1.2 km), Zindabazar Road once (0.5 km)."""
    with Store(cfg.paths.database) as s:
        a1 = s.create_session(road_name="Airport Road", distance_km=1.0, video_start_utc="2026-11-20T04:00:00.000Z",
                              model_name="yolo11s (best.pt)", weights_sha256="a" * 64, label_version="v1",
                              conf_threshold=0.25, imgsz=640, route_json=json.dumps([[LAT, LON], [LAT + 0.001, LON]]))
        add_track(s, a1, 1, 0, "D40_Pothole", "MEDIUM", 0.40)
        add_track(s, a1, 2, 100, "D20_Alligator_Crack", "MEDIUM", 0.35)
        add_track(s, a1, 3, 200, "D40_Pothole", "LOW", 0.10)
        add_track(s, a1, 4, 300, "D40_Pothole", "HIGH", 0.70)
        merge_session(s, a1, cfg)
        a2 = s.create_session(road_name="Airport Road", distance_km=1.2, video_start_utc="2026-11-22T04:00:00.000Z",
                              model_name="yolo11s (best.pt)", weights_sha256="a" * 64, label_version="v1",
                              conf_threshold=0.25, imgsz=640)
        add_track(s, a2, 1, 2, "D40_Pothole", "MEDIUM", 0.45, minute=10)             # same as a1 track 1
        add_track(s, a2, 2, 101, "D20_Alligator_Crack", "MEDIUM", 0.30, minute=11)   # same as a1 track 2
        merge_session(s, a2, cfg)
        z = s.create_session(road_name="Zindabazar Road", distance_km=0.5, video_start_utc="2026-11-21T04:00:00.000Z",
                             model_name="yolo11s (best.pt)", weights_sha256="a" * 64, label_version="v1",
                             conf_threshold=0.25, imgsz=640)
        add_track(s, z, 1, 5000, "Other_Surface_Damage", "LOW", 0.15, minute=20)
        merge_session(s, z, cfg)
        yield s


def test_road_summary(store):
    sessions, hazards = sessions_frame(store), hazards_frame(store)
    summary = road_summary(sessions, hazards, CLASSES).set_index("road")
    airport = summary.loc["Airport Road"]
    assert airport["sessions"] == 2
    assert airport["km_driven"] == pytest.approx(2.2)
    assert airport["road_length_km"] == pytest.approx(1.2)        # the longest single drive
    assert airport["active_hazards"] == 4
    assert (airport["Pothole"], airport["Alligator Crack"], airport["Other Surface Damage"]) == (3, 1, 0)
    assert airport["hazards_per_km"] == pytest.approx(4 / 1.2)
    assert airport["highest_severity"] == "HIGH"
    zinda = summary.loc["Zindabazar Road"]
    assert (zinda["active_hazards"], zinda["highest_severity"]) == (1, "LOW")
    assert zinda["hazards_per_km"] == pytest.approx(2.0)


def test_priority_order_is_severity_then_observations_then_class_weight(store, cfg):
    hazards = hazards_frame(store)
    ranked = priority_list(hazards, cfg.severity.class_weights)
    assert ranked["rank"].tolist() == [1, 2, 3, 4, 5]
    got = list(zip(ranked["label"], ranked["max_severity"], ranked["n_observations"]))
    assert got == [
        ("Pothole", "HIGH", 1),              # highest severity first
        ("Pothole", "MEDIUM", 2),            # MEDIUM, seen twice, pothole outweighs alligator
        ("Alligator Crack", "MEDIUM", 2),
        ("Pothole", "LOW", 1),               # LOW: pothole (1.0) before other (0.5)
        ("Other Surface Damage", "LOW", 1),
    ]


def test_repaired_and_false_alarms_leave_the_reports(store, cfg):
    hazards = hazards_frame(store)
    top = int(priority_list(hazards, cfg.severity.class_weights).iloc[0]["id"])
    store.set_hazard_status(top, "repaired")
    hazards = hazards_frame(store)
    ranked = priority_list(hazards, cfg.severity.class_weights)
    assert top not in ranked["id"].tolist() and len(ranked) == 4
    summary = road_summary(sessions_frame(store), hazards, CLASSES).set_index("road")
    assert summary.loc["Airport Road", "active_hazards"] == 3
    assert summary.loc["Airport Road", "highest_severity"] == "MEDIUM"


def test_session_trend(store):
    trend = session_trend(store, sessions_frame(store), CLASSES)
    airport = trend[trend["road"] == "Airport Road"]
    assert airport["observed"].tolist() == [4, 2]              # first drive saw 4 hazards, second drive 2
    assert airport["Pothole"].tolist() == [3, 1]
    assert airport["observed_per_km"].tolist() == pytest.approx([4.0, 2 / 1.2])


def test_csv_export(store, tmp_path):
    path = export_csv(hazards_frame(store), tmp_path / "out" / "hazards.csv")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    assert {"id", "class_name", "max_severity", "latitude", "longitude", "status", "road_name"} <= set(rows[0])
    assert sorted(r["class_name"] for r in rows).count("D40_Pothole") == 3


def test_geojson_export_is_valid_and_uses_lon_lat_order(store, tmp_path):
    path = export_geojson(hazards_frame(store), tmp_path / "hazards.geojson", sessions_frame(store))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    points = [f for f in data["features"] if f["geometry"]["type"] == "Point"]
    lines = [f for f in data["features"] if f["geometry"]["type"] == "LineString"]
    assert len(points) == 5 and len(lines) == 1
    lon, lat = points[0]["geometry"]["coordinates"]
    assert 91 < lon < 92 and 24 < lat < 26
    assert points[0]["properties"]["kind"] == "hazard"
    assert lines[0]["geometry"]["coordinates"][0] == [LON, LAT]


def test_pdf_report_is_written(store, cfg, tmp_path):
    path = export_pdf(store, cfg, tmp_path / "report.pdf")
    data = path.read_bytes()
    assert data[:5] == b"%PDF-" and len(data) > 5000
    assert not path.with_suffix(".map.png").exists()             # the temporary map picture is removed
    one_road = export_pdf(store, cfg, tmp_path / "zinda.pdf", road="Zindabazar Road")
    assert one_road.read_bytes()[:5] == b"%PDF-"


def test_reports_work_on_an_empty_database(cfg, tmp_path):
    with Store(cfg.paths.database) as empty:
        sessions, hazards = sessions_frame(empty), hazards_frame(empty)
        assert road_summary(sessions, hazards, CLASSES).empty
        assert priority_list(hazards, cfg.severity.class_weights).empty
        assert session_trend(empty, sessions, CLASSES).empty
        assert export_pdf(empty, cfg, tmp_path / "empty.pdf").read_bytes()[:5] == b"%PDF-"


def test_non_latin_road_name_does_not_break_the_pdf(store, cfg, tmp_path):
    store.create_session(road_name="জিন্দাবাজার রোড", distance_km=0.3)
    assert export_pdf(store, cfg, tmp_path / "bangla.pdf").read_bytes()[:5] == b"%PDF-"
