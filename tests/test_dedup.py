from __future__ import annotations

import pytest

from bdroad.dedup import (
    HazardState,
    Observation,
    assign_observations,
    collapse_tracks,
    merge_session,
    rebuild_hazards,
)
from bdroad.geo import haversine_m
from bdroad.store import Store

from test_store import det_row

LAT, LON = 24.9000, 91.8700
M = 1 / 111_195   # one metre expressed in degrees of latitude


def obs(session_id=1, track_id=1, class_name="D40_Pothole", north_m=0.0, conf=0.6, t="2026-11-20T04:00:00.000Z"):
    return Observation(
        session_id=session_id, track_id=track_id, class_name=class_name,
        lat=LAT + north_m * M, lon=LON, utc_time=t, confidence=conf,
        severity_score=0.4, severity_level="MEDIUM", snapshot_path=None,
    )


# ------------------------------------------------------------------ pure merge logic


def test_nearby_same_class_observations_merge():
    hazards = assign_observations([], [obs(track_id=1), obs(track_id=2, north_m=6)], radius_m=10)
    assert len(hazards) == 1
    assert hazards[0].n == 2
    # The hazard sits at the average position, 3 m north of the first observation.
    assert haversine_m(LAT, LON, hazards[0].lat, hazards[0].lon) == pytest.approx(3.0, abs=0.05)


def test_far_observations_stay_separate():
    hazards = assign_observations([], [obs(track_id=1), obs(track_id=2, north_m=25)], radius_m=10)
    assert len(hazards) == 2


def test_different_classes_never_merge():
    hazards = assign_observations(
        [], [obs(track_id=1), obs(track_id=2, class_name="D20_Alligator_Crack", north_m=1)], radius_m=10
    )
    assert sorted(h.class_name for h in hazards) == ["D20_Alligator_Crack", "D40_Pothole"]


def test_observation_joins_the_nearest_hazard():
    a = HazardState(class_name="D40_Pothole", lat=LAT, lon=LON, n=1, id=1)
    b = HazardState(class_name="D40_Pothole", lat=LAT + 12 * M, lon=LON, n=1, id=2)
    assign_observations([a, b], [obs(track_id=9, north_m=8)], radius_m=10)
    assert (a.n, b.n) == (1, 2)   # 8 m from a, 4 m from b


def test_radius_is_respected_exactly():
    assert len(assign_observations([], [obs(track_id=1), obs(track_id=2, north_m=9.9)], radius_m=10)) == 1
    assert len(assign_observations([], [obs(track_id=1), obs(track_id=2, north_m=10.2)], radius_m=10)) == 2


def test_collapse_keeps_best_frame_of_each_track():
    rows = [
        det_row(1, track_id=5, frame_index=0, confidence=0.30, latitude=LAT, severity_score=0.2, severity_level="LOW"),
        det_row(1, track_id=5, frame_index=1, confidence=0.80, latitude=LAT + 2 * M, severity_score=0.3, severity_level="LOW"),
        det_row(1, track_id=5, frame_index=2, confidence=0.50, latitude=LAT + 4 * M, severity_score=0.7, severity_level="HIGH",
                snapshot_path="snap.jpg"),
        det_row(1, track_id=6, frame_index=2, confidence=0.40, latitude=LAT + 50 * M),
    ]
    out = collapse_tracks(rows, min_confidence=0.25)
    assert len(out) == 2
    five = next(o for o in out if o.track_id == 5)
    assert five.confidence == 0.80
    assert five.lat == pytest.approx(LAT + 2 * M)      # position of the best-confidence frame
    assert five.severity_level == "HIGH"               # highest severity seen on the track
    assert five.snapshot_path == "snap.jpg"


def test_collapse_drops_weak_unlocated_and_untracked():
    rows = [
        det_row(1, track_id=1, confidence=0.20),                       # best confidence below the threshold
        det_row(1, track_id=2, latitude=None, longitude=None),         # no GPS position
        det_row(1, track_id=None),                                     # no track ID
        det_row(1, track_id=3, in_zone=0),                             # outside the zone
    ]
    assert collapse_tracks(rows, min_confidence=0.25) == []


# ------------------------------------------------------------------- with a database


@pytest.fixture()
def store(tmp_path):
    with Store(tmp_path / "t.sqlite") as s:
        yield s


def add_track(store, session_id, track_id, north_m, class_name="D40_Pothole", conf=0.6, minute=0):
    store.add_detections(
        [
            det_row(
                session_id, track_id=track_id, frame_index=f, confidence=conf - 0.05 * (2 - f),
                latitude=LAT + north_m * M, class_name=class_name,
                utc_time=f"2026-11-20T04:{minute:02d}:0{f}.000Z",
            )
            for f in range(3)
        ]
    )
    store.commit()


def test_merge_session_builds_hazards(store, cfg):
    s1 = store.create_session(road_name="Airport Road")
    add_track(store, s1, 1, north_m=0)
    add_track(store, s1, 2, north_m=100)
    add_track(store, s1, 3, north_m=100, class_name="D20_Alligator_Crack")
    result = merge_session(store, s1, cfg)
    assert result == {"observations": 3, "new_hazards": 3, "updated_hazards": 0}
    hazards = store.hazards()
    assert len(hazards) == 3
    assert all(h["n_observations"] == 1 and h["n_sessions"] == 1 for h in hazards)
    assert all(h["status"] == "open" and h["road_name"] == "Airport Road" for h in hazards)
    assert all(d["hazard_id"] is not None for d in store.detections())


def test_second_session_adds_evidence_to_same_hazard(store, cfg):
    s1 = store.create_session(road_name="Airport Road")
    add_track(store, s1, 1, north_m=0)
    merge_session(store, s1, cfg)
    s2 = store.create_session(road_name="Airport Road")
    add_track(store, s2, 1, north_m=4, minute=30)     # same pothole, GPS 4 m off
    add_track(store, s2, 2, north_m=300, minute=31)   # a new one
    result = merge_session(store, s2, cfg)
    assert result == {"observations": 2, "new_hazards": 1, "updated_hazards": 1}
    first = store.hazard(1)
    assert (first["n_observations"], first["n_sessions"]) == (2, 2)
    assert first["first_seen"].startswith("2026-11-20T04:00")
    assert first["last_seen"].startswith("2026-11-20T04:30")
    assert haversine_m(LAT, LON, first["latitude"], first["longitude"]) == pytest.approx(2.0, abs=0.05)


def test_merging_twice_changes_nothing(store, cfg):
    s1 = store.create_session(road_name="R")
    add_track(store, s1, 1, north_m=0)
    merge_session(store, s1, cfg)
    again = merge_session(store, s1, cfg)
    assert again == {"observations": 0, "new_hazards": 0, "updated_hazards": 0}
    assert store.hazard(1)["n_observations"] == 1


def test_status_survives_new_sessions(store, cfg):
    s1 = store.create_session(road_name="R")
    add_track(store, s1, 1, north_m=0)
    merge_session(store, s1, cfg)
    store.set_hazard_status(1, "verified")
    s2 = store.create_session(road_name="R")
    add_track(store, s2, 7, north_m=3, minute=10)
    merge_session(store, s2, cfg)
    assert store.hazard(1)["status"] == "verified"
    assert len(store.hazards()) == 1


def test_rebuild_after_deleting_a_session_keeps_ids_and_status(store, cfg):
    s1 = store.create_session(road_name="R")
    add_track(store, s1, 1, north_m=0)
    add_track(store, s1, 2, north_m=200)
    merge_session(store, s1, cfg)
    s2 = store.create_session(road_name="R")
    add_track(store, s2, 1, north_m=2, minute=10)
    add_track(store, s2, 2, north_m=500, minute=11)
    merge_session(store, s2, cfg)
    by_north = {round(haversine_m(LAT, LON, h["latitude"], h["longitude"]), -1): h["id"] for h in store.hazards()}
    far_id = by_north[200.0]
    store.set_hazard_status(far_id, "repaired")

    store.delete_session(s2)
    result = rebuild_hazards(store, cfg)
    assert result["hazards"] == 2
    hazards = {h["id"]: h for h in store.hazards()}
    assert set(hazards) == {by_north[0.0], far_id}       # the hazard only seen in session 2 is gone
    assert hazards[far_id]["status"] == "repaired"         # status kept
    assert hazards[by_north[0.0]]["n_observations"] == 1   # session 2's observation removed
    assert hazards[by_north[0.0]]["n_sessions"] == 1
