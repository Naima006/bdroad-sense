"""Merge detections into hazards by GPS position.

Two steps (PROJECT_CONTEXT section 6.5):
1. One TRACK becomes one OBSERVATION: the frame where the tracked object had
   its highest confidence inside the hazard zone gives the position.
2. Observations of the same class within `merge_radius_m` of an existing hazard
   join that hazard. Otherwise they start a new hazard. This is a "greedy"
   merge: observations are handled one by one in time order.

Why greedy and not DBSCAN: hazard IDs stay the same when new sessions are
added, so a status typed into the dashboard ("repaired") is not lost.

A hazard seen in several sessions gains observations, which is evidence that it
is real. Within ONE session the tracker can lose and re-find the same damage,
which also adds an observation, so `n_sessions` is the stronger evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config
from .geo import haversine_m
from .severity import LEVEL_ORDER
from .store import Store


@dataclass
class Observation:
    """One tracked object in one session, reduced to its best frame."""

    session_id: int
    track_id: int
    class_name: str
    lat: float
    lon: float
    utc_time: str | None
    confidence: float
    severity_score: float | None
    severity_level: str | None
    snapshot_path: str | None


@dataclass
class HazardState:
    """A hazard as the merge step sees it: class, running-mean position, size."""

    class_name: str
    lat: float
    lon: float
    n: int
    id: int | None = None          # None until it is written to the database
    members: list[Observation] = field(default_factory=list)

    def add(self, obs: Observation) -> None:
        self.lat = (self.lat * self.n + obs.lat) / (self.n + 1)
        self.lon = (self.lon * self.n + obs.lon) / (self.n + 1)
        self.n += 1
        self.members.append(obs)


# ------------------------------------------------------------------- pure functions


def collapse_tracks(rows: list[dict], min_confidence: float) -> list[Observation]:
    """Reduce detection rows to one observation per (session, track).

    Rows must be in-zone detections that have a position. A track whose best
    confidence is below `min_confidence` is dropped.
    """
    groups: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        if r["track_id"] is None or r["latitude"] is None or r["longitude"] is None or not r["in_zone"]:
            continue
        groups.setdefault((r["session_id"], r["track_id"]), []).append(r)

    observations: list[Observation] = []
    for (session_id, track_id), group in groups.items():
        best = max(group, key=lambda r: (r["confidence"], -r["frame_index"]))
        if best["confidence"] < min_confidence:
            continue
        scored = [r for r in group if r["severity_score"] is not None]
        worst = max(scored, key=lambda r: r["severity_score"]) if scored else None
        snapshots = [r["snapshot_path"] for r in group if r["snapshot_path"]]
        # The class of a track can flicker between frames; use the class of the best frame.
        observations.append(
            Observation(
                session_id=session_id,
                track_id=track_id,
                class_name=best["class_name"],
                lat=best["latitude"],
                lon=best["longitude"],
                utc_time=best["utc_time"],
                confidence=best["confidence"],
                severity_score=worst["severity_score"] if worst else None,
                severity_level=worst["severity_level"] if worst else None,
                snapshot_path=snapshots[-1] if snapshots else None,
            )
        )
    observations.sort(key=lambda o: (o.utc_time or "", o.session_id, o.track_id))
    return observations


def assign_observations(
    hazards: list[HazardState], observations: list[Observation], radius_m: float
) -> list[HazardState]:
    """Greedy merge. Each observation joins the nearest same-class hazard within
    the radius, or starts a new hazard. Returns the full hazard list (existing
    ones updated in place, new ones appended with id None)."""
    for obs in observations:
        nearest: HazardState | None = None
        nearest_d = float("inf")
        for h in hazards:
            if h.class_name != obs.class_name:
                continue
            d = haversine_m(h.lat, h.lon, obs.lat, obs.lon)
            if d <= radius_m and d < nearest_d:
                nearest, nearest_d = h, d
        if nearest is None:
            nearest = HazardState(class_name=obs.class_name, lat=obs.lat, lon=obs.lon, n=0)
            hazards.append(nearest)
        nearest.add(obs)
    return hazards


# ------------------------------------------------------------------ database steps


def _recompute_hazard(store: Store, hazard_id: int, road_names: dict[int, str | None]) -> None:
    """Refresh a hazard's summary columns from the detections linked to it."""
    rows = store.detections(hazard_id=hazard_id, only_located_in_zone=True)
    obs = collapse_tracks(rows, min_confidence=0.0)
    if not obs:
        store.delete_hazard(hazard_id)
        return
    times = sorted(o.utc_time for o in obs if o.utc_time)
    scored = [o for o in obs if o.severity_score is not None]
    worst = max(scored, key=lambda o: (LEVEL_ORDER.get(o.severity_level or "LOW", 0), o.severity_score)) if scored else None
    with_snapshot = [o for o in obs if o.snapshot_path]
    representative = (
        max(with_snapshot, key=lambda o: (o.severity_score or 0.0, o.confidence)) if with_snapshot else None
    )
    first = min(obs, key=lambda o: (o.utc_time or "", o.session_id))
    store.update_hazard(
        hazard_id,
        latitude=sum(o.lat for o in obs) / len(obs),
        longitude=sum(o.lon for o in obs) / len(obs),
        first_seen=times[0] if times else None,
        last_seen=times[-1] if times else None,
        n_observations=len(obs),
        n_sessions=len({o.session_id for o in obs}),
        max_severity_score=worst.severity_score if worst else None,
        max_severity=worst.severity_level if worst else None,
        max_confidence=max(o.confidence for o in obs),
        snapshot_path=representative.snapshot_path if representative else None,
        road_name=road_names.get(first.session_id),
    )


def _hazard_states(store: Store) -> list[HazardState]:
    return [
        HazardState(class_name=h["class_name"], lat=h["latitude"], lon=h["longitude"], n=h["n_observations"], id=h["id"])
        for h in store.hazards()
    ]


def merge_session(store: Store, session_id: int, cfg: Config) -> dict[str, int]:
    """Merge the not-yet-merged tracks of one session into the hazards table.

    Safe to call twice: tracks that already belong to a hazard are skipped.
    Returns counts: observations, new_hazards, updated_hazards.
    """
    rows = store.detections(session_id=session_id, only_unassigned=True, only_located_in_zone=True)
    observations = collapse_tracks(rows, cfg.mapping.min_confidence)
    hazards = _hazard_states(store)
    existing_ids = {h.id for h in hazards}
    assign_observations(hazards, observations, cfg.mapping.merge_radius_m)

    road_names = {s["id"]: s["road_name"] for s in store.sessions()}
    new_count = 0
    touched: set[int] = set()
    for h in hazards:
        if not h.members:
            continue
        if h.id is None:
            h.id = store.insert_hazard(class_name=h.class_name, latitude=h.lat, longitude=h.lon, status="open")
            new_count += 1
        for obs in h.members:
            store.assign_track(obs.session_id, obs.track_id, h.id)
        touched.add(h.id)
    for hazard_id in touched:
        _recompute_hazard(store, hazard_id, road_names)
    store.commit()
    return {
        "observations": len(observations),
        "new_hazards": new_count,
        "updated_hazards": len(touched & existing_ids),
    }


def rebuild_hazards(store: Store, cfg: Config) -> dict[str, int]:
    """Throw the hazards table away and build it again from all detections.

    Needed after a session is deleted or the merge radius is changed. A rebuilt
    hazard that lies within the merge radius of an old hazard of the same class
    keeps that old hazard's ID and status, so dashboard edits survive.
    """
    old = store.hazards()
    store.clear_hazard_links()
    store.delete_all_hazards()

    rows = store.detections(only_located_in_zone=True)
    observations = collapse_tracks(rows, cfg.mapping.min_confidence)
    hazards = assign_observations([], observations, cfg.mapping.merge_radius_m)

    # Hand old IDs and statuses to the rebuilt hazards (nearest first, each old one used once).
    pairs = []
    for i, h in enumerate(hazards):
        for o in old:
            if o["class_name"] != h.class_name:
                continue
            d = haversine_m(h.lat, h.lon, o["latitude"], o["longitude"])
            if d <= cfg.mapping.merge_radius_m:
                pairs.append((d, i, o["id"]))
    pairs.sort()
    old_by_id = {o["id"]: o for o in old}
    taken_new: dict[int, int] = {}
    taken_old: set[int] = set()
    for _, i, old_id in pairs:
        if i in taken_new or old_id in taken_old:
            continue
        taken_new[i] = old_id
        taken_old.add(old_id)

    next_id = max([o["id"] for o in old], default=0) + 1
    road_names = {s["id"]: s["road_name"] for s in store.sessions()}
    kept = 0
    for i, h in enumerate(hazards):
        if i in taken_new:
            hazard_id, status = taken_new[i], old_by_id[taken_new[i]]["status"]
            kept += 1
        else:
            hazard_id, status = next_id, "open"
            next_id += 1
        h.id = store.insert_hazard(
            hazard_id=hazard_id, class_name=h.class_name, latitude=h.lat, longitude=h.lon, status=status
        )
        for obs in h.members:
            store.assign_track(obs.session_id, obs.track_id, h.id)
        _recompute_hazard(store, h.id, road_names)
    store.commit()
    return {"observations": len(observations), "hazards": len(hazards), "kept_ids": kept}
