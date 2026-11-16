"""Event store: one SQLite file shared by the alert app, the dashboard and the reports.

Three tables (PROJECT_CONTEXT section 6.4):
- sessions    one row per processed video. Records the model, the weights file
              hash and the thresholds, so every map and report can be traced
              back to the exact model that produced it.
- detections  one row per detection inside the hazard zone.
- hazards     detections merged by GPS position: what the map and reports show.

SQLite is part of Python, so no database server is needed.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .geo import to_iso_utc

HAZARD_STATUSES = ("open", "verified", "repaired", "false_alarm")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc          TEXT NOT NULL,
    status               TEXT NOT NULL DEFAULT 'running',   -- running, finished, stopped
    video_path           TEXT,
    gpx_path             TEXT,
    video_start_utc      TEXT,
    road_name            TEXT,
    model_name           TEXT,
    weights_sha256       TEXT,
    label_version        TEXT,
    conf_threshold       REAL,      -- alert confidence
    detector_conf        REAL,      -- lowest confidence passed to the tracker
    imgsz                INTEGER,
    detect_every         INTEGER,
    mode                 TEXT,      -- offline or realtime
    frame_rate           REAL,
    n_frames             INTEGER,   -- frames processed
    duration_s           REAL,      -- video time covered
    distance_km          REAL,      -- from the GPS track, NULL without GPS
    frames_without_gps   INTEGER,
    route_json           TEXT,      -- driven route as [[lat, lon], ...] for the map
    annotated_video_path TEXT,
    notes                TEXT
);

CREATE TABLE IF NOT EXISTS hazards (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    class_name         TEXT NOT NULL,
    latitude           REAL NOT NULL,
    longitude          REAL NOT NULL,
    first_seen         TEXT,
    last_seen          TEXT,
    n_observations     INTEGER NOT NULL DEFAULT 0,
    n_sessions         INTEGER NOT NULL DEFAULT 0,
    max_severity_score REAL,
    max_severity       TEXT,
    max_confidence     REAL,
    status             TEXT NOT NULL DEFAULT 'open',
    snapshot_path      TEXT,
    road_name          TEXT
);

CREATE TABLE IF NOT EXISTS detections (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    track_id       INTEGER,
    frame_index    INTEGER NOT NULL,
    video_time_s   REAL NOT NULL,
    utc_time       TEXT,
    latitude       REAL,
    longitude      REAL,
    speed_mps      REAL,
    class_id       INTEGER NOT NULL,
    class_name     TEXT NOT NULL,
    confidence     REAL NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    in_zone        INTEGER NOT NULL,
    severity_score REAL,
    severity_level TEXT,
    alert_fired    INTEGER NOT NULL DEFAULT 0,
    snapshot_path  TEXT,
    hazard_id      INTEGER REFERENCES hazards(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_detections_session ON detections(session_id);
CREATE INDEX IF NOT EXISTS idx_detections_hazard  ON detections(hazard_id);
"""

DETECTION_COLUMNS = (
    "session_id", "track_id", "frame_index", "video_time_s", "utc_time",
    "latitude", "longitude", "speed_mps", "class_id", "class_name", "confidence",
    "x1", "y1", "x2", "y2", "in_zone", "severity_score", "severity_level",
    "alert_fired", "snapshot_path",
)

_SESSION_COLUMNS = (
    "status", "video_path", "gpx_path", "video_start_utc", "road_name", "model_name",
    "weights_sha256", "label_version", "conf_threshold", "detector_conf", "imgsz",
    "detect_every", "mode", "frame_rate", "n_frames", "duration_s", "distance_km",
    "frames_without_gps", "route_json", "annotated_video_path", "notes",
)

_HAZARD_COLUMNS = (
    "class_name", "latitude", "longitude", "first_seen", "last_seen", "n_observations",
    "n_sessions", "max_severity_score", "max_severity", "max_confidence", "status",
    "snapshot_path", "road_name",
)


class Store:
    """A small wrapper around one SQLite database file."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        # WAL lets the dashboard read while the alert app is writing.
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def commit(self) -> None:
        self.conn.commit()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _rows(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    # ---- sessions -----------------------------------------------------------------

    def create_session(self, **fields: Any) -> int:
        unknown = set(fields) - set(_SESSION_COLUMNS)
        if unknown:
            raise KeyError(f"Unknown session field(s): {sorted(unknown)}")
        cols = ["created_utc", *fields.keys()]
        vals = [to_iso_utc(datetime.now(timezone.utc)), *fields.values()]
        cur = self.conn.execute(
            f"INSERT INTO sessions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_session(self, session_id: int, **fields: Any) -> None:
        unknown = set(fields) - set(_SESSION_COLUMNS)
        if unknown:
            raise KeyError(f"Unknown session field(s): {sorted(unknown)}")
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE sessions SET {sets} WHERE id = ?", [*fields.values(), session_id])
        self.conn.commit()

    def sessions(self) -> list[dict]:
        return self._rows("SELECT * FROM sessions ORDER BY id")

    def session(self, session_id: int) -> dict | None:
        rows = self._rows("SELECT * FROM sessions WHERE id = ?", (session_id,))
        return rows[0] if rows else None

    def delete_session(self, session_id: int) -> None:
        """Delete a session and its detections. Call dedup.rebuild_hazards afterwards."""
        self.conn.execute("DELETE FROM detections WHERE session_id = ?", (session_id,))
        self.conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self.conn.commit()

    # ---- detections ---------------------------------------------------------------

    def add_detections(self, rows: list[dict]) -> None:
        """Insert detection rows (dicts with the DETECTION_COLUMNS keys). Does not commit."""
        if not rows:
            return
        sql = (
            f"INSERT INTO detections ({', '.join(DETECTION_COLUMNS)}) "
            f"VALUES ({', '.join(':' + c for c in DETECTION_COLUMNS)})"
        )
        self.conn.executemany(sql, rows)

    def detections(
        self,
        session_id: int | None = None,
        hazard_id: int | None = None,
        only_unassigned: bool = False,
        only_located_in_zone: bool = False,
    ) -> list[dict]:
        where, params = [], []
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        if hazard_id is not None:
            where.append("hazard_id = ?")
            params.append(hazard_id)
        if only_unassigned:
            where.append("hazard_id IS NULL")
        if only_located_in_zone:
            where.append("in_zone = 1 AND latitude IS NOT NULL AND longitude IS NOT NULL AND track_id IS NOT NULL")
        sql = "SELECT * FROM detections"
        if where:
            sql += " WHERE " + " AND ".join(where)
        return self._rows(sql + " ORDER BY session_id, frame_index, id", params)

    def assign_track(self, session_id: int, track_id: int, hazard_id: int) -> None:
        self.conn.execute(
            "UPDATE detections SET hazard_id = ? WHERE session_id = ? AND track_id = ? AND in_zone = 1",
            (hazard_id, session_id, track_id),
        )

    def clear_hazard_links(self) -> None:
        self.conn.execute("UPDATE detections SET hazard_id = NULL")

    # ---- hazards ------------------------------------------------------------------

    def hazards(self) -> list[dict]:
        return self._rows("SELECT * FROM hazards ORDER BY id")

    def hazard(self, hazard_id: int) -> dict | None:
        rows = self._rows("SELECT * FROM hazards WHERE id = ?", (hazard_id,))
        return rows[0] if rows else None

    def insert_hazard(self, hazard_id: int | None = None, **fields: Any) -> int:
        unknown = set(fields) - set(_HAZARD_COLUMNS)
        if unknown:
            raise KeyError(f"Unknown hazard field(s): {sorted(unknown)}")
        cols, vals = list(fields.keys()), list(fields.values())
        if hazard_id is not None:
            cols.insert(0, "id")
            vals.insert(0, hazard_id)
        cur = self.conn.execute(
            f"INSERT INTO hazards ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals
        )
        return int(cur.lastrowid)

    def update_hazard(self, hazard_id: int, **fields: Any) -> None:
        unknown = set(fields) - set(_HAZARD_COLUMNS)
        if unknown:
            raise KeyError(f"Unknown hazard field(s): {sorted(unknown)}")
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE hazards SET {sets} WHERE id = ?", [*fields.values(), hazard_id])

    def set_hazard_status(self, hazard_id: int, status: str) -> None:
        if status not in HAZARD_STATUSES:
            raise ValueError(f"Status must be one of {HAZARD_STATUSES}, not '{status}'.")
        self.conn.execute("UPDATE hazards SET status = ? WHERE id = ?", (status, hazard_id))
        self.conn.commit()

    def delete_all_hazards(self) -> None:
        self.conn.execute("DELETE FROM hazards")

    def delete_hazard(self, hazard_id: int) -> None:
        self.conn.execute("DELETE FROM hazards WHERE id = ?", (hazard_id,))

    # ---- summaries ----------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        one = lambda sql: int(self.conn.execute(sql).fetchone()[0])  # noqa: E731
        return {
            "sessions": one("SELECT COUNT(*) FROM sessions"),
            "detections": one("SELECT COUNT(*) FROM detections"),
            "alerts": one("SELECT COUNT(*) FROM detections WHERE alert_fired = 1"),
            "hazards": one("SELECT COUNT(*) FROM hazards"),
        }
