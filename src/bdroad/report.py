"""Summaries and exports for the dashboard (Module 3) and maintenance reports (Module 4).

Everything here reads the SQLite event store and returns pandas tables, so the
dashboard pages and the export functions share the same numbers.

Wording to keep in the thesis:
- severity is a heuristic priority score, not a measured depth or size;
- hazard positions are the VEHICLE's GPS position when the hazard was seen
  (a few metres before the damage), and phone GPS is accurate to several metres.
"""

from __future__ import annotations

import re

import pandas as pd

from .severity import LEVEL_ORDER
from .store import Store
from .synthetic import SCRIPTED_MODEL_NAME

ACTIVE_STATUSES = ("open", "verified")      # hazards that still need attention
NO_ROAD = "(road not named)"


def short_label(class_name: str) -> str:
    """'D40_Pothole' -> 'Pothole'."""
    return re.sub(r"^D\d+_", "", str(class_name)).replace("_", " ")


# ------------------------------------------------------------------------- tables


def sessions_frame(store: Store) -> pd.DataFrame:
    df = pd.DataFrame(store.sessions())
    if df.empty:
        return df
    df["road_name"] = df["road_name"].fillna(NO_ROAD)
    df["is_scripted"] = df["model_name"] == SCRIPTED_MODEL_NAME
    counts = pd.DataFrame(
        store._rows(
            "SELECT session_id AS id, COUNT(*) AS n_detections, SUM(alert_fired) AS n_alerts, "
            "COUNT(DISTINCT hazard_id) AS n_hazards FROM detections GROUP BY session_id"
        )
    )
    if counts.empty:
        counts = pd.DataFrame(columns=["id", "n_detections", "n_alerts", "n_hazards"])
    df = df.merge(counts, on="id", how="left")
    for col in ("n_detections", "n_alerts", "n_hazards"):
        df[col] = df[col].fillna(0).astype(int)
    return df


def hazards_frame(store: Store) -> pd.DataFrame:
    df = pd.DataFrame(store.hazards())
    if df.empty:
        return df
    df["road_name"] = df["road_name"].fillna(NO_ROAD)
    df["label"] = df["class_name"].map(short_label)
    df["max_severity"] = df["max_severity"].fillna("LOW")
    df["severity_rank"] = df["max_severity"].map(LEVEL_ORDER).fillna(0).astype(int)
    return df


def detections_frame(store: Store, session_id: int | None = None) -> pd.DataFrame:
    df = pd.DataFrame(store.detections(session_id=session_id))
    if not df.empty:
        df["label"] = df["class_name"].map(short_label)
    return df


def has_scripted_data(sessions: pd.DataFrame) -> bool:
    """True when any session came from the scripted test detector (generated data)."""
    return (not sessions.empty) and bool(sessions["is_scripted"].any())


def overview_numbers(sessions: pd.DataFrame, hazards: pd.DataFrame) -> dict:
    return {
        "sessions": int(len(sessions)),
        "km_surveyed": float(sessions["distance_km"].fillna(0).sum()) if not sessions.empty else 0.0,
        "alerts": int(sessions["n_alerts"].sum()) if not sessions.empty else 0,
        "hazards": int(len(hazards)),
        "active_hazards": int(hazards["status"].isin(ACTIVE_STATUSES).sum()) if not hazards.empty else 0,
        "high_hazards": int(((hazards["max_severity"] == "HIGH") & hazards["status"].isin(ACTIVE_STATUSES)).sum())
        if not hazards.empty else 0,
        "seen_in_2plus_sessions": int((hazards["n_sessions"] >= 2).sum()) if not hazards.empty else 0,
    }


def class_severity_counts(hazards: pd.DataFrame, class_names: list[str]) -> pd.DataFrame:
    """Hazards per class and severity level (rows: class, columns: LOW / MEDIUM / HIGH)."""
    table = pd.DataFrame(0, index=class_names, columns=list(LEVEL_ORDER))
    if not hazards.empty:
        counted = hazards.groupby(["class_name", "max_severity"]).size()
        for (cls, level), n in counted.items():
            if cls in table.index and level in table.columns:
                table.loc[cls, level] = int(n)
    return table
