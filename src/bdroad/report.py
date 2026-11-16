"""Summaries and exports for the dashboard (Module 3) and maintenance reports (Module 4).

Everything here reads the SQLite event store and returns pandas tables, so the
dashboard pages and the export functions share the same numbers.

Wording to keep in the thesis:
- severity is a heuristic priority score, not a measured depth or size;
- hazard positions are the VEHICLE's GPS position when the hazard was seen
  (a few metres before the damage), and phone GPS is accurate to several metres.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .config import Config
from .severity import LEVEL_ORDER
from .store import Store
from .synthetic import SCRIPTED_MODEL_NAME

ACTIVE_STATUSES = ("open", "verified")      # hazards that still need attention
NO_ROAD = "(road not named)"


def short_label(class_name: str) -> str:
    """'D40_Pothole' -> 'Pothole'."""
    return re.sub(r"^D\d+_", "", str(class_name)).replace("_", " ")


def route_points(value) -> list:
    """The stored route of a session as [[lat, lon], ...]; an empty list when there is none."""
    if not isinstance(value, str) or not value:
        return []
    points = json.loads(value)
    return points if len(points) >= 2 else []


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


# ===================================================================================
# Module 4: maintenance reporting
# ===================================================================================


def road_summary(sessions: pd.DataFrame, hazards: pd.DataFrame, class_names: list[str]) -> pd.DataFrame:
    """One row per road: distance surveyed, hazards by class, hazards per km, highest severity.

    "Road length" is estimated as the longest single drive on that road, so a road
    driven three times is not counted three times when hazards per km are computed.
    Hazards marked repaired or false alarm are left out.
    """
    columns = ["road", "sessions", "km_driven", "road_length_km", "active_hazards",
               *[short_label(c) for c in class_names], "hazards_per_km", "highest_severity"]
    if sessions.empty:
        return pd.DataFrame(columns=columns)
    active = hazards[hazards["status"].isin(ACTIVE_STATUSES)] if not hazards.empty else hazards
    rows = []
    for road, group in sessions.groupby("road_name"):
        distances = group["distance_km"].dropna()
        length = float(distances.max()) if not distances.empty else 0.0
        mine = active[active["road_name"] == road] if not active.empty else active
        row = {
            "road": road,
            "sessions": int(len(group)),
            "km_driven": float(distances.sum()) if not distances.empty else 0.0,
            "road_length_km": length,
            "active_hazards": int(len(mine)),
        }
        for c in class_names:
            row[short_label(c)] = int((mine["class_name"] == c).sum()) if len(mine) else 0
        row["hazards_per_km"] = (len(mine) / length) if length > 0 else None
        row["highest_severity"] = (
            mine.sort_values("severity_rank", ascending=False)["max_severity"].iloc[0] if len(mine) else "-"
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns).sort_values("active_hazards", ascending=False).reset_index(drop=True)


def priority_list(hazards: pd.DataFrame, class_weights: dict[str, float]) -> pd.DataFrame:
    """Hazards that still need attention, most urgent first.

    Order: severity level, then number of observations, then class weight
    (PROJECT_CONTEXT section 6.7). Repaired hazards and false alarms are left out.
    """
    columns = ["rank", "id", "label", "max_severity", "max_severity_score", "n_observations", "n_sessions",
               "road_name", "latitude", "longitude", "last_seen", "status", "class_name", "snapshot_path"]
    if hazards.empty:
        return pd.DataFrame(columns=columns)
    active = hazards[hazards["status"].isin(ACTIVE_STATUSES)].copy()
    active["class_weight"] = active["class_name"].map(class_weights).fillna(0.0)
    active = active.sort_values(
        ["severity_rank", "n_observations", "class_weight", "max_severity_score", "id"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    active["rank"] = active.index + 1
    return active[columns]


def session_trend(store: Store, sessions: pd.DataFrame, class_names: list[str]) -> pd.DataFrame:
    """One row per session: hazards observed in that drive, by class and per km.

    Reading it: compare drives of the SAME road. With only one drive there is no trend.
    """
    labels = [short_label(c) for c in class_names]
    columns = ["session", "road", "start_utc", "km", *labels, "observed", "observed_per_km"]
    if sessions.empty:
        return pd.DataFrame(columns=columns)
    counted = store._rows(
        "SELECT session_id, class_name, COUNT(DISTINCT hazard_id) AS n FROM detections "
        "WHERE hazard_id IS NOT NULL GROUP BY session_id, class_name"
    )
    by_session: dict[int, dict[str, int]] = {}
    for r in counted:
        by_session.setdefault(r["session_id"], {})[r["class_name"]] = r["n"]
    rows = []
    for _, s in sessions.sort_values(["road_name", "video_start_utc", "id"]).iterrows():
        counts = by_session.get(int(s["id"]), {})
        km = s["distance_km"] if pd.notna(s["distance_km"]) else None
        total = sum(counts.values())
        row = {"session": int(s["id"]), "road": s["road_name"], "start_utc": s["video_start_utc"], "km": km}
        for c in class_names:
            row[short_label(c)] = int(counts.get(c, 0))
        row["observed"] = int(total)
        row["observed_per_km"] = (total / km) if km else None
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def model_details(sessions: pd.DataFrame) -> pd.DataFrame:
    """Which model, weights and thresholds produced the sessions (for traceability)."""
    columns = ["model_name", "weights_sha256", "label_version", "conf_threshold", "imgsz", "sessions"]
    if sessions.empty:
        return pd.DataFrame(columns=columns)
    out = (
        sessions.groupby(["model_name", "weights_sha256", "label_version", "conf_threshold", "imgsz"], dropna=False)
        .agg(sessions=("id", lambda x: ", ".join(str(i) for i in x)))
        .reset_index()
    )
    return out[columns]


# --------------------------------------------------------------------------- exports

EXPORT_COLUMNS = ["id", "class_name", "max_severity", "max_severity_score", "max_confidence", "n_observations",
                  "n_sessions", "status", "road_name", "latitude", "longitude", "first_seen", "last_seen"]


def export_csv(hazards: pd.DataFrame, path) -> Path:
    """Hazard list as a CSV file (opens in Excel)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = hazards[EXPORT_COLUMNS] if not hazards.empty else pd.DataFrame(columns=EXPORT_COLUMNS)
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def geojson_dict(hazards: pd.DataFrame, sessions: pd.DataFrame | None = None) -> dict:
    """Hazards as GeoJSON points (and driven routes as lines). Opens in QGIS and Google Earth.
    GeoJSON coordinates are [longitude, latitude]."""
    features = []
    for _, h in hazards.iterrows():
        props = {k: (None if pd.isna(h[k]) else h[k]) for k in EXPORT_COLUMNS if k not in ("latitude", "longitude")}
        props = {k: (v.item() if hasattr(v, "item") else v) for k, v in props.items()}
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(h["longitude"]), float(h["latitude"])]},
            "properties": {"kind": "hazard", **props},
        })
    if sessions is not None:
        for _, s in sessions.iterrows():
            route = route_points(s["route_json"])
            if not route:
                continue
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[lon, lat] for lat, lon in route]},
                "properties": {"kind": "route", "session": int(s["id"]), "road_name": s["road_name"],
                               "start_utc": s["video_start_utc"]},
            })
    return {"type": "FeatureCollection", "features": features}


def export_geojson(hazards: pd.DataFrame, path, sessions: pd.DataFrame | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(geojson_dict(hazards, sessions), indent=1), encoding="utf-8")
    return path


def render_map_png(hazards: pd.DataFrame, sessions: pd.DataFrame, cfg: Config, path) -> Path:
    """A plain map picture for the PDF: routes as lines, hazards as dots.

    Drawn with matplotlib on latitude / longitude axes, with no street background,
    so it works without internet.
    """
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    lats: list[float] = []
    for _, s in sessions.iterrows():
        route = route_points(s["route_json"])
        if route:
            ax.plot([p[1] for p in route], [p[0] for p in route], color="#898781", linewidth=1.6, zorder=1)
            lats += [p[0] for p in route]
    sizes = {"LOW": 45, "MEDIUM": 85, "HIGH": 140}
    for cls in cfg.model.expected_classes:
        part = hazards[hazards["class_name"] == cls] if not hazards.empty else hazards
        if len(part) == 0:
            continue
        ax.scatter(part["longitude"], part["latitude"], s=[sizes.get(v, 45) for v in part["max_severity"]],
                   color=cfg.dashboard.class_colors.get(cls, "#52514e"), edgecolors="white", linewidths=1.2,
                   label=short_label(cls), zorder=2)
        lats += part["latitude"].tolist()
    if lats:
        ax.set_aspect(1.0 / max(0.2, math.cos(math.radians(sum(lats) / len(lats)))), adjustable="datalim")
        ax.legend(loc="best", frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No routes or hazards with a GPS position", ha="center", va="center", transform=ax.transAxes)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7, colors="#52514e")
    ax.set_xlabel("Longitude", fontsize=8, color="#52514e")
    ax.set_ylabel("Latitude", fontsize=8, color="#52514e")
    ax.grid(color="#e1e0d9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Grey line: driven route. Dot: hazard (larger = higher severity).", fontsize=8, color="#52514e", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _latin(text) -> str:
    """The PDF's built-in fonts only know Latin letters; anything else becomes '?'."""
    return str(text).replace("\u2013", "-").replace("\u2014", "-").replace("\u00b1", "+/-").encode("latin-1", "replace").decode("latin-1")


def export_pdf(store: Store, cfg: Config, path, road: str | None = None, top_n: int = 25) -> Path:
    """Maintenance report as a PDF: summary, map, per-road table, priority list, trend, model details.

    `road` limits the report to one road (None = all roads).
    """
    from datetime import datetime, timezone

    from fpdf import FPDF

    sessions, hazards = sessions_frame(store), hazards_frame(store)
    if road is not None:
        sessions = sessions[sessions["road_name"] == road] if not sessions.empty else sessions
        hazards = hazards[hazards["road_name"] == road] if not hazards.empty else hazards
    class_names = list(cfg.model.expected_classes)
    numbers = overview_numbers(sessions, hazards)
    roads = road_summary(sessions, hazards, class_names)
    priority = priority_list(hazards, cfg.severity.class_weights)
    trend = session_trend(store, sessions, class_names)
    models = model_details(sessions)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    map_png = render_map_png(hazards, sessions, cfg, path.with_suffix(".map.png"))

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    def heading(text: str) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 7, _latin(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)

    def paragraph(text: str, size: int = 9) -> None:
        pdf.set_font("Helvetica", "", size)
        pdf.multi_cell(0, 4.6, _latin(text), new_x="LMARGIN", new_y="NEXT")

    def table(header: list[str], rows: list[list], widths: list[float] | None = None) -> None:
        pdf.set_font("Helvetica", "", 8)
        with pdf.table(col_widths=widths, line_height=5, text_align="LEFT", first_row_as_headings=True) as t:
            row = t.row()
            for h in header:
                row.cell(_latin(h))
            for r in rows:
                row = t.row()
                for v in r:
                    row.cell(_latin(v))
        pdf.set_font("Helvetica", "", 9)

    def num(v, fmt: str) -> str:
        return "-" if v is None or (isinstance(v, float) and pd.isna(v)) else format(v, fmt)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, _latin(cfg.report.title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, _latin(cfg.report.organisation), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, _latin(f"Scope: {road or 'all roads'}.  Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC."),
             new_x="LMARGIN", new_y="NEXT")

    if has_scripted_data(sessions):
        pdf.ln(2)
        pdf.set_fill_color(250, 226, 160)
        pdf.set_font("Helvetica", "B", 9)
        pdf.multi_cell(0, 5, _latin(
            "GENERATED TEST DATA. This report was produced from a drawn test video, a made-up GPS track and a "
            "scripted stand-in detector. It demonstrates the software only. It is not a road survey."),
            fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.set_fill_color(255, 255, 255)

    heading("1. Summary")
    paragraph(
        f"Sessions: {numbers['sessions']}.  Distance driven: {numbers['km_surveyed']:.2f} km.  "
        f"Hazards on the map: {numbers['hazards']} ({numbers['active_hazards']} open or verified, "
        f"{numbers['high_hazards']} of them HIGH).  Hazards seen in two or more sessions: "
        f"{numbers['seen_in_2plus_sessions']}.  Alerts raised while driving: {numbers['alerts']}."
    )

    heading("2. Map")
    pdf.image(str(map_png), w=180)

    heading("3. Roads")
    labels = [short_label(c) for c in class_names]
    table(
        ["Road", "Sessions", "Road length (km)", "Active hazards", *labels, "Hazards per km", "Highest severity"],
        [[r["road"], r["sessions"], num(r["road_length_km"], ".3f"), r["active_hazards"], *[r[l] for l in labels],
          num(r["hazards_per_km"], ".1f"), r["highest_severity"]] for _, r in roads.iterrows()],
    )
    paragraph("Road length is the longest single drive recorded on that road. Hazards marked repaired or "
              "false alarm are not counted.", 8)

    heading(f"4. Priority list (top {min(top_n, len(priority))} of {len(priority)})")
    if priority.empty:
        paragraph("No open or verified hazards.")
    else:
        table(
            ["#", "Hazard", "Class", "Severity", "Score", "Times seen", "Sessions", "Road", "Latitude", "Longitude", "Status"],
            [[r["rank"], r["id"], r["label"], r["max_severity"], num(r["max_severity_score"], ".2f"), r["n_observations"],
              r["n_sessions"], r["road_name"], f"{r['latitude']:.6f}", f"{r['longitude']:.6f}", r["status"]]
             for _, r in priority.head(top_n).iterrows()],
            widths=[6, 11, 24, 15, 10, 12, 13, 30, 19, 19, 14],
        )
        paragraph("Ordered by severity level, then number of times seen, then class weight.", 8)

    heading("5. Sessions (trend across drives of the same road)")
    table(
        ["Session", "Road", "Start (UTC)", "km", *labels, "Hazards observed", "Per km"],
        [[r["session"], r["road"], str(r["start_utc"] or "-")[:16].replace("T", " "), num(r["km"], ".3f"), *[r[l] for l in labels], r["observed"],
          num(r["observed_per_km"], ".1f")] for _, r in trend.iterrows()],
    )

    heading("6. Model and settings that produced this data")
    table(
        ["Model", "Weights SHA-256 (first 16)", "Labels", "Alert confidence", "Image size", "Sessions"],
        [[r["model_name"], str(r["weights_sha256"])[:16], r["label_version"], num(r["conf_threshold"], ".2f"),
          r["imgsz"], r["sessions"]] for _, r in models.iterrows()],
    )
    paragraph(f"Hazard merge radius: {cfg.mapping.merge_radius_m:g} m.  Alert rule: {cfg.alerts.persistence} consecutive "
              f"detections in the forward zone at confidence {cfg.alerts.min_confidence:.2f} or more.", 8)

    heading("7. How to read this report")
    for line in (
        "Severity is a heuristic priority score based on class, box size and closeness. It is not a measured depth or size.",
        "Each position is the vehicle's GPS position when the hazard was seen, a few metres before the damage. "
        "Phone GPS is typically accurate to several metres.",
        "The detector misses damage and raises false alarms. A hazard seen in several sessions is stronger evidence. "
        "Check a location before sending a repair crew.",
        "The detector was trained on close-up photos. Its accuracy on forward dashcam views has not been measured yet.",
    ):
        paragraph("- " + line, 8)

    pdf.output(str(path))
    map_png.unlink(missing_ok=True)
    return path
