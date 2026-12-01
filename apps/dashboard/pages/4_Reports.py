"""Dashboard page 5: Reports (Module 4). Per-road summary, priority list, trend, exports."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "src", _ROOT / "apps" / "dashboard"):   # works without "pip install" (online demo)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import json
import tempfile
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from bdroad.report import (
    EXPORT_COLUMNS,
    export_pdf,
    geojson_dict,
    priority_list,
    road_summary,
    session_trend,
    short_label,
)
from bdroad.store import Store
from common import is_read_only, load_tables, plain_layout, setup_page

cfg, db_path = setup_page("Maintenance reports")
sessions, hazards = load_tables(db_path)
class_names = list(cfg.model.expected_classes)
labels = [short_label(c) for c in class_names]

roads = sorted(sessions["road_name"].unique())
scope = st.selectbox("Road", ["All roads", *roads])
road = None if scope == "All roads" else scope
if road is not None:
    sessions = sessions[sessions["road_name"] == road]
    hazards = hazards[hazards["road_name"] == road] if not hazards.empty else hazards

# ---- per-road summary ---------------------------------------------------------------
st.subheader("Roads")
summary = road_summary(sessions, hazards, class_names)
st.dataframe(
    summary, hide_index=True, width="stretch",
    column_config={
        "road": "Road", "sessions": "Sessions",
        "km_driven": st.column_config.NumberColumn("Driven (km, all drives)", format="%.3f"),
        "road_length_km": st.column_config.NumberColumn("Road length (km)", format="%.3f"),
        "active_hazards": "Active hazards",
        "hazards_per_km": st.column_config.NumberColumn("Hazards per km", format="%.1f"),
        "highest_severity": "Highest severity",
    },
)
st.caption("Road length is the longest single drive recorded on that road. Hazards marked repaired or "
           "false alarm are not counted.")

# ---- priority list ------------------------------------------------------------------
st.subheader("Priority list")
priority = priority_list(hazards, cfg.severity.class_weights)
if priority.empty:
    st.caption("No open or verified hazards.")
else:
    st.dataframe(
        priority[["rank", "id", "label", "max_severity", "max_severity_score", "n_observations", "n_sessions",
                  "road_name", "latitude", "longitude", "last_seen", "status"]],
        hide_index=True, width="stretch",
        column_config={
            "rank": "#", "id": "Hazard", "label": "Class", "max_severity": "Severity",
            "max_severity_score": st.column_config.NumberColumn("Score", format="%.2f"),
            "n_observations": "Times seen", "n_sessions": "Sessions", "road_name": "Road",
            "latitude": st.column_config.NumberColumn("Latitude", format="%.6f"),
            "longitude": st.column_config.NumberColumn("Longitude", format="%.6f"),
            "last_seen": "Last seen (UTC)", "status": "Status",
        },
    )
    st.caption("Ordered by severity level, then number of times seen, then class weight. "
               "Severity is a heuristic priority score, not a measured depth.")

# ---- trend --------------------------------------------------------------------------
st.subheader("Drives of the same road over time")
with Store(db_path) as store:
    trend = session_trend(store, sessions, class_names)
repeat_roads = [r for r, n in trend["road"].value_counts().items() if n >= 2]
if not repeat_roads:
    st.caption("A trend needs at least two drives of the same road. Only single drives so far.")
else:
    trend_road = st.selectbox("Road for the trend", repeat_roads) if len(repeat_roads) > 1 else repeat_roads[0]
    part = trend[trend["road"] == trend_road]
    fig = go.Figure()
    x = [f"Session {s}<br>{(t or '')[:10]}" for s, t in zip(part["session"], part["start_utc"])]
    for cls, label in zip(class_names, labels):
        fig.add_bar(
            name=label, x=x, y=part[label],
            marker=dict(color=cfg.dashboard.class_colors.get(cls, "#52514e"), line=dict(color="#fcfcfb", width=2)),
            hovertemplate=label + ": %{y}<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.5)
    fig.update_yaxes(title_text="Hazards observed in the drive")
    st.plotly_chart(plain_layout(fig), width="stretch")
    st.caption(f"{trend_road}: hazards observed in each drive, by class. Differences between drives also "
               "reflect missed detections, not only changes in the road.")
st.dataframe(
    trend, hide_index=True, width="stretch",
    column_config={
        "session": "Session", "road": "Road", "start_utc": "Start (UTC)",
        "km": st.column_config.NumberColumn("km", format="%.3f"), "observed": "Hazards observed",
        "observed_per_km": st.column_config.NumberColumn("Per km", format="%.1f"),
    },
)

# ---- exports ------------------------------------------------------------------------
st.subheader("Exports")
stamp = datetime.now().strftime("%Y%m%d_%H%M")
tag = "all_roads" if road is None else "".join(ch if ch.isalnum() else "_" for ch in road)
c1, c2, c3 = st.columns(3)
with c1:
    table = hazards[EXPORT_COLUMNS] if not hazards.empty else hazards
    st.download_button("Hazards as CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"hazards_{tag}_{stamp}.csv", mime="text/csv", width="stretch")
    st.caption("Opens in Excel.")
with c2:
    st.download_button("Hazards and routes as GeoJSON", json.dumps(geojson_dict(hazards, sessions), indent=1),
                       file_name=f"hazards_{tag}_{stamp}.geojson", mime="application/geo+json", width="stretch")
    st.caption("Opens in QGIS and Google Earth.")
with c3:
    read_only = is_read_only(db_path)
    if st.button("Build PDF report", width="stretch"):
        # Online demo: the PDF goes to a temporary folder, not into the repository.
        reports_dir = Path(tempfile.gettempdir()) / "bdroad_demo_reports" if read_only else cfg.paths.reports_dir
        out = reports_dir / f"report_{tag}_{stamp}.pdf"
        try:
            with st.spinner("Building the PDF..."), Store(db_path) as store:
                export_pdf(store, cfg, out, road=road)
            st.session_state["pdf_path"] = str(out)
        except Exception as exc:   # shown to the user instead of a crash
            st.session_state.pop("pdf_path", None)
            st.error(f"The PDF could not be built: {exc}")
    pdf_path = st.session_state.get("pdf_path")
    if pdf_path and Path(pdf_path).is_file():
        with open(pdf_path, "rb") as fh:
            st.download_button("Download the PDF", fh.read(), file_name=Path(pdf_path).name,
                               mime="application/pdf", width="stretch")
        if not read_only:
            st.caption(f"Also saved to `{pdf_path}`.")
