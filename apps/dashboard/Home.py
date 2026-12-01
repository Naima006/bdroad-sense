"""Dashboard page 1: Overview.

Start the dashboard from the project folder with:
    streamlit run apps/dashboard/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "src", _ROOT / "apps" / "dashboard"):   # works without "pip install" (online demo)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import plotly.graph_objects as go
import streamlit as st

from bdroad.report import class_severity_counts, overview_numbers, short_label
from common import LEVELS, load_tables, plain_layout, setup_page

cfg, db_path = setup_page("Overview")
sessions, hazards = load_tables(db_path)
numbers = overview_numbers(sessions, hazards)

a, b, c, d, e = st.columns(5)
a.metric("Distance surveyed", f"{numbers['km_surveyed']:.2f} km")
b.metric("Sessions", numbers["sessions"])
c.metric("Hazards on the map", numbers["hazards"], help="Detections merged by GPS position.")
d.metric("Open or verified", numbers["active_hazards"], help="Hazards not yet marked repaired or false alarm.")
e.metric("Seen in 2+ sessions", numbers["seen_in_2plus_sessions"],
         help="A hazard found again on another drive is stronger evidence that it is real.")

left, right = st.columns([3, 2])
with left:
    st.subheader("Hazards by class and severity")
    table = class_severity_counts(hazards, list(cfg.model.expected_classes))
    if table.to_numpy().sum() == 0:
        st.caption("No hazards yet. Hazards appear when a session has a GPS track.")
    else:
        fig = go.Figure()
        for level in LEVELS:
            fig.add_bar(
                name=level.capitalize(), x=[short_label(c) for c in table.index], y=table[level],
                marker=dict(color=cfg.dashboard.level_colors[level], line=dict(color="#fcfcfb", width=2)),
                hovertemplate="%{x}<br>" + level.capitalize() + ": %{y}<extra></extra>",
            )
        fig.update_layout(barmode="stack", bargap=0.45)
        fig.update_yaxes(title_text="Hazards", dtick=1 if table.to_numpy().sum() <= 12 else None)
        st.plotly_chart(plain_layout(fig), width="stretch")
        st.caption("Severity is a heuristic priority score (class, size in the frame, closeness). "
                   "It is not a measured depth.")
with right:
    st.subheader("Hazards by status")
    counts = hazards["status"].value_counts() if not hazards.empty else {}
    s1, s2 = st.columns(2)
    s1.metric("Open", int(counts.get("open", 0)))
    s2.metric("Verified", int(counts.get("verified", 0)))
    s1.metric("Repaired", int(counts.get("repaired", 0)))
    s2.metric("False alarm", int(counts.get("false_alarm", 0)))
    st.caption("Status is edited on the Hazard table page.")

st.subheader("Latest sessions")
latest = sessions.sort_values("id", ascending=False).head(10)
st.dataframe(
    latest[["id", "road_name", "video_start_utc", "distance_km", "n_alerts", "n_hazards", "model_name",
            "label_version", "status"]],
    hide_index=True, width="stretch",
    column_config={
        "id": "Session", "road_name": "Road", "video_start_utc": "Start (UTC)",
        "distance_km": st.column_config.NumberColumn("Distance (km)", format="%.3f"),
        "n_alerts": "Alerts", "n_hazards": "Hazards", "model_name": "Model",
        "label_version": "Labels", "status": "Status",
    },
)
