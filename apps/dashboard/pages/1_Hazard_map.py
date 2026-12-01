"""Dashboard page 2: Hazard map (Folium / Leaflet).

Markers are hazards (detections merged by GPS position), coloured by class and
sized by severity. The street background comes from OpenStreetMap and needs
internet; without it the markers and routes are still drawn on a blank background.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "src", _ROOT / "apps" / "dashboard"):   # works without "pip install" (online demo)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import base64
import html

import folium
import pandas as pd
import streamlit as st
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from bdroad.report import route_points, short_label
from common import LEVELS, NOT_IN_DEMO, load_tables, setup_page, snapshot_file

cfg, db_path = setup_page("Hazard map")
sessions, hazards = load_tables(db_path)

if hazards.empty:
    st.info("No hazards with a GPS position yet. Process a drive with a GPX track and its start time.")
    st.stop()

# ---- filters -------------------------------------------------------------------------
classes = [c for c in cfg.model.expected_classes if c in set(hazards["class_name"])]
with st.sidebar:
    st.markdown("#### Filters")
    pick_classes = st.multiselect("Class", classes, default=classes, format_func=short_label)
    pick_levels = st.multiselect("Severity", LEVELS, default=LEVELS, format_func=str.capitalize)
    statuses = sorted(hazards["status"].unique())
    pick_status = st.multiselect("Status", statuses, default=[s for s in statuses if s != "false_alarm"])
    roads = sorted(hazards["road_name"].unique())
    pick_roads = st.multiselect("Road", roads, default=roads)
    max_obs = int(hazards["n_observations"].max())
    min_obs = st.slider("Seen at least this many times", 1, max(2, max_obs), 1)
    seen = pd.to_datetime(hazards["last_seen"], utc=True, errors="coerce").dt.date
    day_from, day_to = seen.min(), seen.max()
    if pd.notna(day_from) and day_from != day_to:
        picked = st.date_input("Last seen between", (day_from, day_to), min_value=day_from, max_value=day_to)
        if isinstance(picked, (tuple, list)) and len(picked) == 2:   # one date only while the user is still choosing
            day_from, day_to = picked
    st.markdown("#### Layers")
    show_routes = st.checkbox("Driven routes", value=True)
    show_heat = st.checkbox("Heat map", value=False)

shown = hazards[
    hazards["class_name"].isin(pick_classes)
    & hazards["max_severity"].isin(pick_levels)
    & hazards["status"].isin(pick_status)
    & hazards["road_name"].isin(pick_roads)
    & (hazards["n_observations"] >= min_obs)
]
if pd.notna(day_from):
    shown = shown[(seen.loc[shown.index] >= day_from) & (seen.loc[shown.index] <= day_to)]

# ---- map -----------------------------------------------------------------------------
fmap = folium.Map(location=list(cfg.dashboard.map_center), zoom_start=cfg.dashboard.map_zoom, control_scale=True)
bounds: list[list[float]] = []

if show_routes:
    for _, s in sessions.iterrows():
        route = route_points(s["route_json"])
        if route:
            folium.PolyLine(route, color="#52514e", weight=3, opacity=0.6,
                            tooltip=f"Session {s['id']}: {s['road_name']}").add_to(fmap)
            bounds += [route[0], route[-1]]

RADIUS = {"LOW": 6, "MEDIUM": 9, "HIGH": 12}
for _, h in shown.iterrows():
    color = cfg.dashboard.class_colors.get(h["class_name"], "#52514e")
    picture = snapshot_file(cfg, h["snapshot_path"])
    img = ""
    if picture is not None:
        try:
            data = base64.b64encode(picture.read_bytes()).decode("ascii")
            img = f'<img src="data:image/jpeg;base64,{data}" style="max-width:220px;max-height:160px;display:block;margin-bottom:6px">'
        except OSError:
            picture = None
    if picture is None and isinstance(h["snapshot_path"], str) and h["snapshot_path"]:
        img = f"<i>Snapshot {NOT_IN_DEMO}.</i><br>"
    popup = (
        f"{img}<b>Hazard {h['id']}: {html.escape(h['label'])}</b><br>"
        f"Severity: {h['max_severity'].capitalize()} (score {h['max_severity_score']:.2f})<br>"
        f"Best confidence: {h['max_confidence']:.2f}<br>"
        f"Seen {h['n_observations']} time(s) in {h['n_sessions']} session(s)<br>"
        f"First seen: {h['first_seen'] or '-'}<br>Last seen: {h['last_seen'] or '-'}<br>"
        f"Status: {html.escape(h['status'])}<br>Road: {html.escape(str(h['road_name']))}"
    )
    folium.CircleMarker(
        location=[h["latitude"], h["longitude"]],
        radius=RADIUS.get(h["max_severity"], 6),
        color="#ffffff", weight=2, fill=True, fill_color=color, fill_opacity=0.95,
        tooltip=f"{h['label']} ({h['max_severity'].capitalize()})",
        popup=folium.Popup(popup, max_width=260),
    ).add_to(fmap)
    bounds.append([h["latitude"], h["longitude"]])

if show_heat and not shown.empty:
    HeatMap(shown[["latitude", "longitude"]].values.tolist(), radius=22, blur=18).add_to(fmap)

if bounds:
    lats, lons = [b[0] for b in bounds], [b[1] for b in bounds]
    fmap.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(30, 30), max_zoom=18)

# ---- page ----------------------------------------------------------------------------
legend = "  ".join(
    f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:{cfg.dashboard.class_colors[c]};'
    f'margin-right:4px"></span>{short_label(c)}'
    for c in classes
)
st.markdown(
    f"**{len(shown)} of {len(hazards)} hazards shown.** &nbsp; {legend} &nbsp; | &nbsp; larger circle = higher severity",
    unsafe_allow_html=True,
)
st_folium(fmap, height=620, use_container_width=True, returned_objects=[])
st.caption(
    "Each position is the vehicle's GPS position when the hazard was seen, a few metres before the damage. "
    "Phone GPS is typically accurate to several metres. Hazards of the same class closer than "
    f"{cfg.mapping.merge_radius_m:g} m are merged into one."
)
