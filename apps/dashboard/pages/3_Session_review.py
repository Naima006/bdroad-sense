"""Dashboard page 4: Session review. One processed drive in detail."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from bdroad.dedup import rebuild_hazards
from bdroad.report import detections_frame, short_label
from bdroad.store import Store
from common import load_tables, plain_layout, setup_page, snapshot_file

cfg, db_path = setup_page("Session review")
sessions, hazards = load_tables(db_path)

ids = sessions.sort_values("id", ascending=False)["id"].tolist()
labels = {int(s["id"]): f"Session {s['id']}: {s['road_name']} ({s['video_start_utc'] or 'no start time'})"
          for _, s in sessions.iterrows()}
session_id = st.selectbox("Session", ids, format_func=lambda i: labels[int(i)])
s = sessions[sessions["id"] == session_id].iloc[0]

with Store(db_path) as store:
    det = detections_frame(store, int(session_id))

a, b, c, d = st.columns(4)
a.metric("Distance", f"{s['distance_km']:.3f} km" if s["distance_km"] == s["distance_km"] and s["distance_km"] is not None else "no GPS")
b.metric("Video time covered", f"{(s['duration_s'] or 0):.0f} s")
c.metric("Alerts", int(s["n_alerts"]))
d.metric("Hazards linked", int(s["n_hazards"]))

with st.expander("How this session was produced (model and thresholds)", expanded=False):
    st.write(
        {
            "model": s["model_name"],
            "weights SHA-256": s["weights_sha256"],
            "label version": s["label_version"],
            "alert confidence": s["conf_threshold"],
            "detector confidence floor": s["detector_conf"],
            "image size": s["imgsz"],
            "detector on every N-th frame": s["detect_every"],
            "mode": s["mode"],
            "video": s["video_path"],
            "GPS track": s["gpx_path"],
            "frames processed": s["n_frames"],
            "frames without GPS position": s["frames_without_gps"],
            "status": s["status"],
            "notes": s["notes"],
        }
    )

st.subheader("Detections in the hazard zone over time")
if det.empty:
    st.caption("No detections were stored for this session.")
else:
    fig = go.Figure()
    for cls in [c for c in cfg.model.expected_classes if c in set(det["class_name"])]:
        part = det[det["class_name"] == cls]
        fig.add_scatter(
            x=part["video_time_s"], y=part["confidence"], mode="markers", name=short_label(cls),
            marker=dict(size=8, color=cfg.dashboard.class_colors.get(cls, "#52514e"),
                        line=dict(color="#fcfcfb", width=1)),
            customdata=part[["track_id", "severity_level"]],
            hovertemplate=short_label(cls) + " track #%{customdata[0]}<br>t = %{x:.1f} s<br>"
                          "confidence %{y:.2f}<br>severity %{customdata[1]}<extra></extra>",
        )
    alerts = det[det["alert_fired"] == 1]
    if not alerts.empty:
        fig.add_scatter(
            x=alerts["video_time_s"], y=alerts["confidence"], mode="markers", name="Alert fired",
            marker=dict(size=18, symbol="star", color="#d03b3b", line=dict(color="#fcfcfb", width=2)),
            customdata=alerts[["track_id", "label"]],
            hovertemplate="ALERT: %{customdata[1]} track #%{customdata[0]}<br>t = %{x:.1f} s<extra></extra>",
        )
    fig.add_hline(y=float(s["conf_threshold"]), line=dict(color="#898781", width=1, dash="dot"),
                  annotation_text=f"alert confidence {float(s['conf_threshold']):.2f}", annotation_position="top left")
    fig.update_xaxes(title_text="Video time (s)")
    fig.update_yaxes(title_text="Confidence", range=[0, 1.02])
    st.plotly_chart(plain_layout(fig, height=380), width="stretch")

    if not alerts.empty:
        st.subheader("Alerts")
        cols = st.columns(min(4, len(alerts)))
        for i, (_, r) in enumerate(alerts.iterrows()):
            with cols[i % len(cols)]:
                tracks = det[(det["track_id"] == r["track_id"]) & det["snapshot_path"].notna()]
                picture = snapshot_file(cfg, tracks["snapshot_path"].iloc[-1]) if not tracks.empty else None
                if picture is not None:
                    st.image(str(picture))
                st.caption(f"t = {r['video_time_s']:.1f} s, {r['label']}, track #{int(r['track_id'])}, "
                           f"{r['severity_level'].capitalize()}, confidence {r['confidence']:.2f}")

    with st.expander(f"All {len(det)} stored detection rows"):
        st.dataframe(
            det[["frame_index", "video_time_s", "utc_time", "track_id", "label", "confidence", "severity_level",
                 "severity_score", "alert_fired", "latitude", "longitude", "speed_mps", "hazard_id"]],
            hide_index=True, width="stretch",
        )

video = s["annotated_video_path"]
if video and Path(video).is_file():
    st.subheader("Annotated video")
    st.video(str(video))
else:
    st.caption("No annotated video was saved for this session (run the alert app with `--save-video`).")

with st.expander("Delete this session"):
    st.write("Removes the session and its detections, then rebuilds the hazard list. "
             "Hazards that remain keep their ID and status. This cannot be undone.")
    sure = st.checkbox(f"Yes, delete session {session_id}")
    if st.button("Delete session", disabled=not sure):
        with Store(db_path) as store:
            store.delete_session(int(session_id))
            rebuild_hazards(store, cfg)
        st.cache_data.clear()
        st.rerun()
