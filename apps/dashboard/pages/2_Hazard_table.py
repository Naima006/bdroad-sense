"""Dashboard page 3: Hazard table with editable status."""

from __future__ import annotations

import streamlit as st

from bdroad.store import HAZARD_STATUSES, Store
from common import load_tables, setup_page, snapshot_file

cfg, db_path = setup_page("Hazard table")
sessions, hazards = load_tables(db_path)

if hazards.empty:
    st.info("No hazards with a GPS position yet.")
    st.stop()

st.caption("Click a column header to sort. Change the **Status** of a hazard, then press **Save status changes**. "
           "A status is kept when new sessions are added.")

view = hazards.sort_values(["severity_rank", "n_observations"], ascending=False)[
    ["id", "label", "max_severity", "max_severity_score", "max_confidence", "n_observations", "n_sessions",
     "road_name", "first_seen", "last_seen", "latitude", "longitude", "status"]
].reset_index(drop=True)

edited = st.data_editor(
    view, hide_index=True, width="stretch", key="hazard_editor",
    disabled=[c for c in view.columns if c != "status"],
    column_config={
        "id": "Hazard", "label": "Class", "max_severity": "Severity",
        "max_severity_score": st.column_config.NumberColumn("Score", format="%.2f"),
        "max_confidence": st.column_config.NumberColumn("Best confidence", format="%.2f"),
        "n_observations": "Times seen", "n_sessions": "Sessions", "road_name": "Road",
        "first_seen": "First seen (UTC)", "last_seen": "Last seen (UTC)",
        "latitude": st.column_config.NumberColumn("Latitude", format="%.6f"),
        "longitude": st.column_config.NumberColumn("Longitude", format="%.6f"),
        "status": st.column_config.SelectboxColumn("Status", options=list(HAZARD_STATUSES), required=True),
    },
)

changed = edited[edited["status"] != view["status"]]
if st.button("Save status changes", type="primary", disabled=changed.empty):
    with Store(db_path) as store:
        for _, row in changed.iterrows():
            store.set_hazard_status(int(row["id"]), str(row["status"]))
    st.cache_data.clear()
    st.success(f"Saved {len(changed)} change(s).")
    st.rerun()
if not changed.empty:
    st.caption(f"{len(changed)} unsaved change(s).")

st.subheader("Look at one hazard")
chosen = st.selectbox("Hazard", view["id"].tolist(),
                      format_func=lambda i: f"Hazard {i}: {view.loc[view['id'] == i, 'label'].iloc[0]}")
row = hazards[hazards["id"] == chosen].iloc[0]
left, right = st.columns([1, 2])
with left:
    picture = snapshot_file(cfg, row["snapshot_path"])
    if picture is not None:
        st.image(str(picture), caption="Snapshot from the best frame")
    else:
        st.caption("No snapshot stored for this hazard.")
with right:
    st.write(
        f"**{row['label']}**, severity {row['max_severity'].capitalize()} (score {row['max_severity_score']:.2f}), "
        f"status **{row['status']}**"
    )
    st.write(f"Seen {row['n_observations']} time(s) in {row['n_sessions']} session(s) on {row['road_name']}.")
    st.write(f"Position: {row['latitude']:.6f}, {row['longitude']:.6f}")
    with Store(db_path) as store:
        rows = store.detections(hazard_id=int(chosen))
    per_session = sorted({r["session_id"] for r in rows})
    st.write(f"Sessions: {', '.join(str(s) for s in per_session)}. Detection rows linked: {len(rows)}.")
