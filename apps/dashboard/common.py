"""Shared helpers for the dashboard pages (database choice, cached loading, banners).

The dashboard only READS the event store, apart from two deliberate edits:
changing a hazard's status (Hazard table page) and deleting a session
(Session review page). All numbers come from bdroad.report, the same code the
exported reports use.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from bdroad.config import Config, load_config
from bdroad.report import has_scripted_data, hazards_frame, sessions_frame
from bdroad.store import Store

LEVELS = ["LOW", "MEDIUM", "HIGH"]
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"


@st.cache_resource
def get_config() -> Config:
    return load_config(os.environ.get("BDROAD_CONFIG") or None)


def setup_page(title: str) -> tuple[Config, Path]:
    """Call first on every page. Returns the config and the chosen database file."""
    st.set_page_config(page_title=f"{title} | BDRoad-Sense", page_icon=":material/add_road:", layout="wide")
    cfg = get_config()
    st.sidebar.markdown("### BDRoad-Sense-Sylhet")
    forced = os.environ.get("BDROAD_DB")
    if forced:
        db_path = Path(forced)
        st.sidebar.caption(f"Database: `{db_path.name}` (set by BDROAD_DB)")
    else:
        options = {
            "Survey database": cfg.paths.database,
            "Demo database (generated test data)": cfg.paths.demo_database,
        }
        if "db_choice" not in st.session_state:
            # Start on the survey database if it exists, otherwise on the demo data.
            st.session_state["db_choice"] = (
                "Survey database" if cfg.paths.database.exists() or not cfg.paths.demo_database.exists()
                else "Demo database (generated test data)"
            )
        choice = st.sidebar.radio("Data source", list(options), key="db_choice")
        db_path = options[choice]
        st.sidebar.caption(f"`{db_path.name}`")
    if st.sidebar.button("Reload data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.title(title)
    return cfg, db_path


def _stamp(db_path: Path) -> float:
    """Changes whenever the database changes, so cached tables are refreshed."""
    stamps = [p.stat().st_mtime for p in (db_path, Path(str(db_path) + "-wal")) if p.exists()]
    return max(stamps) if stamps else 0.0


@st.cache_data(show_spinner=False)
def _load(db_path_text: str, stamp: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    with Store(db_path_text) as store:
        return sessions_frame(store), hazards_frame(store)


def load_tables(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sessions, hazards). Stops the page with a helpful message when there is no data."""
    if not db_path.exists():
        st.info(
            f"No database yet at `{db_path}`.\n\n"
            "Process a drive first, for example:\n\n"
            "```\npython apps/run_dashcam.py --source data/videos/road.mp4 --gpx data/gpx/road.gpx "
            '--start-time "2026-11-20 10:15:03" --road "Airport Road"\n```\n'
            "To try the dashboard with generated test data instead: "
            "`python scripts/make_demo_data.py`, then choose **Demo database** in the sidebar."
        )
        st.stop()
    sessions, hazards = _load(str(db_path), _stamp(db_path))
    if sessions.empty:
        st.info("The database has no sessions yet. Process a drive with `apps/run_dashcam.py`.")
        st.stop()
    if has_scripted_data(sessions):
        st.warning(
            "**Generated test data.** At least one session here came from the scripted test detector on a "
            "drawn video with a made-up GPS track. It shows that the software works. It is not a survey "
            "and says nothing about detection accuracy.",
            icon=":material/science:",
        )
    return sessions, hazards


def snapshot_file(cfg: Config, relative: str | None) -> Path | None:
    if not relative:
        return None
    path = cfg.paths.snapshots_dir / relative
    return path if path.is_file() else None


def plain_layout(fig, height: int = 340):
    """Quiet chart styling: recessive grid, ink-coloured text, legend on top."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(showgrid=False, linecolor="#c3c2b7", tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig
