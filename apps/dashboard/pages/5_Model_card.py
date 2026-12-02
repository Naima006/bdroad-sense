"""Dashboard page 6: Model card. Which weights are in use, verified results, known limits.

The numbers come from docs/model_card.yaml, which the team keeps in step with
the notebooks. Nothing on this page is computed or estimated by the dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "src", _ROOT / "apps" / "dashboard"):   # works without "pip install" (online demo)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
import streamlit as st
import yaml

from common import NOT_IN_DEMO, is_read_only, load_tables, setup_page

cfg, db_path = setup_page("Model card")


def show_table(block: dict) -> None:
    st.dataframe(pd.DataFrame(block["rows"], columns=block["columns"]).astype(str), hide_index=True, width="stretch")
    st.caption(block["caption"])
    for note in block.get("notes", []):
        st.markdown(f"- {note}")


# ---- weights currently configured ---------------------------------------------------
st.subheader("Weights configured for the alert app")
weights = cfg.paths.weights
st.write(f"`paths.weights` = `{weights}`")
if not weights.exists() and is_read_only(db_path):
    st.info(f"Model weights are {NOT_IN_DEMO}. Detection runs offline on the vehicle laptop; "
            "the model that produced each session is listed below.")
elif not weights.exists():
    st.error("This file does not exist. Put the model there or change `paths.weights` in `configs/default.yaml`.")
elif st.button("Load the weights and check the classes"):
    try:
        with st.spinner("Loading the model..."):
            from bdroad.detector import Detector

            detector = Detector(cfg)
        st.success("Class order matches the project.")
        st.write({
            "model": detector.model_name,
            "weights SHA-256": detector.weights_sha256,
            "classes read from the weights file": detector.names,
            "label version set in the config": cfg.model.label_version,
            "image size": cfg.model.imgsz,
        })
    except Exception as exc:   # shown to the user instead of a crash
        st.error(str(exc))

# ---- models that produced the data --------------------------------------------------
st.subheader("Models that produced the data in this database")
if db_path.exists():
    sessions, _ = load_tables(db_path)
    used = (
        sessions.groupby(["model_name", "weights_sha256", "label_version", "conf_threshold", "imgsz"], dropna=False)
        .agg(sessions=("id", "count"), session_ids=("id", lambda x: ", ".join(str(i) for i in x)))
        .reset_index()
    )
    st.dataframe(
        used, hide_index=True, width="stretch",
        column_config={"model_name": "Model", "weights_sha256": "Weights SHA-256", "label_version": "Labels",
                       "conf_threshold": "Alert confidence", "imgsz": "Image size",
                       "sessions": "Sessions", "session_ids": "Session IDs"},
    )
else:
    st.caption("No database yet.")

# ---- verified results ---------------------------------------------------------------
if not cfg.paths.model_card.is_file():
    st.warning(f"`{cfg.paths.model_card}` not found, so no results are shown.")
    st.stop()
card = yaml.safe_load(cfg.paths.model_card.read_text(encoding="utf-8"))

st.subheader(f"Detector results (label version {card['label_version']})")
st.caption(f"Source: {card['source']}. Last updated {card['updated']}.")
st.write(card["training_summary"])
show_table(card["benchmark"])
st.subheader("Does pre-training on RDD-2022 help?")
show_table(card["two_stage"])
# st.subheader("Annotator agreement")
# show_table(card["agreement"])

st.subheader("Known limitations")
for item in card["limitations"]:
    st.markdown(f"- {item}")
