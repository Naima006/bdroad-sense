"""Shared pytest fixtures.

These tests check that the SOFTWARE works (maths, rules, database, files).
They run on synthetic data and say nothing about detection accuracy.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bdroad.config import DEFAULT_CONFIG_PATH, Config, load_config


@pytest.fixture()
def cfg(tmp_path: Path) -> Config:
    """The default config, with every output path redirected to a temporary folder."""
    base = load_config(DEFAULT_CONFIG_PATH)
    return base.with_overrides(
        paths={
            "database": tmp_path / "test.sqlite",
            "demo_database": tmp_path / "demo.sqlite",
            "snapshots_dir": tmp_path / "snapshots",
            "output_dir": tmp_path / "output",
            "reports_dir": tmp_path / "reports",
        },
        alerts={"sound_enabled": False},
    )
