"""Full chain on generated data: three drives of the same road -> merged hazards -> dashboard pages.

Scripted stand-in detector, drawn video, made-up GPS track. This checks that the
software fits together. It is not a detection-accuracy test.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
import yaml

from bdroad.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from bdroad.geo import haversine_m
from bdroad.pipeline import run_session
from bdroad.report import class_severity_counts, hazards_frame, overview_numbers, sessions_frame
from bdroad.store import Store
from bdroad.synthetic import DEFAULT_HAZARDS, ScriptedDetector, SyntheticDrive

START = datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc)
DRIVES = [(8.0, 0.0, 1), (10.0, 1.0, 2), (6.0, 1.0, 3)]     # speed m/s, GPS noise m, seed
MAPPED = {0: "D40_Pothole", 1: "D20_Alligator_Crack", 2: "D40_Pothole", 4: "Other_Surface_Damage",
          6: "D00_Longitudinal_Crack"}                        # index in DEFAULT_HAZARDS -> class


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A temporary config + database holding three scripted sessions of the same road."""
    tmp = tmp_path_factory.mktemp("e2e")
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for key in ("database", "demo_database", "snapshots_dir", "output_dir", "reports_dir"):
        raw["paths"][key] = str(tmp / raw["paths"][key].split("/")[-1])
    for key in ("weights", "tracker", "model_card"):
        raw["paths"][key] = str(PROJECT_ROOT / raw["paths"][key])
    raw["alerts"]["sound_enabled"] = False
    config_file = tmp / "config.yaml"
    config_file.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(config_file)

    with Store(cfg.paths.database) as store:
        for n, (speed, noise, seed) in enumerate(DRIVES):
            drive = SyntheticDrive(width=320, height=180, fps=10.0, duration_s=192.0 / speed, speed_mps=speed, seed=seed)
            video = drive.write_video(tmp / f"drive{n}.mp4")
            start = START + timedelta(days=n)
            gpx = drive.write_gpx(tmp / f"drive{n}.gpx", start, noise_m=noise)
            run_session(cfg, video, ScriptedDetector(drive), store=store, gpx_path=gpx, video_start_utc=start,
                        road_name="Synthetic test road", save_video=tmp / f"drive{n}_alerts.mp4")
    return cfg, config_file


def test_three_drives_merge_into_five_hazards(world):
    cfg, _ = world
    with Store(cfg.paths.database) as store:
        hazards = store.hazards()
        assert store.counts()["sessions"] == 3
    # 7 drawn hazards: one is on the roadside (never in the zone), one is too weak to be mapped.
    assert sorted(h["class_name"] for h in hazards) == sorted(MAPPED.values())
    for h in hazards:
        assert (h["n_observations"], h["n_sessions"]) == (3, 3)
        assert h["status"] == "open"
        assert h["road_name"] == "Synthetic test road"
        assert h["first_seen"] < h["last_seen"]
        assert h["snapshot_path"]


def test_hazard_positions_are_close_to_where_the_blobs_were_drawn(world):
    cfg, _ = world
    reference = SyntheticDrive()
    with Store(cfg.paths.database) as store:
        hazards = store.hazards()
    for index, class_name in MAPPED.items():
        true_lat, true_lon = reference.position_at_distance(DEFAULT_HAZARDS[index].distance_m)
        nearest = min(
            haversine_m(h["latitude"], h["longitude"], true_lat, true_lon)
            for h in hazards if h["class_name"] == class_name
        )
        # The logged position is the vehicle's, about 3 m before the blob, plus GPS noise.
        assert nearest < 6.0


def test_report_tables_agree_with_the_database(world):
    cfg, _ = world
    with Store(cfg.paths.database) as store:
        sessions, hazards = sessions_frame(store), hazards_frame(store)
    numbers = overview_numbers(sessions, hazards)
    assert numbers["sessions"] == 3
    assert numbers["hazards"] == numbers["active_hazards"] == numbers["seen_in_2plus_sessions"] == 5
    assert numbers["km_surveyed"] == pytest.approx(3 * 0.192, abs=0.01)
    assert numbers["alerts"] == 6                      # two potholes in the path, three drives
    assert bool(sessions["is_scripted"].all())
    table = class_severity_counts(hazards, list(cfg.model.expected_classes))
    assert int(table.to_numpy().sum()) == 5
    assert int(table.loc["D40_Pothole"].sum()) == 2


@pytest.mark.parametrize(
    "page",
    ["Home.py", "pages/1_Hazard_map.py", "pages/2_Hazard_table.py", "pages/3_Session_review.py",
     "pages/4_Reports.py", "pages/5_Model_card.py"],
)
def test_dashboard_page_runs_without_errors(world, page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    cfg, config_file = world
    script = PROJECT_ROOT / "apps" / "dashboard" / page
    if not script.exists():
        pytest.skip(f"{page} is not built yet")
    monkeypatch.setenv("BDROAD_CONFIG", str(config_file))
    monkeypatch.setenv("BDROAD_DB", str(cfg.paths.database))
    monkeypatch.syspath_prepend(str(script.parent if script.parent.name == "dashboard" else script.parent.parent))
    app = AppTest.from_file(str(script), default_timeout=60)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.title) == 1
    assert any("Generated test data" in w.value for w in app.warning)   # the demo-data banner is shown


def test_dashboard_explains_a_missing_database(world, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    _, config_file = world
    script = PROJECT_ROOT / "apps" / "dashboard" / "Home.py"
    monkeypatch.setenv("BDROAD_CONFIG", str(config_file))
    monkeypatch.setenv("BDROAD_DB", str(tmp_path / "nothing.sqlite"))
    monkeypatch.syspath_prepend(str(script.parent))
    app = AppTest.from_file(str(script), default_timeout=60)
    app.run()
    assert not app.exception
    assert any("No database yet" in i.value for i in app.info)
    assert not (tmp_path / "nothing.sqlite").exists()     # looking must not create a database
