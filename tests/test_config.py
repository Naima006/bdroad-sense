from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bdroad.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, ConfigError, load_config

OUR_CLASSES = (
    "D00_Longitudinal_Crack",
    "D20_Alligator_Crack",
    "D40_Pothole",
    "Other_Surface_Damage",
)


def _write(tmp_path: Path, change) -> Path:
    """Copy the default config, apply a change to it, and save it in a temp folder."""
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    change(raw)
    out = tmp_path / "cfg.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def test_default_config_loads():
    cfg = load_config()
    assert cfg.model.expected_classes == OUR_CLASSES
    assert cfg.alerts.persistence == 3
    assert cfg.alerts.min_confidence == 0.25
    assert cfg.mapping.merge_radius_m == 10.0
    assert len(cfg.zone.polygon) == 4


def test_relative_paths_resolve_from_project_folder():
    cfg = load_config()
    #assert cfg.paths.weights == PROJECT_ROOT / "weights" / "best.pt"
    assert cfg.paths.weights == PROJECT_ROOT / "weights" / "YOLO11s-P2_train-v2_seed2.pt"
    assert cfg.paths.database.is_absolute()


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_unknown_setting_is_rejected(tmp_path):
    path = _write(tmp_path, lambda raw: raw["alerts"].update({"persistance": 5}))
    with pytest.raises(ConfigError, match="unknown setting"):
        load_config(path)


def test_missing_setting_is_rejected(tmp_path):
    path = _write(tmp_path, lambda raw: raw["model"].pop("imgsz"))
    with pytest.raises(ConfigError, match="missing: imgsz"):
        load_config(path)


def test_severity_thresholds_must_be_ordered(tmp_path):
    path = _write(tmp_path, lambda raw: raw["severity"].update({"medium_from": 0.9}))
    with pytest.raises(ConfigError, match="medium_from"):
        load_config(path)


def test_every_class_needs_a_severity_weight(tmp_path):
    path = _write(tmp_path, lambda raw: raw["severity"]["class_weights"].pop("D40_Pothole"))
    with pytest.raises(ConfigError, match="D40_Pothole"):
        load_config(path)


def test_alert_class_must_exist(tmp_path):
    path = _write(tmp_path, lambda raw: raw["alerts"].update({"always_alert_classes": ["Pothole"]}))
    with pytest.raises(ConfigError, match="unknown class"):
        load_config(path)


def test_imgsz_must_be_multiple_of_32(tmp_path):
    path = _write(tmp_path, lambda raw: raw["model"].update({"imgsz": 500}))
    with pytest.raises(ConfigError, match="multiple of 32"):
        load_config(path)


def test_overrides_return_a_checked_copy():
    cfg = load_config()
    changed = cfg.with_overrides(model={"imgsz": 480, "detect_every": None})
    assert changed.model.imgsz == 480
    assert changed.model.detect_every == cfg.model.detect_every
    assert cfg.model.imgsz == 640  # the original is untouched
    with pytest.raises(ConfigError):
        cfg.with_overrides(model={"imgsz": 100})
