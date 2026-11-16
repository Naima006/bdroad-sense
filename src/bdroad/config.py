"""Typed configuration loaded from configs/default.yaml.

Why this file exists: every threshold and path is kept in one YAML file so that
nothing is hard-coded. This module reads that file, checks it, and hands the
rest of the code a set of small typed objects (cfg.alerts.persistence and so on).
A typing mistake in the YAML is reported with a clear message instead of
causing a confusing error later.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# src/bdroad/config.py -> project folder is two levels above the package folder.
PROJECT_ROOT = Path(os.environ.get("BDROAD_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

SEVERITY_LEVELS = ("LOW", "MEDIUM", "HIGH")


class ConfigError(ValueError):
    """Raised when the configuration file is missing something or has a wrong value."""


@dataclass(frozen=True)
class PathsConfig:
    weights: Path
    tracker: Path
    database: Path
    demo_database: Path
    snapshots_dir: Path
    output_dir: Path
    reports_dir: Path
    model_card: Path


@dataclass(frozen=True)
class ModelConfig:
    expected_classes: tuple[str, ...]
    label_version: str
    imgsz: int
    conf: float
    iou: float
    device: str
    half: bool
    detect_every: int


@dataclass(frozen=True)
class ZoneConfig:
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class SeverityConfig:
    class_weights: dict[str, float]
    size_weight: float
    size_full_at: float
    proximity_weight: float
    medium_from: float
    high_from: float


@dataclass(frozen=True)
class AlertsConfig:
    min_confidence: float
    persistence: int
    always_alert_classes: tuple[str, ...]
    alert_levels: tuple[str, ...]
    sound_enabled: bool
    sound_cooldown_s: float
    beep_frequency_hz: float
    beep_duration_s: float
    banner_seconds: float


@dataclass(frozen=True)
class GpsConfig:
    timezone: str
    max_gap_s: float


@dataclass(frozen=True)
class MappingConfig:
    merge_radius_m: float
    min_confidence: float


@dataclass(frozen=True)
class LoggingConfig:
    snapshot_padding: float
    snapshot_jpeg_quality: int
    snapshot_min_gain: float
    commit_every_n_frames: int
    store_untracked: bool
    video_codecs: tuple[str, ...]


@dataclass(frozen=True)
class DisplayConfig:
    window_name: str
    level_colors_bgr: dict[str, tuple[int, int, int]]
    banner_color_bgr: tuple[int, int, int]
    outside_zone_color_bgr: tuple[int, int, int]
    zone_color_bgr: tuple[int, int, int]


@dataclass(frozen=True)
class DashboardConfig:
    map_center: tuple[float, float]
    map_zoom: int
    class_colors: dict[str, str]
    level_colors: dict[str, str]


@dataclass(frozen=True)
class ReportConfig:
    title: str
    organisation: str


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    model: ModelConfig
    zone: ZoneConfig
    severity: SeverityConfig
    alerts: AlertsConfig
    gps: GpsConfig
    mapping: MappingConfig
    logging: LoggingConfig
    display: DisplayConfig
    dashboard: DashboardConfig
    report: ReportConfig
    source_file: Path

    def with_overrides(self, **sections: dict[str, Any]) -> "Config":
        """Return a copy with some values replaced.

        Example: cfg.with_overrides(model={"imgsz": 480}, paths={"weights": Path("x.pt")})
        Used by the command-line apps for options such as --weights and --imgsz.
        """
        changes = {}
        for section, values in sections.items():
            values = {k: v for k, v in values.items() if v is not None}
            if values:
                changes[section] = dataclasses.replace(getattr(self, section), **values)
        cfg = dataclasses.replace(self, **changes)
        _validate(cfg)
        return cfg


# --------------------------------------------------------------------------- loading


def _resolve(path_text: str, root: Path) -> Path:
    path = Path(str(path_text)).expanduser()
    return path if path.is_absolute() else (root / path)


def _section(raw: dict, name: str, cls: type) -> dict:
    """Return the raw values of one section after checking its key names."""
    if name not in raw or not isinstance(raw[name], dict):
        raise ConfigError(f"The config file has no '{name}:' section.")
    data = raw[name]
    wanted = {f.name for f in dataclasses.fields(cls)}
    missing = sorted(wanted - set(data))
    unknown = sorted(set(data) - wanted)
    if missing:
        raise ConfigError(f"Section '{name}' is missing: {', '.join(missing)}")
    if unknown:
        raise ConfigError(
            f"Section '{name}' has unknown setting(s): {', '.join(unknown)}. "
            f"Allowed settings: {', '.join(sorted(wanted))}"
        )
    return data


def _color(value: Any, where: str) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{where} must be a list of three numbers [blue, green, red].")
    return (int(value[0]), int(value[1]), int(value[2]))


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    """Read and check a YAML config file. With no path, configs/default.yaml is used."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    root = Path(root) if root else PROJECT_ROOT
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file is empty or not a YAML mapping: {config_path}")

    try:
        p = _section(raw, "paths", PathsConfig)
        paths = PathsConfig(**{k: _resolve(v, root) for k, v in p.items()})

        m = _section(raw, "model", ModelConfig)
        model = ModelConfig(
            expected_classes=tuple(str(c) for c in m["expected_classes"]),
            label_version=str(m["label_version"]),
            imgsz=int(m["imgsz"]),
            conf=float(m["conf"]),
            iou=float(m["iou"]),
            device=str(m["device"]),
            half=bool(m["half"]),
            detect_every=int(m["detect_every"]),
        )

        z = _section(raw, "zone", ZoneConfig)
        zone = ZoneConfig(polygon=tuple((float(x), float(y)) for x, y in z["polygon"]))

        s = _section(raw, "severity", SeverityConfig)
        severity = SeverityConfig(
            class_weights={str(k): float(v) for k, v in s["class_weights"].items()},
            size_weight=float(s["size_weight"]),
            size_full_at=float(s["size_full_at"]),
            proximity_weight=float(s["proximity_weight"]),
            medium_from=float(s["medium_from"]),
            high_from=float(s["high_from"]),
        )

        a = _section(raw, "alerts", AlertsConfig)
        alerts = AlertsConfig(
            min_confidence=float(a["min_confidence"]),
            persistence=int(a["persistence"]),
            always_alert_classes=tuple(str(c) for c in (a["always_alert_classes"] or [])),
            alert_levels=tuple(str(c).upper() for c in (a["alert_levels"] or [])),
            sound_enabled=bool(a["sound_enabled"]),
            sound_cooldown_s=float(a["sound_cooldown_s"]),
            beep_frequency_hz=float(a["beep_frequency_hz"]),
            beep_duration_s=float(a["beep_duration_s"]),
            banner_seconds=float(a["banner_seconds"]),
        )

        g = _section(raw, "gps", GpsConfig)
        gps = GpsConfig(timezone=str(g["timezone"]), max_gap_s=float(g["max_gap_s"]))

        mp = _section(raw, "mapping", MappingConfig)
        mapping = MappingConfig(
            merge_radius_m=float(mp["merge_radius_m"]),
            min_confidence=float(mp["min_confidence"]),
        )

        lg = _section(raw, "logging", LoggingConfig)
        logging_cfg = LoggingConfig(
            snapshot_padding=float(lg["snapshot_padding"]),
            snapshot_jpeg_quality=int(lg["snapshot_jpeg_quality"]),
            snapshot_min_gain=float(lg["snapshot_min_gain"]),
            commit_every_n_frames=int(lg["commit_every_n_frames"]),
            store_untracked=bool(lg["store_untracked"]),
            video_codecs=tuple(str(c) for c in lg["video_codecs"]),
        )

        d = _section(raw, "display", DisplayConfig)
        display = DisplayConfig(
            window_name=str(d["window_name"]),
            level_colors_bgr={
                str(k).upper(): _color(v, f"display.level_colors_bgr.{k}")
                for k, v in d["level_colors_bgr"].items()
            },
            banner_color_bgr=_color(d["banner_color_bgr"], "display.banner_color_bgr"),
            outside_zone_color_bgr=_color(d["outside_zone_color_bgr"], "display.outside_zone_color_bgr"),
            zone_color_bgr=_color(d["zone_color_bgr"], "display.zone_color_bgr"),
        )

        db = _section(raw, "dashboard", DashboardConfig)
        dashboard = DashboardConfig(
            map_center=(float(db["map_center"][0]), float(db["map_center"][1])),
            map_zoom=int(db["map_zoom"]),
            class_colors={str(k): str(v) for k, v in db["class_colors"].items()},
            level_colors={str(k).upper(): str(v) for k, v in db["level_colors"].items()},
        )

        r = _section(raw, "report", ReportConfig)
        report = ReportConfig(title=str(r["title"]), organisation=str(r["organisation"]))
    except ConfigError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ConfigError(f"Wrong value in {config_path}: {exc}") from exc

    cfg = Config(
        paths=paths,
        model=model,
        zone=zone,
        severity=severity,
        alerts=alerts,
        gps=gps,
        mapping=mapping,
        logging=logging_cfg,
        display=display,
        dashboard=dashboard,
        report=report,
        source_file=config_path,
    )
    _validate(cfg)
    return cfg


# ------------------------------------------------------------------------ validation


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _validate(cfg: Config) -> None:
    """Check that the values make sense together."""
    m = cfg.model
    _check(len(m.expected_classes) > 0, "model.expected_classes must not be empty.")
    _check(len(set(m.expected_classes)) == len(m.expected_classes), "model.expected_classes has a repeated name.")
    _check(m.imgsz >= 32 and m.imgsz % 32 == 0, "model.imgsz must be a multiple of 32 (for example 480 or 640).")
    _check(0.0 < m.conf < 1.0, "model.conf must be between 0 and 1.")
    _check(0.0 < m.iou <= 1.0, "model.iou must be between 0 and 1.")
    _check(m.detect_every >= 1, "model.detect_every must be 1 or more.")

    poly = cfg.zone.polygon
    _check(len(poly) >= 3, "zone.polygon needs at least 3 points.")
    for x, y in poly:
        _check(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0, "zone.polygon points must be fractions between 0 and 1.")

    s = cfg.severity
    missing = [c for c in m.expected_classes if c not in s.class_weights]
    _check(not missing, f"severity.class_weights has no weight for: {', '.join(missing)}")
    for name, weight in s.class_weights.items():
        _check(0.0 <= weight <= 1.0, f"severity.class_weights.{name} must be between 0 and 1.")
    _check(s.size_weight >= 0 and s.proximity_weight >= 0, "severity weights must not be negative.")
    _check(
        abs(s.size_weight + s.proximity_weight - 1.0) < 1e-6,
        "severity.size_weight + severity.proximity_weight must add up to 1.",
    )
    _check(0.0 < s.medium_from < s.high_from <= 1.0, "severity needs 0 < medium_from < high_from <= 1.")
    _check(0.0 < s.size_full_at <= 1.0, "severity.size_full_at must be above 0 and at most 1.")

    a = cfg.alerts
    _check(0.0 < a.min_confidence < 1.0, "alerts.min_confidence must be between 0 and 1.")
    _check(a.persistence >= 1, "alerts.persistence must be 1 or more.")
    unknown = [c for c in a.always_alert_classes if c not in m.expected_classes]
    _check(not unknown, f"alerts.always_alert_classes has unknown class name(s): {', '.join(unknown)}")
    bad = [lv for lv in a.alert_levels if lv not in SEVERITY_LEVELS]
    _check(not bad, f"alerts.alert_levels may only contain LOW, MEDIUM, HIGH (found: {', '.join(bad)})")
    _check(a.sound_cooldown_s >= 0, "alerts.sound_cooldown_s must not be negative.")

    _check(cfg.gps.max_gap_s > 0, "gps.max_gap_s must be positive.")
    _check(cfg.mapping.merge_radius_m > 0, "mapping.merge_radius_m must be positive.")
    _check(0.0 < cfg.mapping.min_confidence < 1.0, "mapping.min_confidence must be between 0 and 1.")
    _check(cfg.logging.commit_every_n_frames >= 1, "logging.commit_every_n_frames must be 1 or more.")
    _check(1 <= cfg.logging.snapshot_jpeg_quality <= 100, "logging.snapshot_jpeg_quality must be 1 to 100.")
    _check(
        len(cfg.logging.video_codecs) > 0 and all(len(c) == 4 for c in cfg.logging.video_codecs),
        "logging.video_codecs must list four-letter codec codes such as avc1 or mp4v.",
    )
    for level in SEVERITY_LEVELS:
        _check(level in cfg.display.level_colors_bgr, f"display.level_colors_bgr has no colour for {level}.")

    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(cfg.gps.timezone)
    except Exception as exc:  # unknown zone name, or tzdata missing
        raise ConfigError(f"gps.timezone '{cfg.gps.timezone}' is not a known time zone: {exc}") from exc
