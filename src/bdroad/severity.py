"""Rule-based severity: a heuristic PRIORITY score, not a measured depth or size.

score = class_weight * (size_weight * size + proximity_weight * proximity)

- size       box area divided by the zone area, clipped to 0..1
- proximity  how low the bottom of the box sits in the zone: 0 far, 1 near
- class_weight  how dangerous the class is considered (Pothole 1.0 ... Longitudinal 0.3)

All numbers come from the config and are starting values. In the thesis this must
be described as a heuristic priority score.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import SeverityConfig
from .detector import Detection
from .roi import HazardZone

LEVEL_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


@dataclass(frozen=True)
class Severity:
    score: float       # 0..1
    level: str         # LOW, MEDIUM or HIGH
    size: float        # the size term, 0..1
    proximity: float   # the proximity term, 0..1


def size_term(x1: float, y1: float, x2: float, y2: float, zone: HazardZone, full_at: float = 1.0) -> float:
    """Box area relative to the zone area, clipped to 0..1.

    `full_at` is the fraction of the zone a box must cover for the term to reach 1
    (severity.size_full_at in the config; 1.0 means plain box area / zone area).
    """
    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if zone.area <= 0 or full_at <= 0:
        return 0.0
    return min(1.0, box_area / (full_at * zone.area))


def level_for(score: float, cfg: SeverityConfig) -> str:
    if score < cfg.medium_from:
        return "LOW"
    if score < cfg.high_from:
        return "MEDIUM"
    return "HIGH"


def compute_severity(
    class_name: str, x1: float, y1: float, x2: float, y2: float, zone: HazardZone, cfg: SeverityConfig
) -> Severity:
    """Severity of one detection box."""
    if class_name not in cfg.class_weights:
        raise KeyError(
            f"No severity weight for class '{class_name}'. Add it under severity.class_weights in the config."
        )
    size = size_term(x1, y1, x2, y2, zone, cfg.size_full_at)
    proximity = zone.proximity(max(y1, y2))
    score = cfg.class_weights[class_name] * (cfg.size_weight * size + cfg.proximity_weight * proximity)
    score = max(0.0, min(1.0, score))
    return Severity(score=score, level=level_for(score, cfg), size=size, proximity=proximity)


@dataclass(frozen=True)
class ScoredDetection:
    """A detection together with its zone test and severity. This is what gets
    drawn on screen, checked by the alert rule and written to the database."""

    detection: Detection
    in_zone: bool
    severity: Severity


def score_detections(detections: list[Detection], zone: HazardZone, cfg: SeverityConfig) -> list[ScoredDetection]:
    return [
        ScoredDetection(
            detection=d,
            in_zone=zone.contains_box(*d.box),
            severity=compute_severity(d.class_name, *d.box, zone, cfg),
        )
        for d in detections
    ]


def max_level(a: str | None, b: str | None) -> str | None:
    """The higher of two severity levels (None counts as lowest)."""
    if a is None:
        return b
    if b is None:
        return a
    return a if LEVEL_ORDER[a] >= LEVEL_ORDER[b] else b
