from __future__ import annotations

import pytest

from bdroad.roi import HazardZone
from bdroad.severity import compute_severity, level_for, max_level, size_term

# Rectangle zone: x 0..1000, y 500..1000 in a 1000 x 1000 frame. Area = 500,000.
RECT = [(0.0, 1.0), (0.0, 0.5), (1.0, 0.5), (1.0, 1.0)]


@pytest.fixture()
def zone() -> HazardZone:
    return HazardZone.from_fractions(RECT, 1000, 1000)


def test_size_term_is_box_area_over_zone_area(zone):
    assert size_term(0, 500, 500, 1000, zone) == pytest.approx(0.5)   # 250,000 / 500,000
    assert size_term(0, 0, 1000, 1000, zone) == 1.0                   # clipped at 1
    assert size_term(10, 10, 10, 10, zone) == 0.0


def test_score_formula(cfg, zone):
    # Pothole (weight 1.0), size 0.5, bottom at the near edge (proximity 1.0):
    # 1.0 * (0.6 * 0.5 + 0.4 * 1.0) = 0.70 -> HIGH
    s = compute_severity("D40_Pothole", 0, 500, 500, 1000, zone, cfg.severity)
    assert s.size == pytest.approx(0.5)
    assert s.proximity == pytest.approx(1.0)
    assert s.score == pytest.approx(0.70)
    assert s.level == "HIGH"


def test_class_weight_scales_the_score(cfg, zone):
    box = (0, 500, 500, 1000)
    pothole = compute_severity("D40_Pothole", *box, zone, cfg.severity)
    alligator = compute_severity("D20_Alligator_Crack", *box, zone, cfg.severity)
    longitudinal = compute_severity("D00_Longitudinal_Crack", *box, zone, cfg.severity)
    assert alligator.score == pytest.approx(0.6 * pothole.score)
    assert longitudinal.score == pytest.approx(0.3 * pothole.score)
    assert alligator.level == "MEDIUM"   # 0.42
    assert longitudinal.level == "LOW"   # 0.21


def test_far_small_pothole_is_low(cfg, zone):
    # Small box near the far edge: size 0.002, proximity 0.1 -> about 0.04
    s = compute_severity("D40_Pothole", 480, 520, 520, 550, zone, cfg.severity)
    assert s.level == "LOW"
    assert 0.0 < s.score < 0.33


def test_size_full_at_rescales_the_size_term(cfg, zone):
    import dataclasses

    # A box covering 10% of the zone.
    box = (0, 500, 500, 600)
    assert size_term(*box, zone) == pytest.approx(0.10)
    assert size_term(*box, zone, full_at=0.2) == pytest.approx(0.50)
    assert size_term(*box, zone, full_at=0.05) == 1.0
    tuned = dataclasses.replace(cfg.severity, size_full_at=0.2)
    assert compute_severity("D40_Pothole", *box, zone, tuned).size == pytest.approx(0.50)
    assert compute_severity("D40_Pothole", *box, zone, cfg.severity).size == pytest.approx(0.10)


def test_level_boundaries(cfg):
    sev = cfg.severity
    assert level_for(0.0, sev) == "LOW"
    assert level_for(0.3299, sev) == "LOW"
    assert level_for(0.33, sev) == "MEDIUM"
    assert level_for(0.6599, sev) == "MEDIUM"
    assert level_for(0.66, sev) == "HIGH"
    assert level_for(1.0, sev) == "HIGH"


def test_unknown_class_gives_clear_error(cfg, zone):
    with pytest.raises(KeyError, match="severity.class_weights"):
        compute_severity("Manhole", 0, 500, 500, 1000, zone, cfg.severity)


def test_max_level():
    assert max_level("LOW", "HIGH") == "HIGH"
    assert max_level("MEDIUM", "LOW") == "MEDIUM"
    assert max_level(None, "LOW") == "LOW"
    assert max_level("HIGH", None) == "HIGH"
