from __future__ import annotations

import pytest

from bdroad.roi import HazardZone, box_anchor

# A simple trapezoid in a 1000 x 1000 frame: wide at the bottom, narrow at the top.
TRAPEZOID = [(0.1, 0.9), (0.4, 0.5), (0.6, 0.5), (0.9, 0.9)]


@pytest.fixture()
def zone() -> HazardZone:
    return HazardZone.from_fractions(TRAPEZOID, 1000, 1000)


def test_fractions_become_pixels(zone):
    assert zone.points[0] == (100.0, 900.0)
    assert zone.points[2] == (600.0, 500.0)
    assert zone.y_top == 500.0
    assert zone.y_bottom == 900.0


def test_area_of_trapezoid(zone):
    # (bottom width + top width) / 2 * height = (800 + 200) / 2 * 400
    assert zone.area == pytest.approx(200_000.0)


@pytest.mark.parametrize(
    "x, y, expected",
    [
        (500, 700, True),    # centre
        (500, 501, True),    # just below the top edge
        (500, 499, False),   # just above the top edge
        (150, 880, True),    # bottom-left corner region
        (150, 600, False),   # left of the slanted side
        (850, 600, False),   # right of the slanted side
        (500, 950, False),   # below the zone
        (100, 900, True),    # exactly on a corner
        (500, 900, True),    # exactly on the bottom edge
    ],
)
def test_point_in_zone(zone, x, y, expected):
    assert zone.contains(x, y) is expected


def test_box_uses_bottom_centre(zone):
    assert box_anchor(400, 100, 600, 700) == (500.0, 700.0)
    # A tall box whose bottom is in the zone counts, even if most of it is above the zone.
    assert zone.contains_box(450, 100, 550, 700) is True
    # A box that overlaps the zone but whose bottom-centre is below it does not count.
    assert zone.contains_box(450, 600, 550, 960) is False


def test_proximity_runs_from_far_to_near(zone):
    assert zone.proximity(500) == 0.0
    assert zone.proximity(900) == 1.0
    assert zone.proximity(700) == pytest.approx(0.5)
    assert zone.proximity(100) == 0.0     # clipped
    assert zone.proximity(2000) == 1.0    # clipped


def test_zone_scales_with_frame_size():
    small = HazardZone.from_fractions(TRAPEZOID, 640, 360)
    assert small.contains(320, 250) is True
    assert small.points[3] == pytest.approx((576.0, 324.0))


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        HazardZone.from_fractions([(0, 0), (1, 1)], 100, 100)
    with pytest.raises(ValueError):
        HazardZone.from_fractions(TRAPEZOID, 0, 100)
