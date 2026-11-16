"""Forward hazard zone: the trapezoid of road directly ahead of the vehicle.

Why: a dashcam sees damage on the roadside, in other lanes and far away. Only
damage the vehicle is about to drive over should raise an alert. A detection
"counts" when the bottom-centre of its box lies inside the zone, because the
bottom edge of a box is where the damage touches the road nearest to the car.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class HazardZone:
    """The zone in pixel coordinates for one frame size."""

    points: tuple[tuple[float, float], ...]  # polygon corners (x, y) in pixels
    frame_width: int
    frame_height: int

    @classmethod
    def from_fractions(
        cls, polygon: Sequence[Sequence[float]], frame_width: int, frame_height: int
    ) -> "HazardZone":
        """Build the zone from config fractions (0..1) and the frame size in pixels."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame size must be positive.")
        if len(polygon) < 3:
            raise ValueError("A zone needs at least 3 points.")
        pts = tuple((float(x) * frame_width, float(y) * frame_height) for x, y in polygon)
        return cls(points=pts, frame_width=frame_width, frame_height=frame_height)

    # ---- geometry -----------------------------------------------------------------

    @property
    def area(self) -> float:
        """Polygon area in square pixels (shoelace formula)."""
        total = 0.0
        n = len(self.points)
        for i in range(n):
            x1, y1 = self.points[i]
            x2, y2 = self.points[(i + 1) % n]
            total += x1 * y2 - x2 * y1
        return abs(total) / 2.0

    @property
    def y_top(self) -> float:
        """Top edge of the zone (far from the car)."""
        return min(y for _, y in self.points)

    @property
    def y_bottom(self) -> float:
        """Bottom edge of the zone (near the car)."""
        return max(y for _, y in self.points)

    def contains(self, x: float, y: float) -> bool:
        """True when the point is inside the polygon (points on an edge count as inside)."""
        pts = self.points
        n = len(pts)
        inside = False
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if _on_segment(x, y, x1, y1, x2, y2):
                return True
            # Ray casting: count how many edges a horizontal ray to the right crosses.
            if (y1 > y) != (y2 > y):
                x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_cross:
                    inside = not inside
        return inside

    def contains_box(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """True when the bottom-centre of a box is inside the zone."""
        ax, ay = box_anchor(x1, y1, x2, y2)
        return self.contains(ax, ay)

    def proximity(self, y: float) -> float:
        """How near the car a height in the frame is: 0 at the far edge, 1 at the near edge."""
        span = self.y_bottom - self.y_top
        if span <= 0:
            return 0.0
        return float(np.clip((y - self.y_top) / span, 0.0, 1.0))

    def as_int_array(self) -> np.ndarray:
        """Corner points as an integer array, the form OpenCV drawing functions expect."""
        return np.array(self.points, dtype=np.int32).reshape(-1, 1, 2)


def box_anchor(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Bottom-centre point of a box."""
    return ((x1 + x2) / 2.0, max(y1, y2))


def _on_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float, eps: float = 1e-9) -> bool:
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1) + abs(y2 - y1)):
        return False
    return min(x1, x2) - eps <= px <= max(x1, x2) + eps and min(y1, y2) - eps <= py <= max(y1, y2) + eps
