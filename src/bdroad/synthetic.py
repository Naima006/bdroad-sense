"""Generated test data: a drawn "dashcam" video, a matching GPS track and a scripted detector.

IMPORTANT: this is for checking that the SOFTWARE works (video reading, zone,
alerts, GPS sync, database, map, reports). The video is a cartoon road with
dark blobs. Nothing measured on it says anything about detection accuracy, and
the scripted detector is not a model: it simply reports the blobs that the
generator itself drew.

The scene is defined in metres along a straight road, so the same hazards can
be "driven past" several times at different speeds (to test hazard merging
across sessions).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .detector import Detection

# cv2 (and .render, which needs cv2) are imported inside the drawing methods, so that
# importing this module for SCRIPTED_MODEL_NAME (bdroad.report, the dashboard) does not
# need OpenCV. The online dashboard is installed without OpenCV.

SCRIPTED_MODEL_NAME = "SCRIPTED TEST DETECTOR (not a real model)"
METRES_PER_DEGREE = 111_195.0


@dataclass(frozen=True)
class SyntheticHazard:
    distance_m: float        # position along the road, measured from the start
    lateral_m: float         # left (-) or right (+) of the vehicle's path
    class_name: str
    peak_confidence: float = 0.7   # what the scripted detector reports when the blob is nearest
    width_m: float = 1.0
    length_m: float = 1.2


DEFAULT_HAZARDS: tuple[SyntheticHazard, ...] = (
    SyntheticHazard(30.0, 0.0, "D40_Pothole", 0.80),                       # in the path -> alert
    SyntheticHazard(60.0, -0.8, "D20_Alligator_Crack", 0.70, 1.6, 2.0),    # logged, no alert
    SyntheticHazard(90.0, 0.5, "D40_Pothole", 0.60),                       # in the path -> alert
    SyntheticHazard(110.0, 6.0, "D40_Pothole", 0.80),                      # roadside, outside the zone -> ignored
    SyntheticHazard(130.0, -0.3, "Other_Surface_Damage", 0.50, 1.4, 1.6),  # logged, no alert
    SyntheticHazard(150.0, 0.2, "D40_Pothole", 0.20),                      # too weak -> no alert, not mapped
    SyntheticHazard(170.0, 0.0, "D00_Longitudinal_Crack", 0.60, 0.25, 4.0),  # logged, no alert
)

DEFAULT_CLASS_NAMES = {
    0: "D00_Longitudinal_Crack",
    1: "D20_Alligator_Crack",
    2: "D40_Pothole",
    3: "Other_Surface_Damage",
}


@dataclass(frozen=True)
class SyntheticDrive:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    duration_s: float = 24.0
    speed_mps: float = 8.0               # about 29 km/h
    hazards: tuple[SyntheticHazard, ...] = DEFAULT_HAZARDS
    start_lat: float = 24.8990           # a point in Sylhet city; the track itself is made up
    start_lon: float = 91.8700
    bearing_deg: float = 35.0            # direction of travel, clockwise from north
    horizon: float = 0.45                # horizon height as a fraction of the frame
    d_near_m: float = 3.0                # distance of the road at the bottom edge of the frame
    d_far_m: float = 30.0                # hazards further away than this are not drawn
    road_half_width_m: float = 3.5
    seed: int = 0
    class_names: dict = field(default_factory=lambda: dict(DEFAULT_CLASS_NAMES))

    # ---- geometry -----------------------------------------------------------------

    @property
    def n_frames(self) -> int:
        return int(round(self.duration_s * self.fps))

    def vehicle_distance(self, t: float) -> float:
        return self.speed_mps * t

    def _px_per_m(self, d_ahead: float) -> float:
        near = 0.45 * self.width / self.road_half_width_m
        return near * self.d_near_m / d_ahead

    def project(self, d_ahead: float, lateral_m: float) -> tuple[float, float]:
        """Pixel position of a point on the road `d_ahead` metres in front of the camera."""
        y_h = self.horizon * self.height
        y = y_h + (self.height - y_h) * self.d_near_m / d_ahead
        x = self.width / 2 + lateral_m * self._px_per_m(d_ahead)
        return x, y

    def hazard_box(self, hazard: SyntheticHazard, t: float) -> tuple[float, float, float, float] | None:
        """Box of a hazard at time t, or None when it is not visible."""
        d_ahead = hazard.distance_m - self.vehicle_distance(t)
        if not (self.d_near_m <= d_ahead <= self.d_far_m):
            return None
        x, y = self.project(d_ahead, hazard.lateral_m)
        half_w = hazard.width_m / 2 * self._px_per_m(d_ahead)
        half_h = max(2.0, hazard.length_m / 2 * self._px_per_m(d_ahead) * 0.4)   # foreshortened
        x1, y1, x2, y2 = x - half_w, y - half_h, x + half_w, y + half_h
        x1c, y1c = max(0.0, x1), max(0.0, y1)
        x2c, y2c = min(self.width - 1.0, x2), min(self.height - 1.0, y2)
        if x2c - x1c < 2 or y2c - y1c < 2:
            return None
        return (x1c, y1c, x2c, y2c)

    def position_at_distance(self, distance_m: float) -> tuple[float, float]:
        """(lat, lon) of a point `distance_m` along the road."""
        b = math.radians(self.bearing_deg)
        lat = self.start_lat + distance_m * math.cos(b) / METRES_PER_DEGREE
        lon = self.start_lon + distance_m * math.sin(b) / (METRES_PER_DEGREE * math.cos(math.radians(self.start_lat)))
        return lat, lon

    # ---- scripted detections ------------------------------------------------------

    def scripted_detections(self, frame_index: int) -> list[Detection]:
        """The boxes the generator drew on a frame, as if a perfect detector found them."""
        t = frame_index / self.fps
        ids = {name: i for i, name in self.class_names.items()}
        out = []
        for k, hazard in enumerate(self.hazards):
            box = self.hazard_box(hazard, t)
            if box is None:
                continue
            d_ahead = hazard.distance_m - self.vehicle_distance(t)
            closeness = (self.d_far_m - d_ahead) / (self.d_far_m - self.d_near_m)   # 0 far .. 1 near
            confidence = hazard.peak_confidence * (0.5 + 0.5 * closeness)
            out.append(
                Detection(
                    track_id=k + 1,
                    class_id=ids[hazard.class_name],
                    class_name=hazard.class_name,
                    confidence=float(confidence),
                    x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                )
            )
        return out

    # ---- drawing ------------------------------------------------------------------

    def _background(self) -> np.ndarray:
        import cv2

        rng = np.random.default_rng(self.seed)
        h, w = self.height, self.width
        y_h = int(self.horizon * h)
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:y_h] = (200, 170, 130)                      # sky (BGR)
        img[y_h:] = (70, 110, 90)                        # ground beside the road
        road = np.array(
            [[w / 2, y_h], [w / 2 + 0.45 * w, h], [w / 2 - 0.45 * w, h]], dtype=np.int32
        )
        cv2.fillPoly(img, [road], (95, 95, 95))          # asphalt
        noise = rng.normal(0, 6, (h, w, 1))
        img[y_h:] = np.clip(img[y_h:].astype(np.float32) + noise[y_h:], 0, 255).astype(np.uint8)
        return img

    def render_frame(self, frame_index: int, background: np.ndarray | None = None) -> np.ndarray:
        import cv2

        img = (self._background() if background is None else background).copy()
        t = frame_index / self.fps
        travelled = self.vehicle_distance(t)

        # Dashed lane line on the left, moving towards the camera.
        dash, gap, lane = 3.0, 6.0, -1.75
        first = math.floor((travelled + self.d_near_m) / gap) * gap
        d = first
        while d < travelled + self.d_far_m + gap:
            a, b = max(d - travelled, self.d_near_m), min(d + dash - travelled, 60.0)
            if b > a:
                pts = [self.project(a, lane - 0.08), self.project(a, lane + 0.08),
                       self.project(b, lane + 0.08), self.project(b, lane - 0.08)]
                cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (220, 220, 220))
            d += gap

        for hazard in self.hazards:
            box = self.hazard_box(hazard, t)
            if box is None:
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            axes = (max(1, int((box[2] - box[0]) / 2)), max(1, int((box[3] - box[1]) / 2)))
            dark = {"D40_Pothole": 25, "D20_Alligator_Crack": 55, "Other_Surface_Damage": 70}.get(hazard.class_name, 35)
            cv2.ellipse(img, (int(cx), int(cy)), axes, 0, 0, 360, (dark, dark, dark), -1, cv2.LINE_AA)
            if hazard.class_name == "D40_Pothole":
                cv2.ellipse(img, (int(cx), int(cy)), axes, 0, 180, 360, (140, 140, 140), 2, cv2.LINE_AA)  # rim
        return img

    # ---- files --------------------------------------------------------------------

    def write_video(self, path: str | Path, codecs: tuple[str, ...] = ("mp4v",)) -> Path:
        from .render import open_video_writer

        path = Path(path)
        writer, _ = open_video_writer(path, self.fps, self.width, self.height, codecs)
        background = self._background()
        try:
            for i in range(self.n_frames):
                writer.write(self.render_frame(i, background))
        finally:
            writer.release()
        return path

    def write_gpx(
        self,
        path: str | Path,
        start_utc: datetime,
        noise_m: float = 0.0,
        interval_s: float = 1.0,
        margin_s: float = 3.0,
    ) -> Path:
        """Write a GPX track for this drive. The video's first frame is at `start_utc`.

        The track begins a little before the video and ends a little after it.
        `noise_m` adds random position error (standard deviation, metres) to
        imitate a phone GPS.
        """
        if start_utc.tzinfo is None:
            raise ValueError("start_utc must include a time zone.")
        rng = np.random.default_rng(self.seed + 1)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<gpx version="1.1" creator="bdroad synthetic test data" xmlns="http://www.topografix.com/GPX/1/1">',
            "  <trk><name>SYNTHETIC TEST TRACK (not a real drive)</name><trkseg>",
        ]
        t = -margin_s
        while t <= self.duration_s + margin_s + 1e-9:
            lat, lon = self.position_at_distance(self.vehicle_distance(t))
            if noise_m > 0:
                lat += rng.normal(0, noise_m) / METRES_PER_DEGREE
                lon += rng.normal(0, noise_m) / (METRES_PER_DEGREE * math.cos(math.radians(lat)))
            when = (start_utc + timedelta(seconds=t)).astimezone(timezone.utc)
            stamp = when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"
            lines.append(f'    <trkpt lat="{lat:.7f}" lon="{lon:.7f}"><time>{stamp}</time></trkpt>')
            t += interval_s
        lines += ["  </trkseg></trk>", "</gpx>", ""]
        path.write_text("\n".join(lines), encoding="utf-8")
        return path


def sidecar_path(video_path: str | Path) -> Path:
    """Where scripts/make_test_video.py notes the settings of a generated video."""
    return Path(video_path).with_suffix(".synthetic.json")


def drive_from_sidecar(video_path: str | Path) -> tuple[SyntheticDrive, str]:
    """Rebuild the SyntheticDrive of a generated video. Returns (drive, start time text)."""
    import json

    path = sidecar_path(video_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{Path(video_path).name} is not a generated test video (no {path.name} next to it). "
            f"The scripted detector only works on videos made by scripts/make_test_video.py."
        )
    info = json.loads(path.read_text(encoding="utf-8"))
    drive = SyntheticDrive(
        width=int(info["width"]), height=int(info["height"]), fps=float(info["fps"]),
        duration_s=float(info["duration_s"]), speed_mps=float(info["speed_mps"]), seed=int(info["seed"]),
    )
    return drive, str(info["start_utc"])


class ScriptedDetector:
    """Stands in for the real detector in software tests and in the dashboard demo.

    It reports exactly the blobs the generator drew, with fixed track IDs.
    The pipeline sets `frame_index` before each call so the script stays in
    step even when frames are skipped.
    """

    model_name = SCRIPTED_MODEL_NAME
    weights_sha256 = "none (scripted test detector)"

    def __init__(self, drive: SyntheticDrive):
        self.drive = drive
        self.names = dict(drive.class_names)
        self.frame_index = 0
        self.last_speed_ms: dict[str, float] = {}
        self.calls = 0

    def track(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        return self.drive.scripted_detections(self.frame_index)

    def reset_tracker(self) -> None:
        self.frame_index = 0
