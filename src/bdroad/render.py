"""Overlay drawing: boxes, hazard zone, alert banner and status text on a frame.

Drawing changes the frame it is given, so pass a copy if the clean frame is
still needed (for example for snapshots).
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from .alerts import Alert
from .config import DisplayConfig
from .detector import Detection
from .roi import HazardZone
from .severity import ScoredDetection

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def short_label(class_name: str) -> str:
    """'D40_Pothole' -> 'Pothole', 'Other_Surface_Damage' -> 'Other Surface Damage'."""
    return re.sub(r"^D\d+_", "", class_name).replace("_", " ")


def _scale(frame: np.ndarray) -> float:
    """Text and line sizes are relative to a 720-pixel-high frame."""
    return max(0.4, frame.shape[0] / 720.0)


def _text_box(frame: np.ndarray, text: str, x: int, y: int, bg: tuple, fg: tuple = WHITE, scale: float = 0.5) -> None:
    """Text on a filled background. (x, y) is the top-left corner of the background."""
    thickness = max(1, round(scale * 2))
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    pad = max(2, round(4 * scale))
    h, w = frame.shape[:2]
    x = int(max(0, min(x, w - tw - 2 * pad)))
    y = int(max(0, min(y, h - th - baseline - 2 * pad)))
    cv2.rectangle(frame, (x, y), (x + tw + 2 * pad, y + th + baseline + 2 * pad), bg, -1)
    cv2.putText(frame, text, (x + pad, y + pad + th), FONT, scale, fg, thickness, cv2.LINE_AA)


def draw_zone(frame: np.ndarray, zone: HazardZone, cfg: DisplayConfig) -> None:
    s = _scale(frame)
    cv2.polylines(frame, [zone.as_int_array()], isClosed=True, color=cfg.zone_color_bgr, thickness=max(1, round(2 * s)))


def draw_plain_detections(frame: np.ndarray, detections: list[Detection], color: tuple = (0, 200, 255)) -> None:
    """Boxes and labels only (used by scripts/annotate_video.py, no zone or severity)."""
    s = _scale(frame)
    for d in detections:
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(frame, p1, p2, color, max(1, round(2 * s)))
        _text_box(frame, f"{short_label(d.class_name)} {d.confidence:.2f}", p1[0], p1[1] - round(24 * s), color, BLACK, 0.5 * s)


def draw_scored_detections(
    frame: np.ndarray, items: list[ScoredDetection], cfg: DisplayConfig, alerted_ids: set[int] | None = None
) -> None:
    """Boxes coloured by severity level. Detections outside the zone are grey and thin."""
    s = _scale(frame)
    alerted_ids = alerted_ids or set()
    for item in items:
        d = item.detection
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        if item.in_zone:
            color = cfg.level_colors_bgr[item.severity.level]
            thickness = max(2, round(3 * s))
            label = f"{short_label(d.class_name)} {d.confidence:.2f} {item.severity.level}"
        else:
            color = cfg.outside_zone_color_bgr
            thickness = max(1, round(1 * s))
            label = f"{short_label(d.class_name)} {d.confidence:.2f}"
        if d.track_id is not None:
            label += f" #{d.track_id}"
        cv2.rectangle(frame, p1, p2, color, thickness)
        if d.track_id in alerted_ids:   # a second, outer frame marks objects that raised an alert
            cv2.rectangle(frame, (p1[0] - 4, p1[1] - 4), (p2[0] + 4, p2[1] + 4), WHITE, max(1, round(1 * s)))
        _text_box(frame, label, p1[0], p1[1] - round(24 * s), color, BLACK if item.in_zone else WHITE, 0.5 * s)
        # The bottom-centre point is what is tested against the zone.
        cv2.circle(frame, (int((d.x1 + d.x2) / 2), int(d.y2)), max(2, round(4 * s)), color, -1)


def draw_banner(frame: np.ndarray, alert: Alert | None, cfg: DisplayConfig) -> None:
    if alert is None:
        return
    s = _scale(frame)
    h, w = frame.shape[:2]
    text = f"HAZARD AHEAD: {short_label(alert.class_name).upper()} ({alert.level})"
    scale = 1.0 * s
    thickness = max(2, round(2 * s))
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    bar_h = th + baseline + round(24 * s)
    color = cfg.level_colors_bgr.get(alert.level, (0, 0, 255))
    cv2.rectangle(frame, (0, 0), (w, bar_h), color, -1)
    cv2.putText(frame, text, ((w - tw) // 2, round(12 * s) + th), FONT, scale, WHITE, thickness, cv2.LINE_AA)


def draw_status(frame: np.ndarray, lines: list[str]) -> None:
    """Small status lines in the bottom-left corner (FPS, position, counts)."""
    s = _scale(frame)
    h = frame.shape[0]
    line_h = round(26 * s)
    y = h - line_h * len(lines) - round(8 * s)
    for i, line in enumerate(lines):
        _text_box(frame, line, round(8 * s), y + i * line_h, (30, 30, 30), WHITE, 0.5 * s)


def draw_overlay(
    frame: np.ndarray,
    zone: HazardZone,
    items: list[ScoredDetection],
    cfg: DisplayConfig,
    banner: Alert | None = None,
    status_lines: list[str] | None = None,
    alerted_ids: set[int] | None = None,
) -> np.ndarray:
    """Draw everything for one frame of the alert app. Returns the same frame."""
    draw_zone(frame, zone, cfg)
    draw_scored_detections(frame, items, cfg, alerted_ids)
    draw_banner(frame, banner, cfg)
    if status_lines:
        draw_status(frame, status_lines)
    return frame


def open_video_writer(path, fps: float, width: int, height: int, codecs: tuple[str, ...]) -> tuple[cv2.VideoWriter, str]:
    """Open a video file for writing, trying each codec in turn. Returns (writer, codec used)."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import platform

    size = (int(width), int(height))
    for codec in codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        # On Windows, H.264 is written by Windows itself (Media Foundation).
        # Asking for that directly avoids a harmless but alarming error message
        # from OpenCV's other video library, which has no H.264 encoder.
        if platform.system() == "Windows" and codec.lower() in ("avc1", "h264"):
            writer = cv2.VideoWriter(str(path), cv2.CAP_MSMF, fourcc, float(fps), size)
        else:
            writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Could not open {path} for writing with any of the codecs {codecs}.")
