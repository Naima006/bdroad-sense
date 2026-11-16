"""Alert rule and alert sound.

Rule (PROJECT_CONTEXT section 6.3):
  fire when a tracked object stays inside the hazard zone for at least
  `persistence` consecutive detections at or above the alert confidence, and it
  is either an always-alert class (Pothole) or has an alerting severity level (HIGH).
  One alert per track ID. The sound has its own cooldown so that several
  hazards close together do not produce a burst of beeps.

AlertManager is pure logic: it is given the time as a number, so it behaves the
same in tests, on a recorded video and on a live camera.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from .config import AlertsConfig


@dataclass(frozen=True)
class AlertCandidate:
    """What the alert rule needs to know about one detection."""

    track_id: int | None
    class_name: str
    confidence: float
    in_zone: bool
    level: str


@dataclass(frozen=True)
class Alert:
    track_id: int
    class_name: str
    level: str
    confidence: float
    time_s: float
    play_sound: bool


class AlertManager:
    def __init__(self, cfg: AlertsConfig):
        self.cfg = cfg
        self._streak: dict[int, int] = {}   # track id -> consecutive qualifying detections
        self._alerted: set[int] = set()     # track ids that already produced an alert
        self._last_sound_s: float | None = None
        self._last_alert: Alert | None = None

    def reset(self) -> None:
        self._streak.clear()
        self._alerted.clear()
        self._last_sound_s = None
        self._last_alert = None

    def _is_alerting(self, class_name: str, level: str) -> bool:
        return class_name in self.cfg.always_alert_classes or level in self.cfg.alert_levels

    def update(self, candidates: list[AlertCandidate], time_s: float) -> list[Alert]:
        """Feed the detections of ONE detector run. Returns the alerts that fire now."""
        alerts: list[Alert] = []
        new_streak: dict[int, int] = {}
        for c in candidates:
            if c.track_id is None:
                continue  # without a track ID we cannot tell that it is the same object
            qualifies = c.in_zone and c.confidence >= self.cfg.min_confidence
            if not qualifies:
                continue  # streak is broken: the track is simply not carried over
            # Several boxes can never share a track ID in one frame, but be safe.
            streak = max(new_streak.get(c.track_id, 0), self._streak.get(c.track_id, 0) + 1)
            new_streak[c.track_id] = streak
            if (
                streak >= self.cfg.persistence
                and c.track_id not in self._alerted
                and self._is_alerting(c.class_name, c.level)
            ):
                play = self._last_sound_s is None or (time_s - self._last_sound_s) >= self.cfg.sound_cooldown_s
                if play:
                    self._last_sound_s = time_s
                alert = Alert(
                    track_id=c.track_id,
                    class_name=c.class_name,
                    level=c.level,
                    confidence=c.confidence,
                    time_s=time_s,
                    play_sound=play,
                )
                self._alerted.add(c.track_id)
                self._last_alert = alert
                alerts.append(alert)
        # Tracks missing from this run (or not qualifying) lose their streak.
        self._streak = new_streak
        return alerts

    def banner(self, time_s: float) -> Alert | None:
        """The alert to show on screen right now, or None."""
        a = self._last_alert
        if a is not None and 0.0 <= (time_s - a.time_s) < self.cfg.banner_seconds:
            return a
        return None

    @property
    def alert_count(self) -> int:
        return len(self._alerted)


class BeepPlayer:
    """Plays a short beep without blocking the video loop (pygame mixer).

    If the computer has no working sound device, a warning is printed once and
    the app carries on silently.
    """

    def __init__(self, cfg: AlertsConfig, enabled: bool | None = None):
        self.enabled = cfg.sound_enabled if enabled is None else enabled
        self._sound = None
        if not self.enabled:
            return
        try:
            import os

            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import numpy as np
            import pygame

            sample_rate = 44100
            pygame.mixer.init(frequency=sample_rate, size=-16, channels=1)
            n = int(sample_rate * cfg.beep_duration_s)
            t = np.arange(n) / sample_rate
            wave = np.sin(2 * np.pi * cfg.beep_frequency_hz * t)
            fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)  # 10 ms fade in/out, avoids clicks
            samples = (wave * fade * 0.6 * 32767).astype(np.int16)
            self._sound = pygame.mixer.Sound(buffer=samples.tobytes())
        except Exception as exc:  # no audio device, pygame missing, ...
            warnings.warn(f"Alert sound disabled: {exc}")
            self.enabled = False

    def play(self) -> None:
        if self.enabled and self._sound is not None:
            try:
                self._sound.play()
            except Exception:
                pass

    def close(self) -> None:
        if self._sound is not None:
            try:
                import pygame

                pygame.mixer.quit()
            except Exception:
                pass
            self._sound = None
