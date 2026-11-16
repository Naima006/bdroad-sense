"""The dashcam pipeline: frames -> detector + tracker -> zone -> severity -> alerts.

Three parts:
- FrameReader    reads a video file or a camera, in "offline" or "realtime" mode;
- AlertPipeline  turns one frame into scored detections and alerts (pure logic
                 around the detector, no window, no files);
- run_video      the loop that connects reader, pipeline, sound, overlay window,
                 annotated video file and an optional recorder (database logging).

Modes:
- offline   every frame of a file is processed, however long that takes. Results
            are complete and repeatable. Use it for surveys and tests.
- realtime  frames arrive at the video's own speed, as from a live camera. A
            reader thread always keeps only the NEWEST frame, so slow inference
            skips frames instead of falling behind. Use it for live cameras and
            for showing real-time behaviour on a recorded video.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

from .alerts import Alert, AlertCandidate, AlertManager, BeepPlayer
from .config import Config
from .detector import DetectorLike
from .render import draw_overlay, open_video_writer
from .roi import HazardZone
from .severity import ScoredDetection, score_detections


class VideoSourceError(RuntimeError):
    pass


# ----------------------------------------------------------------------- frame reader


class FrameReader:
    """Yields (frame_index, video_time_s, frame) from a video file or a camera."""

    def __init__(self, source: str | int | Path, realtime: bool = False):
        self.is_camera = isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit())
        if self.is_camera:
            index = int(source)
            self.cap = cv2.VideoCapture(index)
            self.source_name = f"camera {index}"
            realtime = True   # a camera is always live
        else:
            path = Path(source)
            if not path.is_file():
                raise VideoSourceError(f"Video file not found: {path}")
            self.cap = cv2.VideoCapture(str(path))
            self.source_name = path.name
        if not self.cap.isOpened():
            raise VideoSourceError(f"Cannot open video source: {self.source_name}")

        self.realtime = realtime
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 1e-3 else 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count: int | None = count if (count > 0 and not self.is_camera) else None
        if self.width <= 0 or self.height <= 0:
            ok, frame = self.cap.read()
            if not ok:
                raise VideoSourceError(f"No frames could be read from {self.source_name}")
            self.height, self.width = frame.shape[:2]
            if not self.is_camera:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.frames_read = 0          # frames taken from the source
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Condition()
        self._latest: tuple[int, float, np.ndarray] | None = None
        self._finished = False

    # ---- offline: one frame after another -----------------------------------------

    def _iter_offline(self) -> Iterator[tuple[int, float, np.ndarray]]:
        index = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                break
            self.frames_read += 1
            yield index, index / self.fps, frame
            index += 1

    # ---- realtime: a thread keeps the newest frame --------------------------------

    def _reader_loop(self) -> None:
        index = 0
        started = time.perf_counter()
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                break
            self.frames_read += 1
            if self.is_camera:
                video_time = time.perf_counter() - started
            else:
                video_time = index / self.fps
                # Pace a file at its own frame rate, like a live camera would deliver it.
                wait = started + video_time - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            with self._lock:
                self._latest = (index, video_time, frame)
                self._lock.notify()
            index += 1
        with self._lock:
            self._finished = True
            self._lock.notify()

    def _iter_realtime(self) -> Iterator[tuple[int, float, np.ndarray]]:
        self._thread = threading.Thread(target=self._reader_loop, name="frame-reader", daemon=True)
        self._thread.start()
        while True:
            with self._lock:
                while self._latest is None and not self._finished:
                    self._lock.wait(timeout=0.5)
                    if self._stop.is_set():
                        return
                if self._latest is None:
                    return          # source ended and the last frame was already handed out
                item, self._latest = self._latest, None
            yield item

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        return self._iter_realtime() if self.realtime else self._iter_offline()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.cap.release()


# ---------------------------------------------------------------------- alert pipeline


@dataclass
class FrameResult:
    frame_index: int
    video_time_s: float
    items: list[ScoredDetection]     # detections with zone test and severity
    alerts: list[Alert]              # alerts that fire on this frame
    fresh: bool                      # True when the detector ran on this frame (False: boxes are held over)
    timings_ms: dict[str, float] = field(default_factory=dict)


class AlertPipeline:
    """Detector -> zone -> severity -> alert rule, for one video."""

    def __init__(self, cfg: Config, detector: DetectorLike, frame_width: int, frame_height: int):
        self.cfg = cfg
        self.detector = detector
        self.zone = HazardZone.from_fractions(cfg.zone.polygon, frame_width, frame_height)
        self.alert_manager = AlertManager(cfg.alerts)
        self.alerted_ids: set[int] = set()
        self._processed = 0
        self._held: list[ScoredDetection] = []

    def process(self, frame: np.ndarray, frame_index: int, video_time_s: float) -> FrameResult:
        run_detector = self._processed % self.cfg.model.detect_every == 0
        self._processed += 1
        if not run_detector:
            # Skipped frame: keep showing the last boxes. Nothing new is counted or logged.
            return FrameResult(frame_index, video_time_s, self._held, [], fresh=False)

        t0 = time.perf_counter()
        if hasattr(self.detector, "frame_index"):       # scripted test detector only
            self.detector.frame_index = frame_index
        detections = self.detector.track(frame)
        t1 = time.perf_counter()
        items = score_detections(detections, self.zone, self.cfg.severity)
        alerts = self.alert_manager.update(
            [
                AlertCandidate(
                    track_id=i.detection.track_id,
                    class_name=i.detection.class_name,
                    confidence=i.detection.confidence,
                    in_zone=i.in_zone,
                    level=i.severity.level,
                )
                for i in items
            ],
            video_time_s,
        )
        t2 = time.perf_counter()
        self.alerted_ids.update(a.track_id for a in alerts)
        self._held = items

        detect_total = (t1 - t0) * 1000
        model_ms = sum((self.detector.last_speed_ms or {}).values())
        timings = {
            "inference": model_ms if model_ms > 0 else detect_total,   # preprocess + network + box filtering
            "tracking": max(0.0, detect_total - model_ms) if model_ms > 0 else 0.0,
            "logic": (t2 - t1) * 1000,                                 # zone, severity, alert rule
        }
        return FrameResult(frame_index, video_time_s, items, alerts, fresh=True, timings_ms=timings)


# --------------------------------------------------------------------------- the loop


class Recorder(Protocol):
    """Something that stores results (the database logger added in step 3)."""

    def on_frame(self, result: FrameResult, frame: np.ndarray) -> None: ...
    def status_line(self) -> str | None: ...


@dataclass
class RunSummary:
    source: str
    mode: str
    frame_width: int
    frame_height: int
    source_fps: float
    frames_in_source: int | None
    frames_processed: int = 0
    detector_runs: int = 0
    alerts: list[Alert] = field(default_factory=list)
    wall_time_s: float = 0.0
    last_video_time_s: float = 0.0
    stopped_by_user: bool = False
    stage_ms_total: dict[str, float] = field(default_factory=dict)
    annotated_video: Path | None = None
    video_codec: str | None = None

    @property
    def fps(self) -> float:
        """End-to-end processed frames per second (wall clock)."""
        return self.frames_processed / self.wall_time_s if self.wall_time_s > 0 else 0.0

    def stage_ms_mean(self) -> dict[str, float]:
        """Average milliseconds per processed frame, by stage."""
        n = max(1, self.frames_processed)
        return {k: v / n for k, v in self.stage_ms_total.items()}


def run_video(
    cfg: Config,
    source: str | int | Path,
    detector: DetectorLike,
    *,
    mode: str = "offline",
    display: bool = False,
    save_video: str | Path | None = None,
    sound: bool | None = None,
    recorder: Recorder | None = None,
    max_frames: int | None = None,
    progress_every: int = 0,
) -> RunSummary:
    """Run the alert pipeline over a video file or camera.

    display     show the live window (press q or Esc to stop)
    save_video  write the frames with the overlay to this file
    sound       play the alert beep (default: alerts.sound_enabled, and only with display)
    recorder    receives every result before anything is drawn on the frame
    """
    if mode not in ("offline", "realtime"):
        raise ValueError("mode must be 'offline' or 'realtime'")
    reader = FrameReader(source, realtime=(mode == "realtime"))
    mode = "realtime" if reader.realtime else "offline"
    pipeline = AlertPipeline(cfg, detector, reader.width, reader.height)
    if hasattr(detector, "warmup"):
        detector.warmup(reader.width, reader.height)   # one-off start-up cost, kept out of the timings
    detector.reset_tracker()
    play_sound = (cfg.alerts.sound_enabled and display) if sound is None else sound
    beeper = BeepPlayer(cfg.alerts, enabled=play_sound)

    summary = RunSummary(
        source=reader.source_name, mode=mode, frame_width=reader.width, frame_height=reader.height,
        source_fps=reader.fps, frames_in_source=reader.frame_count,
    )
    stages = {k: 0.0 for k in ("read", "inference", "tracking", "logic", "record", "draw", "write", "show")}
    writer = None
    last_written_index = -1
    if save_video is not None:
        writer, summary.video_codec = open_video_writer(save_video, reader.fps, reader.width, reader.height, cfg.logging.video_codecs)
        summary.annotated_video = Path(save_video)
    if display:
        cv2.namedWindow(cfg.display.window_name, cv2.WINDOW_NORMAL)

    recent = deque(maxlen=30)     # wall-clock times of the last frames, for the on-screen FPS
    started = time.perf_counter()
    t_prev = started
    try:
        for frame_index, video_time_s, frame in reader:
            t_read = time.perf_counter()
            stages["read"] += (t_read - t_prev) * 1000

            result = pipeline.process(frame, frame_index, video_time_s)
            for key in ("inference", "tracking", "logic"):
                stages[key] += result.timings_ms.get(key, 0.0)
            summary.detector_runs += int(result.fresh)
            summary.alerts.extend(result.alerts)

            t_rec = time.perf_counter()
            if recorder is not None:
                recorder.on_frame(result, frame)
            stages["record"] += (time.perf_counter() - t_rec) * 1000

            if any(a.play_sound for a in result.alerts):
                beeper.play()

            if display or writer is not None:
                t_draw = time.perf_counter()
                recent.append(t_draw)
                live_fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.0
                lines = [f"{live_fps:4.1f} FPS | frame {frame_index} | alerts {len(summary.alerts)} | {mode}"]
                extra = recorder.status_line() if recorder is not None else None
                if extra:
                    lines.append(extra)
                draw_overlay(
                    frame, pipeline.zone, result.items, cfg.display,
                    banner=pipeline.alert_manager.banner(video_time_s),
                    status_lines=lines, alerted_ids=pipeline.alerted_ids,
                )
                t_write = time.perf_counter()
                stages["draw"] += (t_write - t_draw) * 1000
                if writer is not None:
                    # In realtime mode some source frames are skipped. The frame is
                    # repeated to fill those gaps, so the saved video plays at true speed.
                    repeats = max(1, min(frame_index - last_written_index, int(reader.fps * 2)))
                    for _ in range(repeats):
                        writer.write(frame)
                    last_written_index = frame_index
                t_show = time.perf_counter()
                stages["write"] += (t_show - t_write) * 1000
                if display:
                    cv2.imshow(cfg.display.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        summary.stopped_by_user = True
                    stages["show"] += (time.perf_counter() - t_show) * 1000

            summary.frames_processed += 1
            summary.last_video_time_s = video_time_s
            if progress_every and summary.frames_processed % progress_every == 0:
                total = f"/{reader.frame_count}" if reader.frame_count else ""
                elapsed = time.perf_counter() - started
                print(f"  frame {frame_index}{total}  {summary.frames_processed / elapsed:.1f} FPS  alerts {len(summary.alerts)}")
            if summary.stopped_by_user or (max_frames and summary.frames_processed >= max_frames):
                break
            t_prev = time.perf_counter()
    finally:
        summary.wall_time_s = time.perf_counter() - started
        summary.stage_ms_total = stages
        reader.close()
        if writer is not None:
            writer.release()
        if display:
            try:
                cv2.destroyWindow(cfg.display.window_name)
            except cv2.error:
                pass
        beeper.close()
    return summary
