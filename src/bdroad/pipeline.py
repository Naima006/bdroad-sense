"""The dashcam pipeline: frames -> detector + tracker -> zone -> severity -> alerts -> events.

Parts:
- FrameReader      reads a video file or a camera, in "offline" or "realtime" mode;
- AlertPipeline    turns one frame into scored detections and alerts (pure logic
                   around the detector, no window, no files);
- SessionRecorder  gives every detection a time and GPS position and writes it
                   to the SQLite event store, with snapshot pictures;
- run_video        the loop that connects reader, pipeline, sound, overlay window,
                   annotated video file and the recorder;
- run_session      the one call the app and the tests use: video + GPX -> events.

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
from datetime import datetime
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

from .alerts import Alert, AlertCandidate, AlertManager, BeepPlayer
from .config import Config
from .detector import DetectorLike
from .geo import GpsTrack, Position, frame_time, to_iso_utc
from .render import draw_overlay, open_video_writer
from .roi import HazardZone
from .severity import ScoredDetection, score_detections
from .store import Store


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
    """Something that stores results. SessionRecorder below is the real one."""

    def on_frame(self, result: FrameResult, frame: np.ndarray) -> None: ...
    def status_line(self) -> str | None: ...


class SessionRecorder:
    """Writes one session to the event store: GPS position for every detection,
    one database row per detection in the hazard zone, and a snapshot picture
    for every tracked hazard.

    Time and place of a frame (PROJECT_CONTEXT section 6.5):
        frame time (UTC) = video start time + seconds into the video
        position         = interpolated from the GPX track at that time
    Frames outside the GPX time range get no position and are counted.
    """

    def __init__(
        self,
        cfg: Config,
        store: Store,
        detector: DetectorLike,
        *,
        video_path: str | None,
        mode: str,
        road_name: str | None = None,
        gps: GpsTrack | None = None,
        gpx_path: str | None = None,
        video_start_utc: datetime | None = None,
        notes: str | None = None,
        annotated_video_path: str | None = None,
    ):
        if gps is not None and video_start_utc is None:
            raise ValueError("A GPS track needs the video start time to be lined up with the video.")
        self.cfg = cfg
        self.store = store
        self.gps = gps
        self.video_start_utc = video_start_utc
        self.frames_logged = 0            # frames on which the detector ran
        self.frames_without_gps = 0
        self.rows_written = 0
        self.snapshots_written = 0
        self._last_position: Position | None = None
        self._best_conf: dict[int, float] = {}     # track id -> best confidence that has a snapshot
        self._snapshot_of: dict[int, str] = {}
        self._last_time_s = 0.0
        self.session_id = store.create_session(
            status="running",
            video_path=video_path,
            gpx_path=gpx_path,
            video_start_utc=to_iso_utc(video_start_utc) if video_start_utc else None,
            road_name=road_name,
            model_name=detector.model_name,
            weights_sha256=detector.weights_sha256,
            label_version=cfg.model.label_version,
            conf_threshold=cfg.alerts.min_confidence,
            detector_conf=cfg.model.conf,
            imgsz=cfg.model.imgsz,
            detect_every=cfg.model.detect_every,
            mode=mode,
            annotated_video_path=annotated_video_path,
            notes=notes,
        )
        # One folder per database and session, e.g. snapshots/bdroad/session_0003/
        self._snapshot_dir = cfg.paths.snapshots_dir / store.path.stem / f"session_{self.session_id:04d}"
        self._snapshot_floor = min(cfg.alerts.min_confidence, cfg.mapping.min_confidence)

    # ---- per frame ----------------------------------------------------------------

    def _save_snapshot(self, frame: np.ndarray, item: ScoredDetection) -> str | None:
        """Save a cropped picture of the hazard. One file per track, replaced
        whenever the same track is seen with a higher confidence."""
        d = item.detection
        h, w = frame.shape[:2]
        pad_x = (d.x2 - d.x1) * self.cfg.logging.snapshot_padding
        pad_y = (d.y2 - d.y1) * self.cfg.logging.snapshot_padding
        x1, y1 = int(max(0, d.x1 - pad_x)), int(max(0, d.y1 - pad_y))
        x2, y2 = int(min(w, d.x2 + pad_x)), int(min(h, d.y2 + pad_y))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self._snapshot_dir / f"track_{d.track_id:05d}.jpg"
        ok = cv2.imwrite(str(path), frame[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, self.cfg.logging.snapshot_jpeg_quality])
        if not ok:
            return None
        self.snapshots_written += 1
        # Stored relative to the snapshots folder, so the data folder can be moved.
        return path.relative_to(self.cfg.paths.snapshots_dir).as_posix()

    def on_frame(self, result: FrameResult, frame: np.ndarray) -> None:
        if not result.fresh:
            return      # held-over boxes are not new observations
        self.frames_logged += 1
        self._last_time_s = result.video_time_s

        utc_text, position = None, None
        if self.video_start_utc is not None:
            when = frame_time(self.video_start_utc, result.video_time_s)
            utc_text = to_iso_utc(when)
            if self.gps is not None:
                position = self.gps.position_at(when, self.cfg.gps.max_gap_s)
                if position is None:
                    self.frames_without_gps += 1
        self._last_position = position

        alerted_now = {a.track_id for a in result.alerts}
        rows = []
        for item in result.items:
            d = item.detection
            if not item.in_zone:
                continue        # only detections in the hazard zone are stored
            if d.track_id is None and not self.cfg.logging.store_untracked:
                continue
            snapshot = None
            if d.track_id is not None and d.confidence >= self._snapshot_floor:
                # A new picture only when the confidence has clearly risen, to avoid
                # rewriting the file on every frame.
                first = d.track_id not in self._snapshot_of
                gain = d.confidence - self._best_conf.get(d.track_id, 0.0)
                if first or gain >= self.cfg.logging.snapshot_min_gain or (
                    d.track_id in alerted_now and d.track_id not in self._snapshot_of
                ):
                    saved = self._save_snapshot(frame, item)
                    if saved:
                        self._best_conf[d.track_id] = d.confidence
                        self._snapshot_of[d.track_id] = saved
                        snapshot = saved
            rows.append(
                {
                    "session_id": self.session_id,
                    "track_id": d.track_id,
                    "frame_index": result.frame_index,
                    "video_time_s": result.video_time_s,
                    "utc_time": utc_text,
                    "latitude": position.lat if position else None,
                    "longitude": position.lon if position else None,
                    "speed_mps": position.speed_mps if position else None,
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": d.confidence,
                    "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                    "in_zone": 1,
                    "severity_score": item.severity.score,
                    "severity_level": item.severity.level,
                    "alert_fired": int(d.track_id in alerted_now),
                    "snapshot_path": snapshot,
                }
            )
        if rows:
            self.store.add_detections(rows)
            self.rows_written += len(rows)
        if self.frames_logged % self.cfg.logging.commit_every_n_frames == 0:
            self.store.commit()

    def status_line(self) -> str | None:
        if self.gps is None:
            return "GPS: no track given"
        p = self._last_position
        if p is None:
            return "GPS: no position for this frame"
        speed = f"  {p.speed_mps * 3.6:.0f} km/h" if p.speed_mps is not None else ""
        return f"GPS {p.lat:.5f}, {p.lon:.5f}{speed}"

    # ---- end of the session -------------------------------------------------------

    def finish(self, summary: RunSummary | None = None, failed: bool = False) -> dict:
        """Write the session totals. Returns them as a dict for printing."""
        import json

        distance_km, route = None, None
        if self.gps is not None and self.video_start_utc is not None:
            t0 = self.video_start_utc.timestamp()
            t1 = t0 + self._last_time_s
            distance_km = self.gps.distance_km(t0, t1)
            points = self.gps.path_between(t0, t1)
            step = max(1, len(points) // 500)        # at most about 500 points for the map
            thinned = points[::step]
            if points and thinned[-1] != points[-1]:
                thinned.append(points[-1])
            route = json.dumps([[round(lat, 6), round(lon, 6)] for lat, lon in thinned])
        if failed:
            status = "failed"       # the run ended with an error; rows logged so far are kept
        elif summary is not None and summary.stopped_by_user:
            status = "stopped"
        else:
            status = "finished"
        fields = dict(
            status=status,
            n_frames=summary.frames_processed if summary is not None else self.frames_logged,
            duration_s=self._last_time_s,
            distance_km=distance_km,
            frames_without_gps=self.frames_without_gps if self.gps is not None else None,
            route_json=route,
        )
        if summary is not None:
            fields["frame_rate"] = summary.source_fps
            fields["mode"] = summary.mode
            if summary.annotated_video is not None:
                fields["annotated_video_path"] = str(summary.annotated_video)
        self.store.update_session(self.session_id, **fields)
        self.store.commit()
        return {
            "session_id": self.session_id,
            "rows_written": self.rows_written,
            "snapshots_written": self.snapshots_written,
            "frames_logged": self.frames_logged,
            "frames_without_gps": self.frames_without_gps,
            "distance_km": distance_km,
            "status": status,
        }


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
    force_draw: bool = False,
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

            if display or writer is not None or force_draw:   # force_draw: benchmark the drawing without a window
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


def run_session(
    cfg: Config,
    source: str | int | Path,
    detector: DetectorLike,
    *,
    store: Store | None = None,
    gpx_path: str | Path | None = None,
    video_start_utc: datetime | None = None,
    road_name: str | None = None,
    notes: str | None = None,
    mode: str = "offline",
    display: bool = False,
    save_video: str | Path | None = None,
    sound: bool | None = None,
    max_frames: int | None = None,
    progress_every: int = 0,
) -> tuple[RunSummary, dict | None]:
    """Video (+ GPX) in, alerts and stored events out.

    With a `store`, the session is written to the database. With `gpx_path` and
    `video_start_utc`, every detection also gets a GPS position. For a camera
    with no start time given, the computer's clock is used.

    Returns (run summary, session totals or None when nothing was stored).
    """
    is_camera = isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit())
    if not is_camera and not Path(source).is_file():
        raise VideoSourceError(f"Video file not found: {source}")   # before a session row is created
    gps = None
    if gpx_path is not None:
        if video_start_utc is None:
            raise ValueError(
                "A GPX file was given without the video start time. Give the time of the first "
                "frame (the phone clock filmed at the start of the recording)."
            )
        gps = GpsTrack.from_gpx(gpx_path)
    if is_camera and video_start_utc is None:
        from datetime import timezone

        video_start_utc = datetime.now(timezone.utc)

    recorder = None
    if store is not None:
        recorder = SessionRecorder(
            cfg, store, detector,
            video_path=None if is_camera else str(source),
            mode=mode,
            road_name=road_name,
            gps=gps,
            gpx_path=str(gpx_path) if gpx_path is not None else None,
            video_start_utc=video_start_utc,
            notes=notes,
        )
    try:
        summary = run_video(
            cfg, source, detector, mode=mode, display=display, save_video=save_video, sound=sound,
            recorder=recorder, max_frames=max_frames, progress_every=progress_every,
        )
    except BaseException:
        if recorder is not None:      # keep what was logged, but mark the session as incomplete
            recorder.finish(None, failed=True)
        raise
    totals = recorder.finish(summary) if recorder is not None else None
    if totals is not None and store is not None:
        # Module 3: collapse this session's tracks into observations and merge them
        # into the hazards table (same class within mapping.merge_radius_m).
        from .dedup import merge_session

        totals["merge"] = merge_session(store, totals["session_id"], cfg)
    if totals is not None and gps is not None:
        totals["gps_start"] = to_iso_utc(gps.start)
        totals["gps_end"] = to_iso_utc(gps.end)
    return summary, totals
