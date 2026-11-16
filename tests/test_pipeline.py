"""Pipeline tests on a generated video with the scripted stand-in detector.

These check the software path: reading frames, zone test, severity, alert rule,
frame skipping, video writing. They are not a detection-accuracy test.
"""

from __future__ import annotations

import cv2
import pytest

from bdroad.pipeline import AlertPipeline, FrameReader, VideoSourceError, run_video
from bdroad.synthetic import ScriptedDetector, SyntheticDrive


@pytest.fixture(scope="module")
def drive() -> SyntheticDrive:
    return SyntheticDrive(width=320, height=180, fps=10.0)   # 24 s, 240 frames


@pytest.fixture(scope="module")
def video(drive, tmp_path_factory):
    return drive.write_video(tmp_path_factory.mktemp("video") / "drive.mp4")


def test_offline_reader_yields_every_frame_in_order(video, drive):
    reader = FrameReader(video)
    assert (reader.width, reader.height) == (320, 180)
    assert reader.fps == pytest.approx(10.0)
    assert reader.frame_count == drive.n_frames
    seen = [(i, t) for i, t, _ in reader]
    reader.close()
    assert [i for i, _ in seen] == list(range(drive.n_frames))
    assert seen[25][1] == pytest.approx(2.5)


def test_missing_video_gives_clear_error(tmp_path):
    with pytest.raises(VideoSourceError, match="not found"):
        FrameReader(tmp_path / "none.mp4")


def test_unreadable_video_gives_clear_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoSourceError):
        FrameReader(bad)


def test_alerts_fire_once_for_each_pothole_in_the_path(cfg, video, drive):
    summary = run_video(cfg, video, ScriptedDetector(drive), mode="offline")
    assert summary.frames_processed == drive.n_frames
    assert summary.detector_runs == drive.n_frames
    # Hazards 1 and 3 are potholes in the path. 4 is on the roadside, 6 is too
    # weak, 2 / 5 / 7 are other classes below HIGH.
    assert [(a.track_id, a.class_name) for a in summary.alerts] == [(1, "D40_Pothole"), (3, "D40_Pothole")]
    assert summary.fps > 0
    assert set(summary.stage_ms_total) >= {"read", "inference", "tracking", "logic", "draw"}


def test_alert_needs_three_consecutive_in_zone_detections(cfg, drive):
    """The first alert must come on the third frame on which hazard 1 is inside the zone."""
    detector = ScriptedDetector(drive)
    pipeline = AlertPipeline(cfg, detector, drive.width, drive.height)
    in_zone_frames, alert_frame = [], None
    for i in range(drive.n_frames):
        result = pipeline.process(None, i, i / drive.fps)
        if any(it.in_zone and it.detection.track_id == 1 and it.detection.confidence >= cfg.alerts.min_confidence
               for it in result.items):
            in_zone_frames.append(i)
        if alert_frame is None and any(a.track_id == 1 for a in result.alerts):
            alert_frame = i
    assert len(in_zone_frames) >= 3
    assert alert_frame == in_zone_frames[2]


def test_detect_every_second_frame_halves_detector_runs(cfg, video, drive):
    cfg2 = cfg.with_overrides(model={"detect_every": 2})
    detector = ScriptedDetector(drive)
    summary = run_video(cfg2, video, detector, mode="offline")
    assert summary.frames_processed == drive.n_frames
    assert summary.detector_runs == drive.n_frames // 2
    assert detector.calls == drive.n_frames // 2
    assert {a.track_id for a in summary.alerts} == {1, 3}     # still alerts, a little later


def test_held_frames_reuse_boxes_and_never_alert(cfg, drive):
    cfg2 = cfg.with_overrides(model={"detect_every": 3})
    pipeline = AlertPipeline(cfg2, ScriptedDetector(drive), drive.width, drive.height)
    results = [pipeline.process(None, i, i / drive.fps) for i in range(12)]
    assert [r.fresh for r in results] == [True, False, False] * 4
    assert results[1].items is results[0].items
    assert all(not r.alerts for r in results if not r.fresh)


def test_max_frames_stops_early(cfg, video, drive):
    summary = run_video(cfg, video, ScriptedDetector(drive), max_frames=15)
    assert summary.frames_processed == 15


def test_annotated_video_is_written(cfg, video, drive, tmp_path):
    out = tmp_path / "out" / "annotated.mp4"
    cfg2 = cfg.with_overrides(logging={"video_codecs": ("mp4v",)})
    summary = run_video(cfg2, video, ScriptedDetector(drive), save_video=out, max_frames=40)
    assert summary.annotated_video == out and summary.video_codec == "mp4v"
    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    assert n == 40


def test_realtime_mode_skips_frames_when_processing_is_slow(cfg, drive, tmp_path):
    """A slow 'detector' (40 ms per frame) on a 50 FPS video cannot keep up. In
    realtime mode the pipeline must skip frames and stay in step with the clock."""
    import time

    fast = SyntheticDrive(width=160, height=90, fps=50.0, duration_s=2.0)
    path = fast.write_video(tmp_path / "fast.mp4")

    class SlowDetector(ScriptedDetector):
        def track(self, frame):
            time.sleep(0.04)
            return super().track(frame)

    started = time.perf_counter()
    summary = run_video(cfg, path, SlowDetector(fast), mode="realtime")
    elapsed = time.perf_counter() - started
    assert summary.mode == "realtime"
    assert summary.frames_processed < fast.n_frames * 0.8        # frames were skipped
    assert summary.frames_processed >= 10                        # but it kept working
    assert elapsed < fast.duration_s + 1.5                       # and did not fall behind
    assert summary.last_video_time_s > fast.duration_s - 0.5     # it reached the end of the video


def test_run_video_rejects_unknown_mode(cfg, video, drive):
    with pytest.raises(ValueError):
        run_video(cfg, video, ScriptedDetector(drive), mode="fast")
