"""Detector wrapper tests.

The tests marked `weights` load the real file in weights/ and run it on
GENERATED frames. They only check that loading and running work. They are not
an accuracy test: a drawn video says nothing about how well the model detects
real road damage.
"""

from __future__ import annotations

import numpy as np
import pytest

from bdroad.config import load_config
from bdroad.detector import (
    ClassOrderError,
    Detection,
    Detector,
    WeightsNotFoundError,
    check_class_names,
    weights_fingerprint,
)

OURS = ("D00_Longitudinal_Crack", "D20_Alligator_Crack", "D40_Pothole", "Other_Surface_Damage")
needs_weights = pytest.mark.skipif(
    not load_config().paths.weights.exists(), reason="no weights file at paths.weights"
)


# -------------------------------------------------------------------- class checking


def test_correct_class_order_is_accepted():
    names = check_class_names(dict(enumerate(OURS)), OURS)
    assert names[2] == "D40_Pothole"
    assert check_class_names(list(OURS), OURS) == names


def test_swapped_classes_are_rejected_with_both_lists_shown():
    swapped = {0: OURS[0], 1: OURS[2], 2: OURS[1], 3: OURS[3]}
    with pytest.raises(ClassOrderError) as err:
        check_class_names(swapped, OURS)
    text = str(err.value)
    assert "Expected" in text and "Found" in text
    assert "1: D40_Pothole" in text and "2: D40_Pothole" in text


def test_stage1_five_class_model_is_rejected():
    rdd = {0: "D00", 1: "D10", 2: "D20", 3: "other corruption", 4: "D40"}
    with pytest.raises(ClassOrderError, match="Stage-1"):
        check_class_names(rdd, OURS)


def test_missing_class_is_rejected():
    with pytest.raises(ClassOrderError):
        check_class_names(dict(enumerate(OURS[:3])), OURS)


def test_missing_weights_file_gives_clear_error(cfg, tmp_path):
    bad = cfg.with_overrides(paths={"weights": tmp_path / "nothing.pt"})
    with pytest.raises(WeightsNotFoundError, match="paths.weights"):
        Detector(bad)


def test_fingerprint_changes_with_content(tmp_path):
    a = tmp_path / "a.pt"
    a.write_bytes(b"one")
    first = weights_fingerprint(a)
    a.write_bytes(b"two")
    assert weights_fingerprint(a) != first
    assert len(first) == 64


# ----------------------------------------------------------- Coordinate Attention


def test_coordatt_keeps_shape_and_is_registered():
    import torch
    from ultralytics.nn import modules, tasks

    from bdroad.custom_modules import CoordAtt, register_custom_modules

    register_custom_modules()
    assert tasks.CoordAtt is CoordAtt and modules.CoordAtt is CoordAtt
    assert hasattr(tasks, "h_swish") and hasattr(tasks, "h_sigmoid")
    for channels in (64, 128):
        layer = CoordAtt(channels).eval()
        x = torch.rand(1, channels, 20, 24)
        assert layer(x).shape == x.shape


def test_weights_containing_coordatt_can_be_loaded(tmp_path):
    """A checkpoint that refers to CoordAtt by the names used on Kaggle
    ('__main__.CoordAtt' and 'ultralytics.nn.modules.CoordAtt') must open after
    registration. This imitates how the YOLO11s-P2-CA weights were saved. It is
    a small stand-in network, not the real P2-CA model."""
    import pickle
    import sys

    import torch

    from bdroad.custom_modules import CoordAtt, h_sigmoid, h_swish, register_custom_modules

    register_custom_modules()
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 64, 1), CoordAtt(64))
    path = tmp_path / "with_coordatt.pt"
    for saved_as in ("__main__", "ultralytics.nn.modules", "ultralytics.nn.tasks"):
        originals = {cls: cls.__module__ for cls in (CoordAtt, h_sigmoid, h_swish)}
        try:
            for cls in originals:
                cls.__module__ = saved_as          # pretend the class was defined there
            torch.save({"model": net}, path, pickle_module=pickle)
        finally:
            for cls, module in originals.items():
                cls.__module__ = module
        assert hasattr(sys.modules[saved_as], "CoordAtt")
        loaded = torch.load(path, weights_only=False)["model"]
        assert isinstance(loaded[1], CoordAtt)
        assert loaded(torch.rand(1, 3, 16, 16)).shape == (1, 64, 16, 16)


# ------------------------------------------------------------- the real weights file


@pytest.fixture(scope="module")
def real_detector():
    return Detector(load_config())


@needs_weights
@pytest.mark.weights
def test_real_weights_load_and_pass_the_class_check(real_detector):
    assert tuple(real_detector.names[i] for i in range(4)) == OURS
    assert len(real_detector.weights_sha256) == 64
    assert real_detector.model_name


@needs_weights
@pytest.mark.weights
def test_real_model_runs_on_generated_frames(real_detector):
    from bdroad.synthetic import SyntheticDrive

    drive = SyntheticDrive(width=640, height=360, duration_s=1.0, fps=5)
    real_detector.reset_tracker()
    for i in range(drive.n_frames):
        detections = real_detector.track(drive.render_frame(i))
        assert isinstance(detections, list)
        for d in detections:   # whatever it finds must be well-formed
            assert isinstance(d, Detection)
            assert d.class_name in OURS
            assert 0.0 <= d.confidence <= 1.0
            assert d.x2 >= d.x1 and d.y2 >= d.y1
    assert "inference" in real_detector.last_speed_ms
    plain = real_detector.detect(np.zeros((360, 640, 3), dtype=np.uint8))
    assert all(d.track_id is None for d in plain)


@needs_weights
@pytest.mark.weights
def test_wrong_expected_classes_stop_the_real_model(cfg):
    import dataclasses

    wrong = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, expected_classes=OURS[::-1]))
    with pytest.raises(ClassOrderError):
        Detector(wrong)
