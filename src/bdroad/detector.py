"""Detector wrapper: loads the weights, checks the classes, returns plain detections.

The rest of the system never touches Ultralytics directly. It only sees a list
of `Detection` objects. That keeps the model "plug and play": any weights file
with our four classes works (YOLOv8s, YOLO11s, YOLO11s-P2, YOLO11s-P2-CA,
YOLO26s, or an exported OpenVINO / ONNX version), chosen by `paths.weights` in
the config.

Class names are always read from the weights file itself (`model.names`). The
list in the config is only used to CHECK them; if the order differs the program
stops, because a wrong order would silently turn potholes into something else.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import Config


class ClassOrderError(RuntimeError):
    """The classes in the weights file are not the ones this project expects."""


class WeightsNotFoundError(FileNotFoundError):
    pass


@dataclass(frozen=True)
class Detection:
    track_id: int | None     # stable ID from the tracker; None if the tracker gave none
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


class DetectorLike(Protocol):
    """What the pipeline needs from a detector. The real Detector and the
    scripted test detector both provide it."""

    names: dict[int, str]
    model_name: str
    weights_sha256: str
    last_speed_ms: dict[str, float]

    def track(self, frame: np.ndarray) -> list[Detection]: ...
    def reset_tracker(self) -> None: ...


def check_class_names(names: dict[int, str] | list[str], expected: tuple[str, ...]) -> dict[int, str]:
    """Return the names as {id: name} after checking them against the expected order."""
    found = dict(enumerate(names)) if isinstance(names, (list, tuple)) else {int(k): str(v) for k, v in names.items()}
    found_list = [found[k] for k in sorted(found)]
    if sorted(found) != list(range(len(found))) or tuple(found_list) != tuple(expected):
        lines = [
            "The classes inside the weights file do not match this project.",
            "",
            "  Expected (model.expected_classes in the config):",
            *[f"    {i}: {n}" for i, n in enumerate(expected)],
            "  Found in the weights file:",
            *[f"    {k}: {found[k]}" for k in sorted(found)],
            "",
            "This usually means the file is a Stage-1 (RDD-2022, 5 classes) model or was",
            "trained with a different class order. Use Stage-2 Sylhet weights. Nothing was run.",
        ]
        raise ClassOrderError("\n".join(lines))
    return found


def weights_fingerprint(path: Path) -> str:
    """SHA-256 of a weights file. For an exported model folder (OpenVINO), the
    hash covers every file in it. Stored in each session so results can be
    traced to the exact model."""
    digest = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        if path.is_dir():
            digest.update(f.relative_to(path).as_posix().encode("utf-8"))
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


class Detector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        weights = cfg.paths.weights
        if not weights.exists():
            raise WeightsNotFoundError(
                f"Weights not found: {weights}\n"
                f"Put the model file there, or change paths.weights in {cfg.source_file.name}."
            )

        # Must happen before any weights are opened (YOLO11s-P2-CA needs it).
        # Imported here, not at the top, so that light code (tests, dashboard
        # pages) can use Detection without loading PyTorch.
        from .custom_modules import register_custom_modules

        register_custom_modules()
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.names = check_class_names(self.model.names, cfg.model.expected_classes)
        self.weights_path = weights
        self.weights_sha256 = weights_fingerprint(weights)
        self.model_name = self._describe_model()
        self.last_speed_ms: dict[str, float] = {}

        device = cfg.model.device
        self._predict_args = dict(
            imgsz=cfg.model.imgsz,
            conf=cfg.model.conf,
            iou=cfg.model.iou,
            device=device,
            verbose=False,
        )
        if cfg.model.half and str(device).lower() != "cpu":
            self._predict_args["half"] = True   # half precision only exists on a GPU
        self._tracker_yaml = str(cfg.paths.tracker)
        if not cfg.paths.tracker.is_file():
            raise FileNotFoundError(f"Tracker settings not found: {cfg.paths.tracker}")

    def _describe_model(self) -> str:
        """A readable name such as 'yolo11s (best.pt)' for the session record."""
        arch = None
        inner = getattr(self.model, "model", None)
        yaml_info = getattr(inner, "yaml", None)
        if isinstance(yaml_info, dict) and yaml_info.get("yaml_file"):
            arch = Path(str(yaml_info["yaml_file"])).stem
        file_name = self.weights_path.name
        return f"{arch} ({file_name})" if arch else file_name

    # ---- inference ----------------------------------------------------------------

    def _to_detections(self, result) -> list[Detection]:
        self.last_speed_ms = dict(getattr(result, "speed", {}) or {})
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
        out = []
        for i in range(len(xyxy)):
            class_id = int(cls[i])
            out.append(
                Detection(
                    track_id=int(ids[i]) if ids is not None else None,
                    class_id=class_id,
                    class_name=self.names[class_id],
                    confidence=float(conf[i]),
                    x1=float(xyxy[i, 0]),
                    y1=float(xyxy[i, 1]),
                    x2=float(xyxy[i, 2]),
                    y2=float(xyxy[i, 3]),
                )
            )
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect on one frame without tracking (track_id is None)."""
        results = self.model.predict(frame, **self._predict_args)
        return self._to_detections(results[0])

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Detect and track on the next frame of a video. Call once per frame, in order."""
        results = self.model.track(frame, persist=True, tracker=self._tracker_yaml, **self._predict_args)
        return self._to_detections(results[0])

    def reset_tracker(self) -> None:
        """Forget all tracks. Call this before starting a new video."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()

    def warmup(self, width: int = 640, height: int = 360) -> None:
        """Run twice on a blank frame so the first real frame is not slow.

        The first call of a model takes seconds (memory is set up, the tracker is
        created). Doing it here keeps that one-off cost out of the alert timing
        and out of the speed measurements.
        """
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        self.track(blank)
        self.track(blank)
        self.reset_tracker()
