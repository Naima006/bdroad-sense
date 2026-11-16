"""Export the weights to a format that runs faster on a CPU (OpenVINO or ONNX).

Why: the demo laptop has no NVIDIA GPU. PyTorch on a CPU is slow; the same
network converted to OpenVINO or ONNX usually runs faster. The detections may
differ very slightly from the .pt file because of the conversion.

    python scripts/export_model.py --format openvino
    python scripts/export_model.py --format onnx
    python scripts/export_model.py --format openvino --weights weights/yolo11s_v2_seed0.pt

The exported model is written next to the weights file, for example
weights/best_openvino_model/ or weights/best.onnx. To use it, set paths.weights
in configs/default.yaml to that path (or pass --weights to the alert app).
The export is "dynamic", so model.imgsz can still be changed afterwards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from bdroad.config import ConfigError, load_config
from bdroad.detector import ClassOrderError, Detector, WeightsNotFoundError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=["openvino", "onnx"], default="openvino")
    parser.add_argument("--weights", type=Path, default=None, help=".pt file to export (default: paths.weights)")
    parser.add_argument("--imgsz", type=int, default=None, help="image size used while exporting (default: model.imgsz)")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        cfg = cfg.with_overrides(paths={"weights": args.weights.resolve() if args.weights else None},
                                 model={"imgsz": args.imgsz})
        if cfg.paths.weights.suffix.lower() != ".pt":
            raise ConfigError(f"Only .pt files can be exported, not {cfg.paths.weights.name}")
        source = Detector(cfg)                      # registers CoordAtt and checks the class order first
    except (ConfigError, ClassOrderError, WeightsNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Exporting {source.model_name} to {args.format} (image size {cfg.model.imgsz}, dynamic input)...")
    exported = Path(source.model.export(format=args.format, imgsz=cfg.model.imgsz, dynamic=True, half=False))
    print(f"Exported: {exported}")

    # Check the exported model the same way the alert app will load it.
    check_cfg = cfg.with_overrides(paths={"weights": exported.resolve()})
    try:
        exported_detector = Detector(check_cfg)
    except ClassOrderError as exc:
        print(f"ERROR: the exported model failed the class check:\n{exc}", file=sys.stderr)
        return 1
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    exported_detector.detect(frame)
    print("Class order of the exported model: OK")
    print(f"Classes: {exported_detector.names}")
    print()
    print("To use it, set in configs/default.yaml:")
    try:
        shown = exported.resolve().relative_to(cfg.source_file.resolve().parents[1]).as_posix()
    except ValueError:
        shown = str(exported.resolve())
    print(f"  paths:\n    weights: {shown}")
    print("Then measure the speed:  python scripts/benchmark_fps.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
