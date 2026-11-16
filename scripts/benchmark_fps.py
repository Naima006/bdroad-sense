"""Measure end-to-end speed on THIS machine, with the time spent in each stage.

What is measured: the alert pipeline in offline mode (every frame processed as
fast as possible), with the overlay drawn. Stages:
  read       decoding the video frame
  inference  the network: resize, forward pass, box filtering (NMS)
  tracking   ByteTrack
  logic      hazard zone, severity, alert rule
  draw       drawing the overlay
The first frames (model start-up) are excluded by a warm-up.

What is NOT measured here: detection accuracy. The default input is the
generated test video; speed depends on image size and model, hardly on content.

    python scripts/benchmark_fps.py                       # all model files found, sizes 640 and 480
    python scripts/benchmark_fps.py --source data/videos/road.mp4 --frames 300
    python scripts/benchmark_fps.py --display             # also include showing the window

Results: printed, saved to data/output/benchmark_fps.csv and written to
docs/benchmark_fps.md (with the hardware named, for the thesis).
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
from datetime import datetime
from pathlib import Path

from bdroad.config import PROJECT_ROOT, load_config
from bdroad.detector import Detector
from bdroad.pipeline import run_video
from bdroad.synthetic import SyntheticDrive

STAGES = ["read", "inference", "tracking", "logic", "draw", "show"]


def os_name() -> str:
    """Windows 11 reports itself as "10"; builds from 22000 on are Windows 11."""
    release, version = platform.release(), platform.version()
    if platform.system() == "Windows":
        try:
            if int(version.split(".")[2]) >= 22000:
                release = "11"
        except (IndexError, ValueError):
            pass
    return f"{platform.system()} {release} ({version})"


def hardware() -> dict[str, str]:
    import psutil
    import torch
    import ultralytics
    from ultralytics.utils.torch_utils import get_cpu_info

    info = {
        "CPU": get_cpu_info(),
        "CPU cores (physical / logical)": f"{psutil.cpu_count(logical=False)} / {psutil.cpu_count(logical=True)}",
        "RAM": f"{psutil.virtual_memory().total / 2**30:.1f} GB",
        "NVIDIA GPU": "yes" if torch.cuda.is_available() else "no (CPU only)",
        "Operating system": os_name(),
        "Python": platform.python_version(),
        "PyTorch": torch.__version__,
        "Ultralytics": ultralytics.__version__,
    }
    try:
        import openvino

        info["OpenVINO"] = openvino.__version__
    except ImportError:
        pass
    try:
        import onnxruntime

        info["ONNX Runtime"] = onnxruntime.__version__
    except ImportError:
        pass
    battery = psutil.sensors_battery()
    if battery is not None:
        info["Power"] = "plugged in" if battery.power_plugged else "ON BATTERY (laptops are slower on battery)"
    return info


def find_models(weights: Path) -> list[tuple[str, Path]]:
    """The configured weights plus exported versions of the same file, if they exist."""
    found = [("PyTorch (.pt)" if weights.suffix == ".pt" else weights.name, weights)]
    if weights.suffix == ".pt":
        openvino_dir = weights.with_name(weights.stem + "_openvino_model")
        onnx_file = weights.with_suffix(".onnx")
        if openvino_dir.is_dir():
            found.append(("OpenVINO", openvino_dir))
        if onnx_file.is_file():
            found.append(("ONNX Runtime", onnx_file))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=None, help="video file (default: a generated 1280x720 test video)")
    parser.add_argument("--frames", type=int, default=150, help="frames measured per row (default 150)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 480], help="image sizes to test")
    parser.add_argument("--detect-every", type=int, nargs="+", default=[1, 2], help="detector on every N-th frame")
    parser.add_argument("--display", action="store_true", help="show the live window while measuring")
    parser.add_argument("--target", type=float, default=30.0, help="frames per second asked for in the proposal")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    source = args.source
    if source is None:
        source = PROJECT_ROOT / "data" / "videos" / "benchmark_input.mp4"
        if not source.is_file():
            SyntheticDrive(duration_s=12.0).write_video(source, cfg.logging.video_codecs)
    if not source.is_file():
        print(f"ERROR: video not found: {source}", file=sys.stderr)
        return 2

    hw = hardware()
    print("Hardware and software:")
    for k, v in hw.items():
        print(f"  {k}: {v}")
    models = find_models(cfg.paths.weights)
    print(f"Model files: {', '.join(f'{name} [{path.name}]' for name, path in models)}")
    print(f"Video: {source.name}, {args.frames} frames per row\n")

    rows = []
    model_name = ""
    for runtime, path in models:
        for size in args.sizes:
            run_cfg = cfg.with_overrides(paths={"weights": path}, model={"imgsz": size, "detect_every": 1},
                                         alerts={"sound_enabled": False})
            detector = Detector(run_cfg)
            model_name = model_name or detector.model_name
            for every in args.detect_every:
                step_cfg = run_cfg.with_overrides(model={"detect_every": every})
                summary = run_video(step_cfg, source, detector, mode="offline", display=args.display, sound=False,
                                    max_frames=args.frames, force_draw=True)
                ms = summary.stage_ms_mean()
                row = {
                    "runtime": runtime,
                    "imgsz": size,
                    "detect_every": every,
                    "frames": summary.frames_processed,
                    "fps": summary.fps,
                    "detector_runs_per_s": summary.detector_runs / summary.wall_time_s,
                    "ms_per_frame": 1000.0 / summary.fps if summary.fps else float("nan"),
                    **{f"{s}_ms": ms.get(s, 0.0) for s in STAGES},
                    "source": f"{summary.frame_width}x{summary.frame_height}",
                }
                rows.append(row)
                print(f"  {runtime:14s} imgsz {size}  detector every {every} frame(s): {row['fps']:5.1f} FPS  "
                      f"(inference {row['inference_ms']:.1f} ms, tracking {row['tracking_ms']:.1f}, "
                      f"read {row['read_ms']:.1f}, draw {row['draw_ms']:.1f})")

    out_csv = cfg.paths.output_dir / "benchmark_fps.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})

    best = max(rows, key=lambda r: r["fps"])
    best_full = max((r for r in rows if r["detect_every"] == 1), key=lambda r: r["fps"])
    if best_full["fps"] >= args.target:
        verdict = "On this machine that target is **met** with the detector running on every frame."
    elif best["fps"] >= args.target:
        verdict = (
            f"With the detector on every frame the target is **not met** (best {best_full['fps']:.1f} FPS). "
            f"{best['fps']:.1f} frames per second are shown only when the detector runs on every "
            f"{best['detect_every']} frames at image size {best['imgsz']}; the detector itself then runs "
            f"{best['detector_runs_per_s']:.1f} times per second. State both numbers in the thesis."
        )
    else:
        verdict = "On this machine that target is **not met** by any setting tested."
    lines = [
        "# End-to-end speed on the demo machine",
        "",
        f"Measured {datetime.now():%Y-%m-%d %H:%M} by `scripts/benchmark_fps.py`. Every number below was measured in "
        "that run; nothing is estimated.",
        "",
        "## Machine",
        "",
        *[f"- **{k}:** {v}" for k, v in hw.items()],
        "",
        "## What was measured",
        "",
        f"- Model: `{model_name}`. Video: `{source.name}` ({rows[0]['source']}), {args.frames} frames per row, after a warm-up.",
        "- The whole alert pipeline in offline mode: reading the frame, the network, ByteTrack tracking, "
        "zone / severity / alert logic, and drawing the overlay."
        + (" The live window was shown." if args.display else " The live window was not shown (it adds a few ms per frame)."),
        "- No database logging and no video saving.",
        "- This is a speed test. It says nothing about detection accuracy.",
        "",
        "## Results",
        "",
        "| Runtime | Image size | Detector on every | FPS (frames shown) | Detector runs per second | read ms | inference ms | tracking ms | logic ms | draw ms |"
        + (" show ms |" if args.display else ""),
        "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if args.display else ""),
    ]
    for r in rows:
        lines.append(
            f"| {r['runtime']} | {r['imgsz']} | {'frame' if r['detect_every'] == 1 else str(r['detect_every']) + ' frames'} | "
            f"{r['fps']:.1f} | {r['detector_runs_per_s']:.1f} | {r['read_ms']:.1f} | {r['inference_ms']:.1f} | "
            f"{r['tracking_ms']:.1f} | {r['logic_ms']:.1f} | {r['draw_ms']:.1f} |"
            + (f" {r['show_ms']:.1f} |" if args.display else "")
        )
    lines += [
        "",
        "Stage times are averages per frame shown. With the detector on every second frame, the frames in between "
        "reuse the last boxes, so the frame rate rises but hazards are checked half as often.",
        "",
        "## Reading the result",
        "",
        f"- Fastest with the detector on every frame: **{best_full['fps']:.1f} FPS** "
        f"({best_full['runtime']}, image size {best_full['imgsz']}).",
        f"- Fastest overall: **{best['fps']:.1f} FPS** ({best['runtime']}, image size {best['imgsz']}, detector on every "
        f"{'frame' if best['detect_every'] == 1 else str(best['detect_every']) + ' frames'}).",
        f"- The proposal asks for at least {args.target:g} FPS. " + verdict,
        "- Nearly all the time is spent in the network (inference). Reading, tracking, logic and drawing are small.",
        "- A smaller image size is faster but sees small or distant damage less well. That trade-off has NOT been "
        "measured, because there is no labelled dashcam footage yet. Do not switch to 480 for the thesis without "
        "checking accuracy on validation data or non-test roads.",
        "",
    ]
    out_md = PROJECT_ROOT / "docs" / "benchmark_fps.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved: {out_csv}\n       {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
