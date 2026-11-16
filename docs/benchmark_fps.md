# End-to-end speed on the demo machine

Measured 2026-11-17 01:27 by `scripts/benchmark_fps.py`. Every number below was measured in that run; nothing is estimated.

## Machine

- **CPU:** AMD Ryzen 5 5500U with Radeon Graphics
- **CPU cores (physical / logical):** 6 / 12
- **RAM:** 15.3 GB
- **NVIDIA GPU:** no (CPU only)
- **Operating system:** Windows 11 (10.0.26200)
- **Python:** 3.11.9
- **PyTorch:** 2.15.0+cpu
- **Ultralytics:** 8.4.211
- **OpenVINO:** 2026.4.1-22982-e213a147257-releases/2026/4
- **ONNX Runtime:** 1.32.0
- **Power:** plugged in

## What was measured

- Model: `yolo11s (best.pt)`. Video: `benchmark_input.mp4` (1280x720), 150 frames per row, after a warm-up.
- The whole alert pipeline in offline mode: reading the frame, the network, ByteTrack tracking, zone / severity / alert logic, and drawing the overlay. The live window was not shown (it adds a few ms per frame).
- No database logging and no video saving.
- This is a speed test. It says nothing about detection accuracy.

## Results

| Runtime | Image size | Detector on every | FPS (frames shown) | Detector runs per second | read ms | inference ms | tracking ms | logic ms | draw ms |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch (.pt) | 640 | frame | 7.7 | 7.7 | 2.8 | 124.6 | 1.2 | 0.0 | 0.4 |
| PyTorch (.pt) | 640 | 2 frames | 14.5 | 7.2 | 2.9 | 65.3 | 0.6 | 0.0 | 0.3 |
| PyTorch (.pt) | 480 | frame | 9.7 | 9.7 | 3.2 | 98.2 | 1.6 | 0.0 | 0.2 |
| PyTorch (.pt) | 480 | 2 frames | 16.1 | 8.0 | 3.2 | 58.1 | 0.6 | 0.0 | 0.3 |
| OpenVINO | 640 | frame | 10.8 | 10.8 | 2.7 | 88.1 | 1.2 | 0.0 | 0.2 |
| OpenVINO | 640 | 2 frames | 21.7 | 10.9 | 2.9 | 42.3 | 0.6 | 0.0 | 0.3 |
| OpenVINO | 480 | frame | 17.1 | 17.1 | 2.7 | 54.4 | 1.2 | 0.0 | 0.2 |
| OpenVINO | 480 | 2 frames | 33.3 | 16.6 | 2.8 | 26.4 | 0.6 | 0.0 | 0.3 |
| ONNX Runtime | 640 | frame | 9.2 | 9.2 | 3.1 | 103.4 | 2.1 | 0.0 | 0.3 |
| ONNX Runtime | 640 | 2 frames | 20.0 | 10.0 | 3.0 | 45.6 | 1.0 | 0.0 | 0.3 |
| ONNX Runtime | 480 | frame | 17.1 | 17.1 | 2.9 | 54.0 | 1.4 | 0.0 | 0.3 |
| ONNX Runtime | 480 | 2 frames | 30.6 | 15.3 | 3.0 | 28.6 | 0.7 | 0.0 | 0.3 |

Stage times are averages per frame shown. With the detector on every second frame, the frames in between reuse the last boxes, so the frame rate rises but hazards are checked half as often.

## Reading the result

- Fastest with the detector on every frame: **17.1 FPS** (OpenVINO, image size 480).
- Fastest overall: **33.3 FPS** (OpenVINO, image size 480, detector on every 2 frames).
- The proposal asks for at least 30 FPS. With the detector on every frame the target is **not met** (best 17.1 FPS). 33.3 frames per second are shown only when the detector runs on every 2 frames at image size 480; the detector itself then runs 16.6 times per second. State both numbers in the thesis.
- Nearly all the time is spent in the network (inference). Reading, tracking, logic and drawing are small.
- A smaller image size is faster but sees small or distant damage less well. That trade-off has NOT been measured, because there is no labelled dashcam footage yet. Do not switch to 480 for the thesis without checking accuracy on validation data or non-test roads.
