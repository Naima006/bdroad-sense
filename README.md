# BDRoad-Sense-Sylhet — Modules 2, 3 and 4

Software for the thesis "automated road damage detection and driver hazard alert
system for Bangladeshi roads":

- **Module 2:** real-time dashcam alert pipeline (`apps/run_dashcam.py`)
- **Module 3:** GPS logging and hazard map dashboard (`apps/dashboard`)
- **Module 4:** maintenance reports (CSV, GeoJSON, PDF)

The detector (Module 1) is trained on Kaggle. This folder only *uses* its weights
file. All logic is in the Python package `src/bdroad`; all thresholds and paths are
in `configs/default.yaml`.

`USER_GUIDE.md` explains every feature and the demo steps. `PROJECT_CONTEXT.md`
holds the verified thesis results and the design.

> **Status:** the software has been tested on generated video and a synthetic GPS
> track only. That shows the software works. It says nothing about detection
> accuracy, and nothing here has been validated on real Sylhet dashcam footage yet.

## Install (Windows, PowerShell)

Python 3.10 or newer is needed (the project was built with 3.11).

```powershell
cd D:\bdroad-sense
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. PyTorch, CPU build (this laptop has no NVIDIA GPU)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. The project and everything it needs
python -m pip install -e ".[dev,export]"
```

If PowerShell refuses to run `Activate.ps1`, skip activation and call the
environment's Python directly: `.\.venv\Scripts\python.exe ...`.

Put the model weights at `weights/best.pt` (or change `paths.weights` in
`configs/default.yaml`).

## Check the installation

```powershell
python -m pytest
```

All tests should pass.

## Quick start

```powershell
# 1. Try everything on generated test data (no real footage needed)
python scripts/make_demo_data.py
streamlit run apps/dashboard/Home.py          # choose "Demo database" in the sidebar

# 2. Process a real drive (video + GPX track + time of the first frame)
python apps/run_dashcam.py --source data/videos/airport_road.mp4 --gpx data/gpx/airport_road.gpx `
    --start-time "2026-11-20 10:15:03" --road "Airport Road" --save-video

# 3. Look at the results and export reports
streamlit run apps/dashboard/Home.py
python scripts/export_report.py

# 4. Speed on this machine
python scripts/export_model.py --format openvino
python scripts/benchmark_fps.py               # writes docs/benchmark_fps.md
```

See `USER_GUIDE.md` for what each command does and what to expect.

## Folder layout

```
configs/default.yaml   every threshold and path
src/bdroad/            the package: all logic
apps/run_dashcam.py    Module 2 command-line app
apps/dashboard/        Modules 3 and 4 (Streamlit)
scripts/               helper scripts (test data, benchmark, export)
tests/                 pytest tests
weights/               model weights (not in git)
data/                  videos, GPS tracks, snapshots, database (not in git)
docs/                  rulebook, guides, model card data
```

## Secrets

No API keys or passwords belong in this folder. None are needed to run it.
