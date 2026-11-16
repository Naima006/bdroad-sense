# USER_GUIDE.md — BDRoad-Sense-Sylhet, Modules 2, 3 and 4

Written 2026-11-17. This guide explains what the software in this folder does, how to
install and run it, how to put in your final model, how to demonstrate it at the
defence, and what has **not** been tested yet.

> **Read this first.** Everything here has been tested on a *generated* cartoon road
> video, a *made-up* GPS track and, for most tests, a *scripted stand-in detector*.
> That proves the software works. It does **not** prove that hazards are detected,
> alerted or mapped correctly on real Sylhet roads. Section 11 lists what is untested.
> Do not present Modules 2 to 4 as validated until those checks are done.

---

## 1. What each module does

| Module | What it is | Where |
|---|---|---|
| 1. Detector | Trained on Kaggle. This folder only loads its weights file. | `weights/best.pt` |
| 2. Alert pipeline | Reads dashcam video, finds and tracks damage, alerts for hazards in the vehicle's path | `apps/run_dashcam.py` |
| 3. GPS logging and map | Gives each detection a GPS position, merges repeats into hazards, shows them on a map | `apps/dashboard` |
| 4. Reporting | Per-road summary, priority list, CSV / GeoJSON / PDF | dashboard "Reports" page, `scripts/export_report.py` |

All logic is in the package `src/bdroad`. The two apps are thin front ends over it and
share one SQLite database file (`data/bdroad.sqlite`). Every threshold and path is in
`configs/default.yaml`.

### How one frame flows through Module 2

1. **Read** a frame (video file or camera).
2. **Detect and track.** The model finds boxes; ByteTrack gives each damage a stable ID
   across frames. The ID is what makes "one alert per pothole" possible.
3. **Hazard zone.** A trapezoid in the lower centre of the frame is the road directly
   ahead. A detection counts only when the bottom-centre of its box is inside it.
4. **Severity.** A heuristic score from class, box size and closeness gives LOW, MEDIUM
   or HIGH. It is a priority score, **not** a measured depth.
5. **Alert rule.** An alert fires when a tracked object stays in the zone for 3
   detections in a row at confidence 0.25 or more, and it is a Pothole (any level) or
   any class at HIGH. One alert per track. The beep waits at least 1.5 s between sounds.
6. **Log.** Every detection in the zone is written to the database with time, GPS
   position, severity and a snapshot picture.

### After the drive (Modules 3 and 4)

- Each track becomes one **observation** (its highest-confidence frame gives the position).
- Observations of the same class within 10 m become one **hazard**. A hazard seen on
  several drives gains observations, which is evidence that it is real.
- Hazard IDs stay the same when new drives are added, so a status you set ("repaired")
  is kept.

---

## 2. Install

Needs Windows 10/11 and Python 3.10 or newer (built and tested with 3.11.9).

```powershell
cd D:\bdroad-sense
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,export]"
```

- The first `pip` line installs the CPU build of PyTorch (this laptop has no NVIDIA GPU).
- If PowerShell blocks `Activate.ps1`, use `.\.venv\Scripts\activate.bat` from a
  Command Prompt, or call `.\.venv\Scripts\python.exe` directly.
- On this laptop the environment is already installed. You only need to activate it.

**Check it:** `python -m pytest` should end with `143 passed` (about 30 seconds).

No API keys or passwords are needed anywhere. Ultralytics is switched to offline mode
inside the package, so it sends no usage statistics.

---

## 3. Try everything on generated data (5 minutes)

```powershell
python scripts/make_demo_data.py
streamlit run apps/dashboard/Home.py
```

- The first command draws three "drives" of the same made-up road and runs them through
  the real pipeline with a scripted stand-in detector. Expect: 3 sessions, 5 hazards, 6 alerts.
- The second opens the dashboard in your browser. In the sidebar choose **Demo database**.
- Every page shows a yellow "Generated test data" banner. That is deliberate.

To watch the alert window itself:

```powershell
python scripts/make_test_video.py
python apps/run_dashcam.py --source data/videos/test_drive.mp4 --scripted --mode realtime
```

Expect the blue zone, boxes on the dark blobs, a red "HAZARD AHEAD" banner and a beep
twice. Press `q` to stop. Without `--scripted` the real model runs; on a cartoon road it
finds nothing, which is expected and means nothing about accuracy.

Demo sessions go to `data/demo.sqlite`, never to the survey database.

---

## 4. Running the alert app (Module 2)

A survey drive needs three things: the video, the GPX track, and the time of the first
video frame.

```powershell
python apps/run_dashcam.py --source data/videos/airport_road.mp4 --gpx data/gpx/airport_road.gpx `
    --start-time "2026-11-20 10:15:03" --road "Airport Road" --save-video
```

| Option | Meaning |
|---|---|
| `--source` | Video file, or a camera number such as `0` |
| `--gpx` | GPX track recorded during the drive |
| `--start-time` | Time of the first frame. Local Bangladesh time unless it ends in `Z` (UTC) |
| `--road` | Road name, used to group reports |
| `--mode offline` | Every frame is processed (default for files). Use for surveys |
| `--mode realtime` | Plays at real speed and skips frames if the laptop is slow, like a live camera. Use for demos |
| `--save-video` | Save the video with the overlay to `data/output/` (plays in the dashboard) |
| `--no-display` | No window (faster) |
| `--no-sound` | No beep |
| `--no-log` | Write nothing to the database |
| `--weights`, `--imgsz`, `--detect-every` | Override the config for one run |

**What you see at the end:** frames processed, speed, the list of alerts, how many rows
and snapshots were stored, the distance driven and how many hazards were new or seen again.

### Getting the start time right

The start time lines the video up with the GPS track. A wrong time puts hazards in the
wrong place or gives them no position at all.

1. At the start of each recording, film the phone's clock showing seconds (or say the time aloud).
2. Find the video frame where the clock changes to a new second. If that is 4.0 s into
   the video and the clock shows 10:15:07, the first frame was at 10:15:03.
3. Pass `--start-time "2026-11-20 10:15:03"`.

If the app prints *"WARNING: N of M frames had no GPS position"*, the start time or its
time zone is probably wrong. The message shows the time range the GPS track covers.

### Live camera

`python apps/run_dashcam.py --source 0` gives live alerts. A live session has no GPS
positions, so it does not appear on the map. Mapping needs a recorded video and GPX file.

---

## 5. The dashboard (Module 3)

```powershell
streamlit run apps/dashboard/Home.py
```

| Page | What it shows |
|---|---|
| **Overview** | Distance surveyed, sessions, hazards, a chart of hazards by class and severity, latest sessions |
| **Hazard map** | Hazards as circles (colour = class, size = severity), popups with snapshot, filters, heat map, driven routes |
| **Hazard table** | Sortable list. Change a hazard's **Status** (open, verified, repaired, false_alarm) and press Save |
| **Session review** | One drive: model and thresholds used, detections over time, alert snapshots, annotated video, delete session |
| **Reports** | Module 4 (next section) |
| **Model card** | Which weights are configured, which model produced the data, the verified results, known limitations |

- The map's street background comes from OpenStreetMap and **needs internet**. Without
  it the markers and routes still appear on a blank background.
- The sidebar switches between the survey database and the demo database.
- The Model card numbers come from `docs/model_card.yaml`. They are the verified
  label-version-1 results. Update that file by hand when the version 2 tables exist.
  Never type in a number that a notebook did not produce.

---

## 6. Reports (Module 4)

On the **Reports** page, or from the command line:

```powershell
python scripts/export_report.py                       # all roads
python scripts/export_report.py --road "Airport Road"
```

- **Roads:** distance, active hazards per class, hazards per km, highest severity.
  "Road length" is the longest single drive on that road, so repeat drives are not double counted.
- **Priority list:** ordered by severity level, then times seen, then class weight.
  Repaired hazards and false alarms are left out.
- **Trend:** hazards observed in each drive of the same road. It needs two or more drives.
- **Exports:** CSV (Excel), GeoJSON (QGIS, Google Earth), PDF. Files go to `data/reports/`.

The PDF map has no street background (it is drawn offline). Use English road names: the
PDF fonts cannot print Bangla letters and show `?` instead.

---

## 7. Swapping in the final version 2 model

1. Download the chosen `.pt` file from Kaggle (`best_weights/<run>.pt`).
2. Copy it into `weights/`, for example `weights/yolo11s_v2_seed0.pt`. Keep the old file.
3. In `configs/default.yaml` change two lines:
   ```yaml
   paths:
     weights: weights/yolo11s_v2_seed0.pt
   model:
     label_version: "v2"
   ```
4. Check that it loads: `python scripts/annotate_video.py --source data/videos/test_drive.mp4 --max-frames 30`
5. Export it for the CPU and measure the speed again:
   ```powershell
   python scripts/export_model.py --format openvino
   python scripts/benchmark_fps.py
   ```
6. Update `docs/model_card.yaml` with the version 2 tables.

What protects you:

- **Class check.** Class names are read from the weights file. If they are not exactly
  `0 D00_Longitudinal_Crack, 1 D20_Alligator_Crack, 2 D40_Pothole, 3 Other_Surface_Damage`,
  the program stops and prints both lists. A Stage-1 (5-class) file is refused.
- **YOLO11s-P2-CA.** The Coordinate Attention module is registered before any weights
  are opened. This was tested with a small stand-in network saved the way Kaggle saves
  it. **It has not been tested with your real P2-CA weights file**, because that file is
  not in this folder. Run step 4 with it to be sure.
- **Traceability.** Every session stores the model name, a SHA-256 hash of the weights,
  the label version and the thresholds.

Choose the model on **validation** results only (best on version 2, ties to the fastest).

---

## 8. Settings you are most likely to change

All in `configs/default.yaml`. They are starting values; none has been tuned on real footage.
Never tune them on the two test roads.

| Setting | Default | What it does |
|---|---|---|
| `paths.weights` | `weights/best.pt` | The model |
| `model.imgsz` | 640 | Inference image size (480 is faster, sees small damage less well) |
| `model.detect_every` | 1 | 2 = detector on every second frame |
| `zone.polygon` | trapezoid | The forward hazard zone, as fractions of the frame. **Adjust it to your camera mounting** |
| `alerts.min_confidence` | 0.25 | Alert confidence |
| `alerts.persistence` | 3 | Detections in a row before an alert |
| `alerts.always_alert_classes` | Pothole | Classes that alert at any level |
| `severity.*` | see file | Class weights and level limits |
| `mapping.merge_radius_m` | 10 | Same-class observations closer than this become one hazard |
| `gps.max_gap_s` | 10 | No position is guessed across a longer GPS gap |

A typing mistake in this file is reported with a clear message when any app starts.

---

## 9. Speed on the demo laptop (measured)

Measured on 2026-11-17 by `scripts/benchmark_fps.py`. Full table and stage breakdown:
`docs/benchmark_fps.md`. Laptop: AMD Ryzen 5 5500U, 16 GB RAM, no NVIDIA GPU, plugged in.
Model: the version 1 YOLO11s `best.pt`. Input: 1280x720 video.

| Runtime | Image size | Detector on every frame | Detector on every 2nd frame |
|---|---|---|---|
| PyTorch | 640 | 7.7 FPS | 14.5 FPS shown |
| OpenVINO | 640 | 10.8 FPS | 21.7 FPS shown |
| OpenVINO | 480 | 17.1 FPS | 33.3 FPS shown (detector runs 16.6 times per second) |

- **The proposal's 30 FPS is not reached with the detector on every frame.** The best is 17.1 FPS.
- 33.3 frames per second are *shown* only at image size 480 with the detector on every
  second frame. Report both numbers and name the hardware.
- Almost all the time is the network itself. Reading, tracking, logic and drawing
  together take under 5 ms per frame.
- Whether image size 480 hurts detection has **not** been measured. Do not adopt it for
  the thesis without checking on validation data or non-test roads.
- Numbers vary a little between runs and drop on battery power. Re-run the benchmark
  with the final model, plugged in.

To use the faster runtime, set `paths.weights: weights/best_openvino_model`.

---

## 10. Demo script for the thesis defence

**Before the day**

1. Plug the laptop in. Close other programs.
2. Process your real Sylhet drives (section 4) with `--save-video`, so the survey database
   and annotated videos already exist.
3. Run `python scripts/benchmark_fps.py` and keep `docs/benchmark_fps.md` open.
4. Open the map page once with internet, or arrange a phone hotspot for the street background.
5. Export one PDF report (`python scripts/export_report.py`).
6. Start the dashboard in one terminal: `streamlit run apps/dashboard/Home.py`.

**During the demo (about 8 minutes)**

| Step | What to do | What to say |
|---|---|---|
| 1 | Show `configs/default.yaml` briefly | "Every threshold and path is in one file. The weights are plug and play." |
| 2 | Run `python apps/run_dashcam.py --source data/videos/<a non-test road>.mp4 --mode realtime --no-log` | "This plays the recording at real speed, as a live camera would. The trapezoid is the forward hazard zone. Only damage inside it can alert." |
| 3 | Point at a box, then at an alert | "Each damage is tracked with an ID. An alert needs three detections in a row in the zone, once per hazard." |
| 4 | Press `q`. Show the printed summary | "This is the measured end-to-end speed on this laptop, with no GPU. It is below the 30 FPS in the proposal, and the benchmark document shows where the time goes." |
| 5 | Dashboard → Overview | "These numbers come from the drives we processed earlier." |
| 6 | Hazard map: click a marker, use a filter | "Each hazard is merged from detections within 10 m. Seen-in-several-drives is our evidence that it is real." |
| 7 | Hazard table: set one hazard to `verified`, Save | "Maintenance staff can track status. The status survives new drives." |
| 8 | Session review: open the session, show model details | "Every result is traceable to the exact weights file and thresholds." |
| 9 | Reports: priority list, open the PDF | "Module 4: per-road summary and a priority list for repair." |
| 10 | Model card | "These are our verified detector results and the system's known limitations." |

**If you have no real footage yet**, use the demo database and say so plainly: "This is
generated test data with a scripted detector. It shows the software, not accuracy."

**Honest answers to likely questions**

- *"Is severity a real depth?"* No. It is a heuristic priority score from class, box size and closeness.
- *"How accurate are the positions?"* They are the vehicle's GPS position a few metres before the damage, and phone GPS is accurate to several metres.
- *"Does it reach 30 FPS?"* Not on this CPU with the detector on every frame; give the measured numbers.
- *"How well does it detect on dashcam video?"* Only the Phase A evaluation on the two test roads can answer that. Give that number, whatever it is.

---

## 11. What has NOT been tested on real Sylhet dashcam footage

Nothing has. No real dashcam video or real GPX file existed when this was built.

| Not yet tested | Why it matters | How to test it |
|---|---|---|
| Detector accuracy on forward dashcam views | Trained only on close-up photos; may be clearly lower | Phase A: about 200 frames from the two test roads, mAP@0.5 and pothole recall/precision |
| Whether real hazards trigger alerts, and false alerts per km | The alert rule has only seen scripted boxes | Compare alerts with a manual hazard list from the test videos (section 6.9 of PROJECT_CONTEXT.md) |
| The hazard zone shape for your camera mounting | The trapezoid is a guess | Look at the overlay on a non-test road and adjust `zone.polygon` |
| ByteTrack on real, flickering detections | Scripted tracks never break; real ones will, which can split one hazard into several observations or delay alerts | Watch track IDs in the overlay on real footage |
| Severity levels on real boxes | See the known issue below | Look at the level spread on non-test roads |
| Reading real GPX files from your logger app | Only generated GPX files were read | Process one real drive and check the route on the map |
| Video/GPS time alignment in practice | Depends on reading the filmed clock correctly | Spot-check a few hazard positions on the map |
| The 10 m merge radius with real GPS error | Two nearby hazards may merge; one hazard may split | Compare merged hazards with the manual count |
| Phone video formats, rotation, variable frame rate | Only OpenCV-written MP4 was read | Process one phone recording. Variable-frame-rate video would shift times; record at a fixed 30 FPS |
| Night, rain, glare, speed | Not covered at all | Out of scope unless recorded |
| A real webcam or live phone camera as `--source 0` | The camera path was not run on hardware | Try it once before a live demo |
| Your real YOLO11s-P2-CA and YOLO26s weights | Not in this folder | Section 7, step 4 |
| The dashboard pages seen in a browser | Pages were run by an automated test and the server start was checked, but nobody has looked at them on screen yet | Open each page and click through it |

Also not built: attaching a GPX file to a live-camera session afterwards, automatic
street-name lookup, and blurring of faces and number plates (keep footage private).

### Known design issue: severity is almost always LOW

With the formula in PROJECT_CONTEXT.md, the size term is box area ÷ zone area. Boxes are
small next to the zone, so the score stays low:

- A pothole must cover about 43% of the zone to reach HIGH.
- Alligator, Other and Longitudinal can never reach HIGH, because their class weights
  (0.6, 0.5, 0.3) are below the HIGH limit of 0.66. So "any class at HIGH" never fires for them.

The formula was kept as designed. One setting was added, `severity.size_full_at`
(default 1.0 = unchanged). Lowering it, for example to 0.2, makes the size term reach 1
when a box covers 20% of the zone. Decide this on non-test roads, and state the final
values in the thesis.

---

## 12. Troubleshooting

| Problem | What to do |
|---|---|
| "The classes inside the weights file do not match this project" | The file is not a Stage-2 Sylhet model, or the class order differs. Nothing was run |
| "Weights not found" | Check `paths.weights` in the config |
| "--gpx needs --start-time" | Give the time of the first frame |
| "N of M frames had no GPS position" | Wrong start time or time zone; compare with the GPS range printed |
| No hazards on the map | The session had no GPS track, or no track reached confidence 0.25 inside the zone |
| Map background is grey | No internet. Markers and routes still work |
| No sound | The app prints "Alert sound disabled" if the laptop has no sound device |
| Dashboard shows old data | Press **Reload data** in the sidebar |
| A test session is in the survey database | Session review → Delete this session |

## 13. Where things are

```
configs/default.yaml       every threshold and path
configs/bytetrack.yaml     tracker settings
src/bdroad/                all logic (detector, roi, severity, alerts, geo, store, dedup, pipeline, render, report)
apps/run_dashcam.py        Module 2
apps/dashboard/            Modules 3 and 4
scripts/                   make_test_video, make_demo_data, annotate_video, export_model, benchmark_fps, export_report
tests/                     143 tests (software only, not accuracy)
docs/benchmark_fps.md      measured speed
docs/model_card.yaml       verified numbers for the Model card page
data/                      videos, gpx, snapshots, databases, output, reports (not in git)
weights/                   model files (not in git)
```
