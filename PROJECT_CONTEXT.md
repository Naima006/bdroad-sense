# PROJECT_CONTEXT.md — BDRoad-Sense-Sylhet thesis

Written 2026-11-16 as a handover from the claude.ai project "Thesis Road Damage Detection". Read this whole file before proposing or writing anything. Every number here was recomputed from the team's raw files unless it is marked "per the team" or "pending".

---

## 0. How to work with this team

- **Who:** Naima Rahman (lead), Nahida and Rimi. B.Sc. Software Engineering thesis, Metropolitan University, Sylhet, Bangladesh. They are still learning computer vision and deep learning.
- **Your role:** critical research and engineering assistant. Verify before recommending. Say plainly when something does not work.
- **Explain in plain language.** For every issue, say why it matters and what it means. Say whether you are asking for a code change, a change to thesis wording, or a diagnostic check.
- **Work in steps.** One step at a time, with what to do, why, where, and what output to expect. Give complete runnable code. Do not redesign what already works.
- **Never** invent results or citations, tune anything on the test set, change test labels to raise a score, or promise a target accuracy.
- **Keep metrics distinct:** mAP@0.5, mAP@0.5:0.95, precision, recall and accuracy are different things.
- **Training runs on Kaggle** (GPU T4 x2, 30 h per week per account), not on the local machine. Kaggle code must come as numbered cells with setup steps: which notebook, which inputs to attach, which secrets.
- **Secrets:** no API keys in code or notebooks. Kaggle Secrets on Kaggle, environment variables locally. A Roboflow key was once typed into a notebook; it must be regenerated if that has not been done.

## 1. The thesis in one paragraph

**Title area:** automated road damage detection and driver hazard alert system for Bangladeshi roads (BDRoad-Sense-Sylhet). The proposal has four modules: (1) a deep-learning detector, (2) a real-time dashcam alert pipeline, (3) GPS logging with a GIS web dashboard, (4) automated maintenance reporting. The university supervisor requires at least three of the four. He also asked for "70%+ accuracy" from the detector, by which he informally means mAP@0.5. He has not worked in road damage detection before. Thesis deadline: roughly the end of November 2026.

## 2. Status on 2026-11-16

| Item | Status |
|---|---|
| Stage 1 pre-training on RDD-2022 (5 models) | Done |
| Stage 2 fine-tuning on Sylhet label version 1 (5 models) | Done, single runs |
| Audit of earlier results, unified re-evaluation | Done |
| Two-stage versus COCO-only test (3 seeds) | Done: two-stage helps |
| Annotator agreement study (3 rounds) and annotation rulebook v1.2 | Done: 0.57 before, 0.93 after, on fresh images |
| Relabelling train and valid to label version 2 | **In progress / not started** |
| Experiment 1 (YOLO11s on v1 versus v2, 3 seeds) | Pending, needs v2 |
| Experiment 2 (5-model benchmark on v2, 3 seeds) | Pending, needs v2 |
| Final model for deployment | **Not chosen yet** |
| Forward-view dashcam video and GPS track of Sylhet roads | **Not recorded yet** |
| Modules 2, 3, 4 | Not started; architecture in section 6 |

## 3. Module 1 — detector

### 3.1 Method

Two-stage transfer learning with Ultralytics YOLO (version 8.4.211 in the verified runs):

1. **Stage 1:** start from COCO weights, train on RDD-2022 (India + Japan subset).
2. **Stage 2:** fine-tune the Stage-1 weights on the Sylhet dataset.

Settings in every Stage-2 run that counts: 50 epochs, image size 640, batch 16, cosine schedule, `optimizer=auto` (this selects AdamW and **ignores `lr0`**; the logged rate peaks near 0.00125), default augmentation, no oversampling, default loss weights.

### 3.2 Models

| Model | What it is | Role |
|---|---|---|
| YOLOv8s | 3 detection heads | Literature baseline |
| YOLO11s | 3 heads, 9.4 M parameters | Working baseline |
| YOLO11s-P2 | YOLO11s plus a fourth, stride-4 (P2) head for thin cracks | The team's proposed change |
| YOLO11s-P2-CA | P2 plus Coordinate Attention after the P2 block (64 channels) and the bottom-up P3 block (128 channels) | Attention variant asked for by the supervisor |
| YOLO26s | 3 heads, end-to-end head | Comparison asked for by the supervisor |

**No model has been shown to be better than plain YOLO11s.** All differences measured so far are smaller than the run-to-run noise (section 3.6). The deployed model will be whichever has the best validation result on label version 2, with ties going to the fastest. Do not write or imply that YOLO11s-P2 or attention "wins" until Experiment 2 says so. `YOLO11s-CA` (attention without P2) is deliberately not run.

Loading YOLO11s-P2-CA weights fails unless this module is registered first:

```python
import torch, torch.nn as nn
from ultralytics.nn import modules, tasks

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__(); self.relu = nn.ReLU6(inplace=inplace)
    def forward(self, x): return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__(); self.sigmoid = h_sigmoid(inplace=inplace)
    def forward(self, x): return x * self.sigmoid(x)

class CoordAtt(nn.Module):
    def __init__(self, c1=64, c2=None, reduction=32):
        super().__init__()
        channels = c1
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1)); self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip); self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x); x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        return identity * self.conv_w(x_w.permute(0, 1, 3, 2)).sigmoid() * self.conv_h(x_h).sigmoid()

for mod in (modules, tasks):
    for cls in (h_sigmoid, h_swish, CoordAtt):
        setattr(mod, cls.__name__, cls)
```

### 3.3 Data

**Stage 1: RDD-2022, India + Japan** (Kaggle dataset `aliabdelmenam/rdd-2022`, already in YOLO format). 12,800 training and 2,722 validation images; 4,855 validation boxes. Five classes: 0 longitudinal crack (D00), 1 transverse crack (D10), 2 alligator crack (D20), 3 "other corruption", 4 pothole (D40).
- Class 3 is mostly **faded road markings** (crosswalks, lane lines), 29% of training boxes, 86% of them from Japan. It is not pavement damage and is not the same thing as the Sylhet "Other" class. Never quote its AP (0.76) as damage performance. Stage-1 mAP should also be reported over the four standard classes.
- India has only 61 transverse cracks in about 7,000 boxes, which supports dropping D10 for South Asian roads.

**Stage 2: BDRoad-Sense-Sylhet.** 1,000 images selected from the public BDRoad-Sense image-classification dataset (per the team: CC BY 4.0, Mendeley Data DOI 10.17632/z3nx8n396g.3, article in Data in Brief). The team did not take the photos. Their contribution is the **manual bounding-box annotation**: the source had no boxes. Hosted on Roboflow, workspace `naimas-workspace-zwjj9`, project `bdroad-sense-sylhet`.

Class order used everywhere in Stage 2 and in Modules 2 to 4:

| ID | Name |
|---|---|
| 0 | `D00_Longitudinal_Crack` |
| 1 | `D20_Alligator_Crack` |
| 2 | `D40_Pothole` |
| 3 | `Other_Surface_Damage` |

Label version 1 (frozen, never edit):

| Split | Images | D00 | D20 | D40 | Other | Boxes |
|---|---|---|---|---|---|---|
| train | 700 (697 after removing 3 near-duplicates of val/test images) | 34 | 151 | 116 | 449 | 750 |
| valid | 200 | 9 | 43 | 39 | 131 | 222 |
| test, held-out | 100 (27 with no boxes) | 5 | 21 | 18 | 70 | 114 |

- About 22% of images come from the source's normal-road, manhole and speed-breaker folders and carry no boxes. They act as "nothing to detect" examples.
- **The images are close-up, handheld photos looking down at the road.** They are not forward-looking dashcam views. This matters for Module 2 (section 5).
- The split is random per image. The source contains repeat photos of the same spot, so scene-level independence between splits is not guaranteed. State this as a limitation.
- The test set has been looked at during earlier design decisions. Call it "held-out", never "unseen". All decisions are made on validation only.

### 3.4 Verified results on label version 1

Stage 1, validation mAP@0.5, single runs, five classes: YOLOv8s 0.565, YOLO11s 0.568, YOLO11s-P2 0.563, YOLO11s-P2-CA 0.567, YOLO26s 0.587.

Stage 2, single runs, one evaluation script for all models:

| Model | val mAP@0.5 | test mAP@0.5 | Note |
|---|---|---|---|
| YOLOv8s | 0.334 | 0.376 | |
| YOLO11s | 0.389 | 0.371 | |
| YOLO11s-P2 | 0.398 | 0.380 | |
| YOLO26s | 0.416 | 0.399 | |
| YOLO11s-P2-CA | 0.355 | 0.286 | Trained with oversampling and `cls=1.2`, so not comparable and says nothing about attention |

Two-stage versus COCO-only, plain YOLO11s, seeds 0, 1, 2:

| Starting weights | val mAP@0.5, mean ± sd (per seed) | test mAP@0.5, mean ± sd |
|---|---|---|
| COCO only | 0.336 ± 0.006 (0.331, 0.342, 0.335) | 0.280 ± 0.019 |
| RDD-2022, then Sylhet | 0.401 ± 0.049 (0.456, 0.361, 0.385) | 0.386 ± 0.024 |

Error analysis, YOLO11s on the 222 validation boxes:

| Confidence threshold | Found, right class | Found, wrong class | Box overlaps label only 10–50% | Nothing there |
|---|---|---|---|---|
| 0.25 | 80 | 17 | 30 | 95 |
| 0.05 | 133 | 19 | 39 | 31 |

### 3.5 Annotator agreement and the rulebook

Two team members labelled the same 60 validation images independently. Score: F1 with one-to-one box matching, same class, overlap (IoU) at least 0.5.

| Round | Images | Rimi vs Nahida (95% interval) | Alligator | Pothole | Other |
|---|---|---|---|---|---|
| 1: before any rulebook | set A | 0.566 (0.44–0.70) | 0.80 | 0.44 | 0.51 |
| 2: same images after a joint calibration session | set A again | 0.976 | 0.97 | 1.00 | 0.95 |
| 3: with the rulebook, fresh images | set B, no overlap with A | **0.932 (0.87–0.98)** | 1.00 | 0.80 | 1.00 |

- In round 1 each annotator matched the original (version 1) labels at only 0.46 and 0.49. The model scores about 0.40 on the comparable measure, so on version 1 the labels were the ceiling.
- Round 2 is only a consensus check on images the team had discussed. Round 3 is the real test. The pre-set pass mark was 0.70.
- Caveats to state: both annotators attended the same calibration session; the gain is the effect of rulebook plus calibration together; 60 images per round.

**Rulebook v1.2, the rules in brief** (full text in `docs/annotation-rulebook-v1.md`):

1. **Pothole** only if there is a visible rim (a step down around at least half the outline) **and** a different floor (soil, stones, base layer, water). If unsure between Pothole and Other, choose Other.
2. **Other** only if the damaged area is visibly different from the road around it and its boundary can be traced. Uniformly worn paved road gets no box.
3. One connected damaged area gets one box. Same-class boxes never overlap.
4. A pothole box may sit inside an Other or Alligator area. That is the only nesting allowed.
5. **Alligator** needs crack lines forming closed cells. Rough texture is not cracking. Alligator beats Other.
6. **Longitudinal**: one crack line, at least a fifth of the image long.
7. Nothing smaller than about 5% of the image width or height is labelled, including small holes inside damaged areas.
8. Manholes, speed breakers, road markings, shoulders and anything off the road are never labelled.
9. Unpaved or fully failed roads are left empty, tagged `unpaved`, and **excluded** from version 2.

### 3.6 What can and cannot be claimed

**Supported:**
- Pre-training on RDD-2022 helps on Sylhet: every RDD-pretrained seed beat every COCO-only seed. The size of the gain is uncertain (+0.06 validation, +0.11 test).
- Run-to-run noise is large: the same model and data gave validation mAP@0.5 from 0.36 to 0.46 across three seeds. Any comparison needs at least three seeds per option, reported as mean ± spread.
- The main error is missed damage (about 55–66% of boxes at confidence 0.25). Wrong class is about 8% overall, but for potholes it is as common as a correct detection.
- Label inconsistency limited version 1. The rulebook raised agreement on fresh images from 0.57 to 0.93.

**Withdrawn. Never repeat these, they came from confusion matrices made at near-zero confidence with thousands of false alarms:**
- "Coordinate Attention cut inter-class confusion by 72%", "+859 true positives", "89.7% true-positive rate".
- "P2 improved longitudinal cracks by 49%" (that class has 5 test boxes).
- Any per-class precision cherry-picked to "meet 70%".

**Not known yet:** whether models trained on version 2 score higher; which architecture is best; how any model performs on dashcam views.

**On "70%":** four-class mAP@0.5 stays the primary metric and is reported whatever it is. No promise can be made that it reaches 0.70. The honest supporting evidence is the agreement study, plus pothole recall and precision at the deployed threshold, chosen on validation and reported once on test.

### 3.7 Pending Module-1 experiments (run on Kaggle)

Full instructions and all cells are in `docs/post-relabel-master-guide.md`.

- **Experiment 1 (Naima):** notebook `Sylhet-v2-Experiments` with `EXPERIMENT = 1`. YOLO11s fine-tuned on v1 and on v2, seeds 0, 1, 2, each evaluated on val and test of both versions.
- **Experiment 2 (Nahida: YOLOv8s, YOLO26s; Rimi: YOLO11s-P2, YOLO11s-P2-CA):** same notebook with `EXPERIMENT = 2`, version 2 only, three seeds.
- **Final tables:** notebook `Sylhet-v2-Final-Tables` combines the three result files.
- **Reading rules fixed in advance:** the main comparison in Experiment 1 is each model scored on its own label version; a gain counts only if it is larger than the seed spread; cross-version scores are expected to be lower; a benchmark with no clear winner is an acceptable result.

## 4. Thesis write-up items

- **Deviations from the proposal to document:** no transverse-crack class; no manhole or speed-breaker classes (those images are background examples); a new Other class; 1,000 images instead of 200–300; YOLO26s and Coordinate Attention added; relabelling to version 2 under a written rulebook; unpaved images excluded.
- **References to fix:** Arya et al., "Deep learning-based road damage detection and classification for multiple countries", Automation in Construction 132 (2021) 103935. RDD2022 dataset: Arya et al., Geoscience Data Journal 11(4), 2024, doi 10.1002/gdj3.260. Check any other citation against the actual paper before using it. "SEA-YOLOv8 63.2%" and "RDD-YOLO 62.5%" from the earlier handover are unverified.
- **Most 89–99% figures in the team's literature sheet** are classification accuracy or single-class results and cannot be compared with four-class detection mAP.
- **Contributions:** Naima ran YOLOv8s, YOLO11s, P2, P2-CA and all diagnostics; Nahida ran YOLO26s; Rimi helped with the YOLOv8s baseline; annotation, the agreement study and relabelling were done by all three.

## 5. The dashcam gap (affects everything in Modules 2 to 4)

The detector has only been trained and tested on close-up photos. Module 2 runs on a forward view from a moving vehicle, where damage is smaller, further away and foreshortened. Performance there is unknown and may be clearly lower.

**Recording protocol:**
1. Phone mounted rigidly on the dashboard or windshield, landscape, 1080p at 30 FPS, road in the lower two-thirds of the frame. Daytime.
2. A GPS logger app running at the same time, exporting GPX. At the start of each video, film the phone clock or say the time aloud, to line up video and GPS.
3. At least 6 to 8 different roads, 30 to 60 minutes in total. Keep original files.
4. **Before looking at any footage, write down two roads that are test-only.** Frames from one road never go into both training and test.

**Annotation plan:**
- Phase A (required): about 200 frames from the two test roads, sampled every 2 seconds, not hand-picked, annotated with the rulebook. This measures real dashcam performance.
- Phase B (only if Phase A shows a clear drop): 300 to 400 frames from the other roads for fine-tuning.

Dashcam footage shows faces and number plates. Keep it private, or blur before any public release.

## 6. Modules 2, 3 and 4 — system architecture

Agreed on 2026-11-16. Still to confirm with the university supervisor: that a Streamlit application counts as the proposal's "GIS web dashboard".

### 6.1 Overview

```
 dashcam video + GPX track
            |
            v
+---------------------------- Module 2: apps/run_dashcam.py ----------------------------+
| frame reader -> detector -> tracker -> forward-ROI filter -> severity -> alert manager |
|                                   |                                         |          |
|                          overlay window / annotated mp4            sound + on-screen   |
+-----------------------------------|----------------------------------------------------+
                                    v
                  event store (SQLite) + snapshot images
                                    |
              +---------------------+----------------------+
              v                                            v
   Module 3: dashboard map                       Module 4: reports
   (hazards merged by GPS position)              (per road, per class, priority list, PDF/CSV)
```

Design rule: **all logic lives in one importable Python package (`src/bdroad`)**. The OpenCV app and the dashboard are thin front ends over it and share one SQLite file. This keeps the system testable, and a different front end (for example FastAPI with a React client) could be added later without touching the core. That is a stretch goal, not a requirement.

### 6.2 Repository layout

```
bdroad-sense/
├── CLAUDE.md                     # one line: read PROJECT_CONTEXT.md
├── PROJECT_CONTEXT.md
├── README.md                     # install, run, demo steps
├── pyproject.toml
├── configs/default.yaml          # every threshold and path; nothing hard-coded
├── docs/                         # rulebook, master guide, experiment status, architecture figure
├── weights/                      # git-ignored; chosen best.pt (+ exported formats)
├── data/                         # git-ignored; videos/, gpx/, snapshots/, bdroad.sqlite
├── src/bdroad/
│   ├── config.py                 # typed config loaded from YAML
│   ├── custom_modules.py         # CoordAtt registration (section 3.2)
│   ├── detector.py               # wraps Ultralytics; predict/track -> list[Detection]
│   ├── roi.py                    # forward hazard zone (trapezoid), point-in-polygon
│   ├── severity.py               # rule-based severity score and level
│   ├── alerts.py                 # persistence, one-alert-per-track, cooldown, sound
│   ├── geo.py                    # GPX parsing, time sync, interpolation, distances
│   ├── store.py                  # SQLite schema and queries
│   ├── dedup.py                  # merge detections into hazards by position
│   ├── pipeline.py               # video + GPX -> events (used by app and tests)
│   ├── render.py                 # overlay drawing
│   └── report.py                 # summaries, priority ranking, CSV/GeoJSON/PDF
├── apps/
│   ├── run_dashcam.py            # Module 2 command-line app
│   └── dashboard/                # Modules 3 and 4, Streamlit multipage
├── scripts/                      # extract_frames.py, benchmark_fps.py, export_model.py
└── tests/                        # pytest: geo, roi, severity, alerts, dedup, store
```

### 6.3 Module 2 — real-time alert pipeline

- **Input:** a video file or a webcam index. A reader thread keeps the newest frame so slow inference never builds a backlog.
- **Detector:** the chosen `best.pt` through Ultralytics, image size 640, half precision on GPU. For a laptop without a GPU: export to OpenVINO or ONNX, try image size 480, and if needed run detection on every second frame while the tracker carries boxes between detections.
- **Tracker:** Ultralytics' built-in ByteTrack (`model.track(frame, persist=True, tracker="bytetrack.yaml")`). It gives each damage a stable ID across frames, which is what makes "one alert per pothole" and position logging possible.
- **Forward hazard zone:** a trapezoid in the lower centre of the frame, defined in the config as fractions of the frame size, drawn on the overlay. A detection counts when the bottom-centre of its box is inside the zone.
- **Severity (rule-based, explicitly not a measured depth):**
  - class weight: Pothole 1.0, Alligator 0.6, Other 0.5, Longitudinal 0.3
  - size term: box area divided by zone area, clipped to 0–1
  - proximity term: how low the box bottom sits in the zone, 0 far to 1 near
  - score = class weight × (0.6 × size + 0.4 × proximity); LOW below 0.33, MEDIUM below 0.66, HIGH otherwise
  - All weights live in the config and are starting values. Describe severity in the thesis as a heuristic priority score.
- **Alert rule:** fire when a tracked object of an alerting class stays in the zone for at least 3 consecutive detections at or above the alert confidence. Default alerting set: every Pothole, and any class at HIGH. One alert per track ID, with a 1.5 s cooldown on the sound. The alert confidence starts at 0.25 and is finalised on validation data or non-test dashcam roads, never on the test roads.
- **Outputs:** live window with boxes, zone, severity colour, FPS counter and alert banner; a non-blocking sound; optional annotated mp4 for the defence; one database row per detection in the zone, with a cropped snapshot for alerts.
- **Speed:** the proposal says at least 30 FPS. On a Kaggle T4, YOLO11s inference alone took about 13 ms per image. End-to-end speed depends on the demo machine and must be measured with `scripts/benchmark_fps.py` (reader, inference, tracking and drawing timed separately) and reported with the hardware named. Report the real number even if it is below 30.

### 6.4 Data model (SQLite, shared by all modules)

- **sessions:** id, video path, GPX path, video start time (UTC), road name, model name, weights file hash, label version, confidence threshold, image size, frame rate, distance driven (km), notes.
- **detections:** id, session id, track id, frame index, video time, UTC time, latitude, longitude, speed, class id, class name, confidence, box (x1, y1, x2, y2), in zone, severity score, severity level, alert fired, snapshot path.
- **hazards:** id, class name, latitude, longitude, first seen, last seen, number of observations, number of sessions, maximum severity, status (open, verified, repaired, false alarm), representative snapshot.

Recording the model name, weights hash and thresholds in every session makes each map and report traceable to the exact model that produced it.

### 6.5 GPS synchronisation and hazard merging

- Frame time = video start time + frame index ÷ frame rate. Position = linear interpolation between the two nearest GPX points. Frames outside the GPX time range get no position and are flagged.
- The logged position is the **vehicle's**, a few metres before the damage, and phone GPS is typically accurate to several metres. State both as limitations.
- One track is collapsed to one observation (the frame with the highest confidence in the zone). Observations of the same class within a configurable radius (start at 10 m, haversine distance, DBSCAN or greedy merge) become one hazard. A hazard seen in several sessions gains observations, which is evidence it is real.

### 6.6 Module 3 — dashboard (Streamlit, Python only)

Pages:
1. **Overview:** key numbers (km surveyed, hazards by class and severity, sessions), latest sessions.
2. **Hazard map:** Folium/Leaflet map through `streamlit-folium`; markers coloured by class and sized by severity; popups with snapshot, confidence, times seen; filters for class, severity, date, road, minimum observations; heat-map layer; driven routes as lines.
3. **Hazard table:** sortable list; status can be edited (verified, repaired, false alarm).
4. **Session review:** per-session detections along a timeline, with the annotated video if it was saved.
5. **Reports:** Module 4, below.
6. **Model card:** which weights are loaded, the benchmark table, the agreement result, known limitations. This keeps the system honest in front of examiners.

Presentation: wide layout, custom theme in `.streamlit/config.toml`, Plotly charts, cached database queries. No real-time video in the browser; that stays in the OpenCV app.

### 6.7 Module 4 — maintenance reporting

- Per-road summary: km surveyed, hazards per km by class, highest severity.
- Priority list: hazards ranked by severity level, then number of observations, then class weight.
- Trend across sessions of the same road, when more than one exists.
- Exports: CSV, GeoJSON (opens in QGIS and Google Earth), and a PDF report with map image, tables and the model details from the session record (`fpdf2` or ReportLab).
- Road names come from the session record entered at recording time. Automatic street lookup is optional and needs internet.

### 6.8 Technology

Python 3.10 or newer; Ultralytics 8.4.211 (same as training); PyTorch; OpenCV; NumPy; pandas; gpxpy; scikit-learn (DBSCAN); SQLite through the standard library; Streamlit, streamlit-folium, Folium, Plotly; fpdf2; pygame for sound; PyYAML; pytest. Use `pathlib` everywhere so the code runs on Windows and Linux.

### 6.9 How the system itself is evaluated

1. **Detector on dashcam frames:** mAP@0.5, and pothole recall and precision at the alert threshold, on the Phase A frames from the two test roads.
2. **Alert quality on the test roads:** hazards correctly alerted, hazards missed, and false alerts per km, against a manual list of hazards made by watching the test videos.
3. **Speed:** end-to-end FPS on the demo machine, with the stage breakdown.
4. **Mapping:** number of merged hazards against the manual count; a few positions spot-checked on a map.
5. **Software:** unit tests for geo, zone, severity, alert and merge logic.

Do not present Modules 2 to 4 as validated until steps 1 and 2 have been done on real footage.

### 6.10 Build order

| Step | Deliverable | Needs |
|---|---|---|
| 0 | Repository scaffold, config, README, tests running | nothing |
| 1 | Detector wrapper; video in, annotated video out | any Stage-2 weights file (a v1 `best.pt` is fine to start) |
| 2 | Tracker, hazard zone, severity, alert manager, sound | any road video |
| 3 | GPX sync and SQLite logging | a GPX file (a synthetic one is fine for tests) |
| 4 | Hazard merging and dashboard map | step 3 output |
| 5 | Reports and exports | step 4 |
| 6 | FPS benchmark and export for CPU | the demo laptop |
| 7 | Evaluation of section 6.9 | Sylhet dashcam video, Phase A labels, final weights |
| 8 | Polish: theme, error messages, demo script, architecture figure | — |

Steps 0 to 5 can be built and tested before the final model and the Sylhet footage exist. Swapping the weights later is a one-line config change.

## 7. Inputs still needed from the team

1. Demo laptop: operating system, CPU, and whether it has an NVIDIA GPU.
2. The dashcam video and GPX files (section 5), and the written list of the two test roads.
3. Label version 2 and the results of Experiments 1 and 2, then the chosen weights file.
4. The supervisor's answers on: Streamlit as the GIS dashboard; what "70% accuracy" should mean given the agreement study.
5. Confirmation that the exposed Roboflow API key has been regenerated.

## 8. Where things are

- **Kaggle notebooks (Stage 1):** `YOLO8s-RDD2022-Benchmark`, `YOLO11s-RDD2022-Benchmark`, `YOLO11s-P2-RDD2022-Benchmark`, `YOLO11s-P2-CA-RDD2022-Benchmark`, `YOLO26s-RDD2022-Benchmark`.
- **Kaggle notebooks (Stage 2 and diagnostics):** the five `…-Sylhet-Stage2-FineTune-Test` notebooks; `Unified-Stage2-Evaluation`; `Sylhet-TwoStage-vs-COCO-Seeds`; `Sylhet-Miss-Diagnostic`; `Inter-Annotator-Agreement`; `Sylhet-v2-Experiments`; `Sylhet-v2-Final-Tables`.
- **Kaggle datasets:** `stage1-rdd-weights` (Stage-1 weights, includes `yolo11s_p2_ca_rdd2022_best.pt`); `stage2-sylhet-weights` (the five version-1 `best.pt` files); `iaa-exports` (six agreement exports).
- **Result files to keep in the repository:** `unified_eval_summary.csv`, `seed_runs_all.csv`, `agreement_all_rounds.csv` and the disputed-image pictures, `relabel_worklist.csv`, and later `dataset_cleaning_table.csv`, `results_exp*.csv`, `benchmark_table_v2.csv`.
- **Documents to copy into `docs/`** from the claude.ai project: `annotation-rulebook-v1.md`, `post-relabel-master-guide.md`, `experiment-status.md`.
