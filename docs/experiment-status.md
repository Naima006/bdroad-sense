# Experiment status register — BDRoad-Sense-Sylhet thesis

Last updated: 2026-11-16 (agreement notebook reproduced by the team: 0.57 / 0.98 / 0.93; rulebook v1.2 final; unpaved images are excluded from v2; final benchmark plan fixed). Thesis deadline: about two weeks from 2026-11-15.

## How to continue from here (read first)

1. **Relabel** train + valid under `claude/annotation-rulebook-v1.md` (v1.2) from `relabel_worklist.csv` (priority 1, then 2). First 20 images together (Naima included); split the rest randomly; 1-in-10 cross-check with the number of corrections noted; never look at model predictions. Out-of-scope images (unpaved or fully failed road) are left empty and tagged `unpaved`, each confirmed by a second person and listed.
2. **Generate Roboflow version 2**: same preprocessing as v1, no augmentation, no rebalancing, tag `unpaved` filtered out. Version 1 stays frozen. Recommended: Nahida and Rimi also relabel the 100 test images blind; report test v1 (all 100, original labels) and test v2.
3. **Label-version experiment** (Naima, about 1 h GPU): notebook `Sylhet-v2-Relabel-Retrain` with the extra cell "3b" that removes from both versions any train/valid image missing from the other, so v1 and v2 are compared on identical images. YOLO11s fine-tuned from its Stage-1 RDD weights on v1 and on v2, seeds 0/1/2, evaluated on val v1, val v2, test v1, test v2, plus pothole recall/precision at confidence 0.25. Main comparison: each model on its own label version; cross scores expected to be lower (convention mismatch); a gain counts only if it exceeds the seed spread (about ±0.05). Per-class numbers are not comparable one-to-one because the class mix changes (more potholes, fewer Other, more empty images).
4. **Final benchmark on v2** (about 3 h GPU, shared across teammates): YOLOv8s, YOLO11s, YOLO11s-P2, YOLO26s and YOLO11s-P2-CA, each fine-tuned from its own Stage-1 RDD weights with identical settings (50 epochs, imgsz 640, batch 16, cosine schedule, optimizer auto, no oversampling, default cls), seeds 0/1/2, reported as mean ± sd. Set `TRAIN_VERSIONS = ("v2",)` in the notebook. Stage 1 is not re-run. YOLO11s-CA stays skipped.
5. In parallel, no GPU: dashcam recording (6–8 roads, GPX log, 2 roads test-only, about 200 fixed-interval test frames), then Modules 2 and 3 (about a week for both).

Standing rules: decisions on val only; test is "held-out", not "unseen"; 3+ seeds for any comparison; never quote confusion-matrix counts made at near-zero confidence; no promise of 70% mAP; every reported number must come out of a notebook that recomputes it from raw files; no API keys typed into notebooks (use Kaggle Secrets).

## Thesis dataset-cleaning table (fill from the notebook output)

| Step | Count |
|---|---|
| Images selected from BDRoad-Sense and annotated (v1) | 1,000 (700 / 200 / 100) |
| Near-duplicate training images removed | 3 |
| Images excluded as out of scope (tag `unpaved`), per split | from Cell 3b |
| Images whose labels changed v1 → v2, per split | from Cell 3 |
| Boxes per class, v1 → v2, per split | from Cell 3 |
| Empty images, v1 → v2, per split | from Cell 3 |

## Ground truth about the data (verified)

- Stage 1: `aliabdelmenam/rdd-2022`, India + Japan, 12,800 train / 2,722 val images, 4,855 val boxes, nc=5. Class 3 = "other corruption" = road-marking wear (29% of train boxes). India has only 61 transverse cracks in about 7,000 boxes (supports dropping D10).
- Stage 2: 1,000 images selected from the public BDRoad-Sense classification dataset (CC BY 4.0 per the team, Mendeley DOI 10.17632/z3nx8n396g.3, Data in Brief S2352340926004452); all boxes drawn manually by the team. Close-up handheld photos; mean box covers about 30% of the image.

| Split (v1) | Images | D00 | D20 | D40 | Other | Total |
|---|---|---|---|---|---|---|
| train | 700 (697 after removing 3 near-duplicates) | 34 | 151 | 116 | 449 | 750 |
| val | 200 | 9 | 43 | 39 | 131 | 222 |
| test (held-out) | 100 (27 with no boxes) | 5 | 21 | 18 | 70 | 114 |

- Source folders (train): minor_damage 326, major_damage 221, normal_road 65, manhole 46, speed_breaker 42. No source image in two splits; random per-image split cannot guarantee scene-level independence (limitation).

## Results so far

Stage 1 final-epoch val mAP@0.5 (single runs): YOLOv8s 0.565, YOLO11s 0.568, YOLO11s-P2 0.563, YOLO11s-P2-CA 0.567, YOLO26s 0.587.

Stage 2 on v1 labels, original single runs (val / test mAP@0.5): YOLOv8s 0.334 / 0.376; YOLO11s 0.389 / 0.371; YOLO11s-P2 0.398 / 0.380; YOLO26s 0.416 / 0.399; YOLO11s-P2-CA with oversampling + cls=1.2: 0.355 / 0.286.

Two-stage vs COCO-only, plain YOLO11s, v1 labels, seeds 0/1/2:

| Start | val mAP@0.5 mean ± sd (per seed) | test mAP@0.5 mean ± sd |
|---|---|---|
| COCO only | 0.336 ± 0.006 (0.331, 0.342, 0.335) | 0.280 ± 0.019 |
| RDD then Sylhet | 0.401 ± 0.049 (0.456, 0.361, 0.385) | 0.386 ± 0.024 |

Miss-type diagnostic (val, 222 boxes, YOLO11s): at confidence 0.25 — 80 found right class, 17 wrong class, 30 boxed differently, 95 nothing; at 0.05 — 133 / 19 / 39 / 31.

Annotator agreement (notebook `Inter-Annotator-Agreement`, output `agreement_all_rounds.csv`; F1, one-to-one box matching, same class, IoU 0.5, 60 val images per round):

| Round | Rimi vs Nahida (95% interval) | Alligator | Pothole | Other | Original vs Rimi | Original vs Nahida | One empty, other not (R vs N) |
|---|---|---|---|---|---|---|---|
| 1, before rulebook, blind (set A) | 0.57 (0.44–0.70) | 0.80 | 0.44 | 0.51 | 0.46 | 0.49 | 8 |
| 2, after calibration, same images (set A) | 0.98 (0.94–1.00) | 0.97 | 1.00 | 0.95 | 0.51 | 0.53 | 1 |
| 3, rulebook, fresh images (set B) | 0.93 (0.87–0.98) | 1.00 | 0.80 | 1.00 | 0.51 | 0.49 | 1 |

- Round 2 is a consensus check on images discussed in calibration; not evidence that the rulebook transfers. Round 3 is the test and passes the pre-set mark of 0.70.
- Round 3 details: no box given different classes by the two annotators; all six disputed images involve potholes (small extra pothole boxes, one hole on unpaved ground). Empty-or-not agreement: 59 of 60 images (Cohen's kappa about 0.96). Boxes drawn separately (corners differ by about 2% of the image).
- Agreement with the original labels stays near 0.5 in every round, and in round 3 the annotators and the original labels disagree on empty-or-not for 11–12 of 60 images: the rulebook is a different convention from v1, with more empty images and more potholes.
- Caveats for the thesis: the two annotators attended the same calibration session (agreement between trained team members, not with an outsider); the change is the effect of rulebook plus calibration together; close-up images with large damage; round-3 exports contain no longitudinal cracks. Record that round 3 was labelled separately, by whom and when.
- Re-scoring note: the round-3 Roboflow exports list only three classes, so class indices are shifted; always map classes by name from each export's data.yaml (the notebook does).

## What the results mean

- Two-stage transfer helps (every RDD-pretrained seed beats every COCO-only seed); magnitude uncertain. Stage 2 is therefore fine-tuning from Stage-1 weights, not training from scratch.
- Noise floor: identical setups give val mAP@0.5 from 0.36 to 0.46 across seeds; architecture differences so far are inside this.
- Label ceiling on v1: teammates reproduced the original labels at only 0.46–0.49 and each other at 0.57; the model at about 0.40 was close to that.
- With the rulebook, agreement on fresh images rose to 0.93: the labels were the bottleneck. Whether a model trained on v2 scores higher is still untested.
- Withdrawn claims: all earlier confusion-matrix figures ("72% drop", "+859 true positives", "89.7% TP rate"). optimizer=auto ignored lr0 (actual AdamW about 0.0011 / 0.00125).

## Decisions

- Two-stage (RDD then Sylhet) stays. Working baseline: plain YOLO11s, RDD-pretrained.
- Unpaved / fully failed road images: excluded from v2 (not kept as empty negatives), because they look like heavily ravelled asphalt that is labelled Other elsewhere, so keeping them as "no damage" would reintroduce conflicting labels; they are also outside the stated scope (asphalt damage). Uniformly worn but paved roads stay as empty images. Earlier advice to keep unpaved images as empty is superseded.
- P2-CA is included in the final benchmark with the same settings as every other model, so the attention result is reported fairly whatever it is. YOLO11s-CA: skipped. CoordAtt in YOLOv8s / YOLO26s: dropped.
- "70%": 4-class mAP@0.5 stays primary; not promised; use the agreement figures in the supervisor conversation, plus pothole recall/precision at confidence 0.25.

## Document-level items

- Proposal deviations to document: no D10, no manhole/speed-breaker classes (used as background examples), new Other class, 1,000 images instead of 200–300, YOLO26s and CoordAtt added, dataset relabelled to v2 under a written rulebook, unpaved images excluded.
- Team: Naima Rahman, Nahida, Rimi. Naima — v8s, 11s, P2, P2-CA runs and all diagnostics; Nahida — YOLO26s, agreement annotation; Rimi — annotation, help with YOLOv8s baseline, agreement annotation; original annotation and relabelling by all three.
- Proposal reference 1 (Arya et al.) should read Automation in Construction 132 (2021) 103935. RDD2022: Geoscience Data Journal 11(4), 2024, doi 10.1002/gdj3.260.
- Paper summary sheet: most 89–99% figures are not comparable with 4-class detection mAP. "SEA-YOLOv8 63.2%" and "RDD-YOLO 62.5%" are unverified.
