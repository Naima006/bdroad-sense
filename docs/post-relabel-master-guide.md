# Post-relabelling master guide — BDRoad-Sense-Sylhet

Written 2026-11-16. This guide is self-contained. It replaces steps 3 and 4 of `experiment-status.md` and the earlier notebook `Sylhet-v2-Relabel-Retrain`; use this guide and its notebook from now on.

## 1. The plan in five lines

1. Relabel train and valid with the rulebook, generate Roboflow **version 2**.
2. **Experiment 1** (Naima): fine-tune YOLO11s on version 1 and on version 2, three seeds each. Question: did relabelling help?
3. **Experiment 2** (Nahida and Rimi): fine-tune the other four models on version 2, three seeds each. YOLO11s on version 2 comes from Experiment 1, so nobody re-runs it.
4. **Final tables** (Naima): combine the three result files into the thesis tables.
5. Every model is **fine-tuned from its own Stage-1 RDD-2022 weights**. Stage 1 is not re-run.

One notebook, `Sylhet-v2-Experiments`, does Experiments 1 and 2. You change only the SETTINGS block at the top of Cell 1.

## 2. Before anyone opens Kaggle

- [ ] Relabelling finished; out-of-scope images left empty and tagged `unpaved`; shared list of tagged images kept.
- [ ] Roboflow version 2 generated: same preprocessing as version 1, no augmentation, **no Rebalance**, "Filter by Tag" excluding `unpaved`. Note the version number Roboflow shows.
- [ ] Version 1 not deleted.
- [ ] The old Roboflow API key (the one that was typed into a notebook) has been regenerated.
- [ ] Each of you has a Kaggle secret named `ROBOFLOW_API_KEY` in your **own** Kaggle account, holding your own Roboflow private API key. All three of you are members of the Roboflow workspace, so each key can download the dataset.
- [ ] Stage-1 weights are reachable from the account that needs them (see the table below). To share a private Kaggle dataset: open it → Settings → Sharing → add your teammates as collaborators.

## 3. Who runs what

| Person | SETTINGS in Cell 1 | Inputs to attach | Roughly |
|---|---|---|---|
| **Naima** | `EXPERIMENT = 1` | `stage1-rdd-weights` (must contain the plain YOLO11s Stage-1 weights) | 1 hour GPU |
| **Nahida** | `EXPERIMENT = 2`, `MY_MODELS = ["YOLOv8s", "YOLO26s"]` | the dataset(s) holding the YOLOv8s and YOLO26s Stage-1 weights | 1 hour GPU |
| **Rimi** | `EXPERIMENT = 2`, `MY_MODELS = ["YOLO11s-P2", "YOLO11s-P2-CA"]` | `stage1-rdd-weights` (contains `yolo11s_p2_ca_rdd2022_best.pt` and the P2 weights) | 1.5–2 hours GPU |

Times are estimates from your earlier runs (about 9 minutes per YOLO11s run, longer for the P2 models).

**About the Stage-1 file names.** I never saw the exact file names of four of the five Stage-1 weight files, so they are not typed into the code. Cell 4 finds them automatically: it looks at every `.pt` file you attached, matches the model name in the file or folder name, and keeps only files that contain 5 classes (Stage-1 weights have 5, Sylhet weights have 4). It prints the file it chose for each model. If it cannot decide, it stops with a message telling you exactly what to type into `OVERRIDE`.

## 4. Kaggle setup (same for all three)

1. Download `Sylhet-v2-Experiments.ipynb` from the chat (or build it by pasting the six cells from section 5 in order).
2. On kaggle.com: **Create → New Notebook → File → Import Notebook** → upload the file. Check the name is `Sylhet-v2-Experiments`.
3. Right panel → **Session options**: Accelerator **GPU T4 x2**, Internet **On**.
4. Right panel → **+ Add Input** → attach your Stage-1 weights dataset(s) from the table above. Do not attach any Sylhet (Stage-2) weights.
5. Top menu → **Add-ons → Secrets** → tick `ROBOFLOW_API_KEY` for this notebook.
6. Edit the SETTINGS block in Cell 1 for your row of the table. Set `V2_NUMBER` to the version number Roboflow showed.
7. Run Cells 1 to 4 by hand first (about 3 minutes) and check their output against section 6.
8. If the checks pass: **Save Version → Save & Run All (Commit)**. It then runs on Kaggle's side and you can close the browser.
9. When it finishes: open the notebook's saved version → **Output** tab → download the files in section 8.

## 5. The notebook, cell by cell

### Cell 1 — Settings and install

```python
# ===================== SETTINGS: the only lines anyone edits =====================
EXPERIMENT = 1              # 1 = label check: YOLO11s on v1 and on v2   |   2 = final benchmark: your models on v2 only
MY_MODELS  = ["YOLOv8s", "YOLO26s"]   # used only when EXPERIMENT = 2.  Nahida: ["YOLOv8s", "YOLO26s"]   Rimi: ["YOLO11s-P2", "YOLO11s-P2-CA"]
V2_NUMBER  = 2              # Roboflow version number of the relabelled dataset (change only if Roboflow shows another number)
EXCLUDE    = []             # leave empty if you used "Filter by Tag" in Roboflow. Otherwise list the unpaved images,
                            # e.g. ["train_major_damage_0306", "train_minor_damage_0503"]  (names as in relabel_worklist.csv)
OVERRIDE   = {}             # leave empty unless Cell 4 tells you to fill it, e.g. {"YOLO26s": "exact_file_name.pt"}
SEEDS      = [0, 1, 2]
# ==================================================================================

!pip install -q ultralytics==8.4.211 roboflow
import ultralytics, torch
print("Ultralytics:", ultralytics.__version__, "| torch:", torch.__version__, "| GPU:", torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU is off: set Accelerator to GPU T4 x2 in the right panel"
MODELS = ["YOLO11s"] if EXPERIMENT == 1 else list(MY_MODELS)
TRAIN_VERSIONS = ("v1", "v2") if EXPERIMENT == 1 else ("v2",)
print("Experiment", EXPERIMENT, "| models:", MODELS, "| training on:", TRAIN_VERSIONS, "| seeds:", SEEDS)
```

### Cell 2 — Download both label versions from Roboflow

```python
from kaggle_secrets import UserSecretsClient
from roboflow import Roboflow

project = Roboflow(api_key=UserSecretsClient().get_secret("ROBOFLOW_API_KEY")) \
    .workspace("naimas-workspace-zwjj9").project("bdroad-sense-sylhet")
project.version(1).download("yolov8", location="/kaggle/working/raw_v1")
project.version(V2_NUMBER).download("yolov8", location="/kaggle/working/raw_v2")
```

### Cell 3 — Build clean copies, remove unpaved images and near-duplicates, print the dataset-cleaning table

```python
import os, glob, shutil, yaml, re
import numpy as np, pandas as pd
from PIL import Image

TARGET = ["D00_Longitudinal_Crack", "D20_Alligator_Crack", "D40_Pothole", "Other_Surface_Damage"]
KEYS, SHORT = ["d00", "d20", "d40", "other"], ["D00", "D20", "D40", "Other"]
SPLITS = ("train", "valid", "test")
ROOT = {"v1": "/kaggle/working/clean_v1", "v2": "/kaggle/working/clean_v2"}

def base(path): return re.sub(r"_(jpg|jpeg|png)\.rf\..*$", "", os.path.basename(path), flags=re.I)
def label_of(img): return os.path.splitext(img.replace("/images/", "/labels/"))[0] + ".txt"
def images(v, split): return sorted(glob.glob(f"{ROOT[v]}/{split}/images/*"))
def remove(img):
    os.remove(img)
    if os.path.exists(label_of(img)): os.remove(label_of(img))

def build_clean(raw, clean):
    """Copy a Roboflow export and rewrite class numbers by class NAME, so the order is always D00, D20, D40, Other."""
    names = yaml.safe_load(open(f"{raw}/data.yaml"))["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    remap = {int(i): n for i, name in names.items() for n, k in enumerate(KEYS) if k in str(name).lower()}
    assert remap, f"No known class names in {raw}/data.yaml: {names}"
    print(f"{raw}: classes {names} -> mapped {remap}")
    if os.path.exists(clean): shutil.rmtree(clean)
    for split in SPLITS:
        shutil.copytree(f"{raw}/{split}/images", f"{clean}/{split}/images")
        os.makedirs(f"{clean}/{split}/labels")
        for lf in glob.glob(f"{raw}/{split}/labels/*.txt"):
            out = [" ".join([str(remap[int(p[0])])] + p[1:5]) for p in (l.split() for l in open(lf))
                   if len(p) >= 5 and int(p[0]) in remap]
            open(f"{clean}/{split}/labels/{os.path.basename(lf)}", "w").write("\n".join(out))
    yaml.safe_dump({"path": clean, "train": "train/images", "val": "valid/images", "test": "test/images",
                    "names": dict(enumerate(TARGET))}, open(f"{clean}/data.yaml", "w"), sort_keys=False)

build_clean("/kaggle/working/raw_v1", ROOT["v1"])
build_clean("/kaggle/working/raw_v2", ROOT["v2"])

# --- 1. Out-of-scope (unpaved) images: remove from train/valid of BOTH versions so v1 and v2 hold the same images ---
excluded = []
for split in ("train", "valid"):
    f = {v: {base(p): p for p in images(v, split)} for v in ROOT}
    drop = (set(f["v1"]) ^ set(f["v2"])) | (set(EXCLUDE) & (set(f["v1"]) | set(f["v2"])))
    assert len(drop) < 0.2 * len(f["v1"]), (f"{split}: {len(drop)} images differ between v1 and v2. That is too many to be "
        "unpaved images. Check that version 2 was generated WITHOUT 'Rebalance' and that V2_NUMBER is right.")
    for v in ROOT:
        for name in drop & set(f[v]): remove(f[v][name])
    excluded += [{"split": split, "image": name} for name in sorted(drop)]
for p in images("v2", "test"):                       # test v1 is never touched; test v2 only loses listed unpaved images
    if base(p) in set(EXCLUDE):
        remove(p); excluded.append({"split": "test (v2 only)", "image": base(p)})
pd.DataFrame(excluded, columns=["split", "image"]).to_csv("/kaggle/working/excluded_images.csv", index=False)

# --- 2. Near-duplicate training images (same scene also in valid/test): remove from train of both versions ---
def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((9, 8)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()
tr = images("v1", "train"); H_tr = np.stack([dhash(p) for p in tr]); dup = set()
for other in ("valid", "test"):
    H_o = np.stack([dhash(p) for p in images("v1", other)])
    dup |= {base(tr[i]) for i in np.unique(np.argwhere((H_tr[:, None, :] != H_o[None, :, :]).sum(-1) <= 6)[:, 0])}
for v in ROOT:
    for p in images(v, "train"):
        if base(p) in dup: remove(p)
print("Near-duplicate training images removed from both versions:", sorted(dup))

# --- 3. Dataset-cleaning table for the thesis ---
def read(v, split):
    out = {}
    for img in images(v, split):
        rows = [l.split() for l in open(label_of(img)) if l.strip()] if os.path.exists(label_of(img)) else []
        out[base(img)] = sorted((int(r[0]),) + tuple(round(float(x), 3) for x in r[1:5]) for r in rows)
    return out
def class_counts(d): return np.bincount(np.array([r[0] for rows in d.values() for r in rows], dtype=int), minlength=4)

table = []
for split in SPLITS:
    a, b = read("v1", split), read("v2", split)
    row = {"split": split, "images v1": len(a), "images v2": len(b),
           "excluded as unpaved": sum(e["split"].startswith(split) for e in excluded),
           "images with changed labels": sum(a[k] != b[k] for k in set(a) & set(b)),
           "empty images v1": sum(not r for r in a.values()), "empty images v2": sum(not r for r in b.values())}
    for c in range(4):
        row[f"{SHORT[c]} v1"], row[f"{SHORT[c]} v2"] = int(class_counts(a)[c]), int(class_counts(b)[c])
    table.append(row)
    if split == "test":
        assert class_counts(a).tolist() == [5, 21, 18, 70], f"Test v1 class counts changed: {class_counts(a).tolist()} (expected 5/21/18/70)"
        TEST_RELABELLED = row["images with changed labels"] > 0 or len(a) != len(b)
cleaning = pd.DataFrame(table)
cleaning.to_csv("/kaggle/working/dataset_cleaning_table.csv", index=False)
pd.set_option("display.max_columns", None, "display.width", 250)
print(cleaning.T.to_string(header=False))
print("\nNear-duplicates removed from train:", len(dup), "| Test set relabelled in v2:", TEST_RELABELLED)
for split in ("train", "valid"):
    assert [base(p) for p in images("v1", split)] == [base(p) for p in images("v2", split)], f"{split}: v1 and v2 image lists differ"
print("Check passed: v1 and v2 contain exactly the same train and valid images.")
```

### Cell 4 — Coordinate Attention code and automatic Stage-1 weight finder

```python
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn import modules, tasks

# --- Coordinate Attention: must be defined before any P2-CA weights are opened (same code as the Stage-1 notebook) ---
class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)
    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)
    def forward(self, x):
        return x * self.sigmoid(x)

class CoordAtt(nn.Module):
    def __init__(self, c1=64, c2=None, reduction=32):
        super().__init__()
        channels = c1
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return identity * self.conv_w(x_w).sigmoid() * self.conv_h(x_h).sigmoid()

for mod in (modules, tasks):
    for cls in (h_sigmoid, h_swish, CoordAtt):
        setattr(mod, cls.__name__, cls)

# --- Find each model's Stage-1 (RDD-2022) weights automatically among the attached inputs ---
def has_ca(p): return bool(re.search(r"(^|[_\-/])ca([_\-/.]|$)", p))
def is11(p):   return bool(re.search(r"yolo[_\-]?v?11", p))
RULES = {
    "YOLOv8s":       lambda p: bool(re.search(r"yolo[_\-]?v?8", p)),
    "YOLO11s":       lambda p: is11(p) and "p2" not in p and not has_ca(p),
    "YOLO11s-P2":    lambda p: is11(p) and "p2" in p and not has_ca(p),
    "YOLO11s-P2-CA": lambda p: is11(p) and "p2" in p and has_ca(p),
    "YOLO26s":       lambda p: bool(re.search(r"yolo[_\-]?v?26", p)),
}
ALL_PT = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True))
print("Weight files in the attached inputs:")
for p in ALL_PT: print("   ", os.path.relpath(p, "/kaggle/input"))

def n_classes(path):
    try: return len(YOLO(path).names)
    except Exception as e:
        print("    could not open", os.path.basename(path), "->", str(e)[:120]); return -1

def find_stage1(model):
    if model in OVERRIDE:
        hits = glob.glob(f"/kaggle/input/**/{OVERRIDE[model]}", recursive=True)
        assert hits, f"OVERRIDE file for {model} not found: {OVERRIDE[model]}"
        return hits[0]
    cands = [p for p in ALL_PT if RULES[model](os.path.relpath(p, "/kaggle/input").lower())
             and not re.search(r"sylhet|stage[_\-]?2|coco", p.lower())]
    cands = [p for p in cands if n_classes(p) == 5]          # Stage-1 weights have 5 classes; Sylhet weights have 4
    best = [p for p in cands if "best" in os.path.basename(p).lower()] or cands
    if len(best) != 1:
        raise SystemExit(f"\nSTOP: could not pick the Stage-1 weights for {model} automatically "
                         f"({len(best)} candidates: {[os.path.basename(p) for p in best]}).\n"
                         f"Fix: look at the list printed above, then in Cell 1 set  OVERRIDE = {{\"{model}\": \"the_exact_file_name.pt\"}}  and run all again.\n"
                         f"If the list has no Stage-1 file for {model}, attach the dataset that contains it with '+ Add Input'.")
    return best[0]

WEIGHTS = {m: find_stage1(m) for m in MODELS}
print("\nStage-1 weights that will be used (CHECK THIS before leaving the notebook to run):")
for m, p in WEIGHTS.items(): print(f"    {m:14s} <- {os.path.relpath(p, '/kaggle/input')}   ({n_classes(p)} classes)")
```

### Cell 5 — Fine-tune and evaluate (the long step)

```python
PROJ, rows = "/kaggle/working/runs", []
os.makedirs("/kaggle/working/best_weights", exist_ok=True); os.makedirs("/kaggle/working/training_logs", exist_ok=True)
RESULT_FILE = f"/kaggle/working/results_exp{EXPERIMENT}_{'_'.join(MODELS)}.csv"

for model_name in MODELS:
    for train_v in TRAIN_VERSIONS:
        for seed in SEEDS:
            run = f"{model_name}_train-{train_v}_seed{seed}"
            best = f"{PROJ}/{run}/weights/best.pt"
            if not os.path.exists(best):
                # Fine-tuning from Stage-1 weights. Identical settings for every model: no oversampling, default loss weights.
                YOLO(WEIGHTS[model_name]).train(data=f"{ROOT[train_v]}/data.yaml", epochs=50, imgsz=640, batch=16,
                                                cos_lr=True, seed=seed, deterministic=True, device=0, workers=4,
                                                project=PROJ, name=run, exist_ok=True, plots=False)
            shutil.copy(best, f"/kaggle/working/best_weights/{run}.pt")
            shutil.copy(f"{PROJ}/{run}/results.csv", f"/kaggle/working/training_logs/{run}_results.csv")
            for eval_v in ("v1", "v2"):
                for split in ("val", "test"):
                    common = dict(data=f"{ROOT[eval_v]}/data.yaml", split=split, imgsz=640, batch=16, iou=0.7,
                                  device=0, verbose=False, project=PROJ, exist_ok=True)
                    m = YOLO(best).val(conf=0.001, plots=False, name=f"{run}_{split}-{eval_v}_map", **common)   # standard mAP
                    row = {"model": model_name, "trained_on": train_v, "seed": seed, "eval_set": f"{split}_{eval_v}",
                           "mAP50": m.box.map50, "mAP50-95": m.box.map}
                    for i, cid in enumerate(m.box.ap_class_index):
                        row[f"AP50_{SHORT[int(cid)]}"] = m.box.ap50[i]
                    m2 = YOLO(best).val(conf=0.25, plots=True, name=f"{run}_{split}-{eval_v}_conf25", **common)  # alert threshold
                    M = np.asarray(m2.confusion_matrix.matrix)          # rows = predicted, columns = true, last = background
                    row["pothole_recall@.25"] = M[2, 2] / M[:, 2].sum() if M[:, 2].sum() else np.nan
                    row["pothole_precision@.25"] = M[2, 2] / M[2, :].sum() if M[2, :].sum() else np.nan
                    row["correct@.25"], row["missed@.25"] = int(np.trace(M[:4, :4])), int(M[4, :4].sum())
                    row["false_alarms@.25"] = int(M[:4, 4].sum())
                    rows.append(row)
            pd.DataFrame(rows).round(4).to_csv(RESULT_FILE, index=False)        # saved after every run
            print(f"=== finished {run} ===")
print("All runs finished. Results saved to", RESULT_FILE)
```

### Cell 6 — Thesis tables (also the whole of `Sylhet-v2-Final-Tables`)

```python
import os, glob
import numpy as np, pandas as pd
pd.set_option("display.max_columns", None, "display.width", 250)

# Builds the thesis tables from every results file it can find: this notebook's own, plus any attached as input
files = sorted(set(glob.glob("/kaggle/working/results_exp*.csv") + glob.glob("/kaggle/input/**/results_exp*.csv", recursive=True)))
print("Result files used:", [os.path.basename(f) for f in files])
res = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["model", "trained_on", "seed", "eval_set"])
METRICS = ["mAP50", "mAP50-95", "AP50_D00", "AP50_D20", "AP50_D40", "AP50_Other", "pothole_recall@.25", "pothole_precision@.25"]
METRICS = [c for c in METRICS if c in res.columns]

g = res.groupby(["model", "trained_on", "eval_set"])
long = g[METRICS].agg(["mean", "std"]).round(3)
long.columns = [f"{a} {b}" for a, b in long.columns]
long.insert(0, "seeds", g["seed"].nunique())
long.to_csv("/kaggle/working/all_results_mean_sd.csv")

def pm(df, metric):                                   # "0.412 ± 0.031" strings, one row per model
    s = df.groupby(["model", "eval_set"])[metric].agg(["mean", "std"])
    return (s["mean"].map("{:.3f}".format) + " ± " + s["std"].map("{:.3f}".format)).unstack("eval_set")

y = res[res.model == "YOLO11s"]
if {"v1", "v2"} <= set(y.trained_on):
    a = y[(y.trained_on == "v1") & (y.eval_set == "val_v1")]["mAP50"]
    b = y[(y.trained_on == "v2") & (y.eval_set == "val_v2")]["mAP50"]
    print("\n=== EXPERIMENT 1: did relabelling help? (YOLO11s, each model scored on its own label version, validation) ===")
    print(f"trained and scored on v1: {a.mean():.3f} ± {a.std():.3f}   per seed {a.round(3).tolist()}")
    print(f"trained and scored on v2: {b.mean():.3f} ± {b.std():.3f}   per seed {b.round(3).tolist()}")
    print(f"difference: {b.mean() - a.mean():+.3f}   | larger seed spread: {max(a.std(), b.std()):.3f}"
          f"   | every v2 seed above every v1 seed: {b.min() > a.max()}")
    exp1 = y.groupby(["trained_on", "eval_set"])[METRICS].agg(["mean", "std"]).round(3)
    print("\nAll combinations (cross scores are expected to be lower):")
    print(exp1[["mAP50", "mAP50-95"]].to_string())
    exp1.to_csv("/kaggle/working/experiment1_v1_vs_v2.csv")

v2 = res[(res.trained_on == "v2") & (res.eval_set != "val_v1")]
if len(v2):
    print("\n=== EXPERIMENT 2: benchmark, models fine-tuned on v2 (mean ± spread over seeds) ===")
    print("seeds per model:", v2.groupby("model")["seed"].nunique().to_dict())
    bench = pd.concat({m: pm(v2, m) for m in ["mAP50", "mAP50-95", "pothole_recall@.25", "pothole_precision@.25"] if m in METRICS}, axis=1)
    print(bench.to_string())
    bench.to_csv("/kaggle/working/benchmark_table_v2.csv")
    print("\nPer-class AP@0.5 on val_v2:")
    print(pd.concat({m: pm(v2[v2.eval_set == "val_v2"], m) for m in METRICS if m.startswith("AP50_")}, axis=1).to_string())
```

## 6. What you should see, and what to do if you don't

**Cell 1** prints the Ultralytics version, `GPU: True`, and your experiment, models and seeds.
- If pip says version `8.4.211` cannot be found: remove `==8.4.211` from the pip line. Then all three of you must check that Cell 1 prints the **same** Ultralytics version, and write that version in the thesis.

**Cell 2** downloads two folders. An authentication error means the secret is missing, not ticked, or holds the old key.

**Cell 3** prints the class mapping for each version, the near-duplicates removed (expected: 3), then the dataset-cleaning table, then `Check passed`.
- `excluded as unpaved` should be a small number, the same as your shared list of tagged images.
- `images with changed labels` should be large for train and valid, and 0 for test unless you relabelled the test set.
- Error "too many to be unpaved images": version 2 was generated with Rebalance, or `V2_NUMBER` is wrong. Regenerate or fix the number.
- Error "Test v1 class counts changed": version 1 was edited. Stop and sort that out before training anything.

**Cell 4** lists every weight file it can see, then prints one line per model, for example `YOLO11s <- stage1-rdd-weights/....pt (5 classes)`.
- **Read these lines.** Each model must point at its own RDD-2022 Stage-1 file.
- If it stops with "could not pick the Stage-1 weights", follow the message: copy the right file name from the printed list into `OVERRIDE` in Cell 1, for example `OVERRIDE = {"YOLO26s": "best.pt"}`, and run all again.

**Cell 5** trains. It prints `=== finished <run> ===` after each run and saves the results file after every run, so a crash loses at most one run.
- Experiment 1: 6 runs. Experiment 2: 3 runs per model.
- If YOLO11s-P2 or YOLO11s-P2-CA fails while loading with an error naming `CoordAtt`, check that Cell 4 ran before Cell 5.
- "CUDA out of memory": change `batch=16` to `batch=8` in Cell 5. Then every model in the benchmark must use 8, so tell the others.

**Cell 6** prints the tables from whatever results exist in that notebook.

## 7. Final tables (Naima, no GPU, 2 minutes)

1. Collect three files: your own `results_exp1_YOLO11s.csv`, Nahida's `results_exp2_YOLOv8s_YOLO26s.csv`, Rimi's `results_exp2_YOLO11s-P2_YOLO11s-P2-CA.csv`.
2. Kaggle → **Create → New Dataset** → upload the three CSV files (not zipped) → title `v2-results`.
3. Import `Sylhet-v2-Final-Tables.ipynb` (it is Cell 6 on its own). Accelerator None. **+ Add Input → `v2-results`**. Run All.
4. Check the line `seeds per model`: every one of the five models must show 3.
5. Download `benchmark_table_v2.csv`, `experiment1_v1_vs_v2.csv` and `all_results_mean_sd.csv`.

## 8. Download checklist

From **each** run of `Sylhet-v2-Experiments` (Output tab, under `/kaggle/working/`):

| File | Used for |
|---|---|
| `results_exp1_YOLO11s.csv` or `results_exp2_<models>.csv` | The raw numbers; needed for the final tables. **Most important file.** |
| `dataset_cleaning_table.csv` | Thesis dataset-cleaning table (Naima's copy is enough; all three should be identical) |
| `excluded_images.csv` | List of images excluded as unpaved |
| `best_weights/` (one `.pt` per run) | Module 2 will load one of these; also your proof of training |
| `training_logs/` (one `results.csv` per run) | Training-curve figures |
| `runs/<run>_val-v2_conf25/confusion_matrix.png` and `confusion_matrix_normalized.png` | Confusion-matrix figures at confidence 0.25 (the only kind you may quote counts from) |

From `Sylhet-v2-Final-Tables`: `benchmark_table_v2.csv`, `experiment1_v1_vs_v2.csv`, `all_results_mean_sd.csv`.

Also keep, from earlier work: `agreement_all_rounds.csv` and the three disputed-image pictures, `unified_eval_summary.csv`, `seed_runs_all.csv`, `relabel_worklist.csv`.

Download the same day. Kaggle keeps the output of saved versions, but an interactive session's files are lost when it stops.

## 9. How to read the results (fixed before seeing them)

**Experiment 1.** Cell 6 prints two lines: YOLO11s trained and scored on v1, and trained and scored on v2 (validation, mAP@0.5).
- Relabelling helped **if** the v2 number is higher by more than the seed spread printed next to it. "Every v2 seed above every v1 seed: True" is strong support.
- If the difference is inside the spread, say so: the labels are now consistent (agreement 0.93) but the model's score did not measurably change.
- Cross scores (trained on v1, scored on v2, and the reverse) are expected to be lower. That shows the two versions follow different box rules; it is not a failure.
- `test_v1` is the original held-out number. A v2-trained model may drop on it for the same reason. `test_v2` equals `test_v1` unless you relabelled the test set.
- Per-class numbers on v1 and v2 are not directly comparable, because the classes themselves changed (more potholes, fewer Other, more empty images).

**Experiment 2.** One row per model, mean ± spread over three seeds.
- Two models differ only if the gap between their means is clearly larger than their spreads. Otherwise write "no measurable difference".
- A table in which no model clearly wins is an acceptable thesis result. Report it as it is.
- For Module 2, pick the model with the best validation result on v2; if they are tied, pick the fastest. Do not pick using the test set.

**What not to do.** Do not re-run with new seeds until one looks better. Do not tune anything on the test set. Do not report the best seed; report mean ± spread. Do not quote the 70% target as met unless the 4-class mAP@0.5 says so.

## 10. Wording for the thesis

- Stage 2 is **fine-tuning** from RDD-2022 Stage-1 weights. Settings for every model: 50 epochs, image size 640, batch 16, cosine learning-rate schedule, Ultralytics automatic optimizer (AdamW; the `lr0` value is ignored), default augmentation, no oversampling, default loss weights, seeds 0, 1, 2.
- Version 2 = version 1 relabelled under the written rulebook (v1.2), minus images excluded as out of scope (unpaved), minus 3 near-duplicate training images. Counts come from `dataset_cleaning_table.csv`.
- State the Ultralytics version printed by Cell 1.
