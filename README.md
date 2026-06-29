# Walkaround-AI — Automated Pre-Flight Visual Inspection (Cessna 172)

Video of a walkaround in → zone coverage, presence/absence checks, per-part
anomaly detection, and a generated inspection report out.

**Architecture (one model, layered logic — deliberately DRY):**

```
                       ┌─────────────────────────────────────────┐
 synthetic data ──┐    │  ONE YOLOv8-seg model                   │
 (BlenderProc)    ├──> │  classes = parts + items + hazards      │──┐
 real data ───────┘    └─────────────────────────────────────────┘  │
 (YouTube+SAM)                                                      v
                  ┌──────────────┬──────────────────┬───────────────────────┐
                  │ CoverageTracker│ presence rules │ PatchCore per part    │
                  │ (zones, video) │ (items/hazards)│ (anomalib, unsuperv.) │
                  └──────────────┴──────────────────┴───────────────────────┘
                                        │
                              checklist evaluation (schema-driven)
                                        │
                              VLM report (Anthropic API / template)
```

`configs/schema.yaml` is the **single source of truth** — classes, zones,
checklist, thresholds. Change behavior there, not in code.

---

## 0. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install blenderproc            # separate on purpose, see requirements.txt
pytest tests/ -v                   # 28 tests must pass before you touch anything
```

GPU: everything trains on a single 8-16 GB GPU or Colab. BlenderProc renders
fine on CPU (slower) — run it overnight or split seeds across team machines.

---

## 1. ⚠️ Version-check ritual (do this FIRST, one person, 1 hour)

This repo pins library *minimums*, but `anomalib` and `transformers` APIs move.
Before the team builds on top, one person runs each stage on 5 images and fixes
any renamed imports. Budget an hour, save the team a week.

---

## 2. Track 1 — Synthetic data (the backbone)

### 2.1 Get a Cessna 172 model (1 person, ~half a day incl. search)
Look on Sketchfab / BlenderKit / Free3D for a **free Cessna 172** model
(filter: downloadable, .blend or .glb/.gltf). Quality bar: separate meshes or
at least separable geometry for wings/prop/gear — inspect before committing.
Save as `assets/cessna172.blend`. **Check the license allows academic use and
note it in your project report.**

### 2.2 One-time mesh renaming (1 person, 1-2 hours, THE critical manual job)
Open in Blender. For each part in `configs/schema.yaml` → `parts`, select the
mesh(es), rename to exactly the schema name (`wing_left`, `pitot_tube`, ...).
If a part is fused into a bigger mesh: Edit Mode → select faces → `P` →
"Selection" to separate, then rename. Missing parts are warned at render time.

### 2.3 Calibrate item attachment points (30 min)
In Blender, place the 3D cursor on each attachment spot (pitot tube tip, wheel
base, ...), copy coordinates into `ATTACH` in `src/datagen/generate_synthetic.py`.

### 2.4 Generate
```bash
blenderproc run src/datagen/generate_synthetic.py -- --n_images 200 --out data/synthetic/smoke   # smoke test
blenderproc run src/datagen/generate_synthetic.py -- --n_images 5000 --out data/synthetic/run01 --seed 1
# parallelize: different --seed + --out per machine, merge later
```
Output: images + `coco_annotations.json` + `scene_states.json` (ground truth
of which items were present — your presence-detection eval labels for free).

---

## 3. Track 2 — Real data (YouTube + your phones)

### 3.1 YouTube (2 people, ~2 days incl. correction)
1. Fill `data/real/videos/urls.txt` (search guidance inside the file).
   20-30 videos, different channels/aircraft/airports.
2. `python src/collect/download_videos.py` then `--extract`
   (auto-drops blurry + near-duplicate frames).
3. Auto-label: `python src/collect/autolabel.py --limit 300`
   (start with 300 frames; tune `PROMPTS` if a class misses badly).
4. Import `data/real/labeled/auto_coco.json` into **CVAT** (or Label Studio),
   **correct** boxes/masks/left-right sides, export as
   `data/real/labeled/corrected_coco.json`.

**Legal note:** frames from YouTube are fine to *train/evaluate* for an academic
project, but do **not** redistribute them as a public dataset. If you publish a
dataset, publish the synthetic one + your own photos only.

### 3.2 Your own footage (whole team, 1 airport visit)
This is your money data — schedule it early, weather can delay it:
- Contact a local flight school / aero club; ask to film a walkaround of a
  parked trainer (10 minutes of their time, explain it's a university project).
- Film: 2-3 full continuous walkarounds per phone (1080p, eye height, 2-4 m
  from aircraft, slow steady pace), **plus staged states**: pitot cover ON then
  OFF, chocks IN then OUT, tow bar attached then removed, tie-downs on/off.
- Also photograph close-ups of every part in schema → these become healthy
  anomaly patches.
- This footage = your held-out **test set** and demo video. Never train on it.

### 3.3 Hazard compositing (1 person, ~half a day)
You can't stage a fuel leak or wing ice — manufacture the positives:
1. Collect 20-40 transparent-background PNG cutouts per hazard class into
   `assets/hazard_cutouts/{fluid_puddle,ice_frost,fod_debris}/` (own photos of
   parking-lot oil stains / freezer frost, or CC0 images; cut out in GIMP).
2. ```bash
   python src/datagen/composite_hazards.py --frames data/real/frames \
       --weights models/seg_synth/weights/best.pt   # weights enable ice-on-wing
   python src/train/train_seg.py convert --coco data/composited/coco_annotations.json --name composited01
   ```
   Puddles/FOD go on the ground band; ice is alpha-clipped inside detected wing
   masks. ~40% of frames get hazards (negatives matter as much as positives).

---

## 4. Track 3 — Segmentation model

```bash
python src/train/train_seg.py convert --coco data/synthetic/run01/coco_annotations.json --name synth01
python src/train/train_seg.py train   --dataset synth01 --epochs 80 --run seg_synth
python src/train/train_seg.py convert --coco data/real/labeled/corrected_coco.json --name real01
# THE sim-to-real number (synthetic-only model on real data) — report this:
python src/train/train_seg.py eval    --dataset real01 --weights models/seg_synth/weights/best.pt
# close the gap:
python src/train/train_seg.py train   --dataset real01 --weights models/seg_synth/weights/best.pt --epochs 30 --lr 1e-4 --run seg_real
python src/train/train_seg.py eval    --dataset real01 --weights models/seg_real/weights/best.pt
```
Note `fliplr=0` in training — horizontal flip would corrupt left/right classes.
The synthetic-only vs fine-tuned table **is** your headline experiment.

## 5. Track 4 — Anomaly detection

```bash
python src/anomaly/anomaly.py extract --images data/real/frames --weights models/seg_real/weights/best.pt
# SORT data/patches/<part>/unsorted -> good/ (healthy only!) and defect/
python src/anomaly/anomaly.py train
```
Sorting discipline matters: one damaged patch inside `good/` poisons that
part's memory bank. Two-person review for each part folder.

Then **calibrate per-part thresholds + get your AUROC table** (defect/ patches
are never used in training, so this is a legitimate held-out eval):
```bash
python src/eval/calibrate_anomaly.py
```
Writes `models/anomaly/thresholds.yaml` (pipeline auto-loads it; schema's
`score_threshold` is only the fallback). Parts with <10 defect patches are
flagged — collect more before trusting their numbers.

## 6. Track 5+6+7 — End-to-end

```bash
export ANTHROPIC_API_KEY=...        # optional; template fallback without it
python src/pipeline/run_inspection.py --video my_walkaround.mp4 \
    --weights models/seg_real/weights/best.pt --report
# or on a folder of photos instead of video:
python src/pipeline/run_inspection.py --images data/my_photos/ \
    --weights models/seg_real/weights/best.pt --report
```
Outputs `outputs/<source>_findings.json` + `_report.md`.

## 6b. Demo app (defense day)

```bash
streamlit run demo/app.py
```
Upload a video or a batch of photos → live checklist, coverage %, anomaly
scores, generated report, downloadable findings JSON. Degrades gracefully:
no anomaly models → presence-only checklist; no API key → template report.

---

## 7. Team split (parallel tracks)

| Track | What | People | Depends on |
|---|---|---|---|
| 1 | 3D model prep + BlenderProc datagen | 2 | — |
| 2 | YouTube collection + correction + airport shoot | 2-3 | — |
| 3 | Seg training + sim-to-real experiments | 2 | 1, 2 |
| 4 | Anomaly (patch sorting + PatchCore + calibration) | 2 | 3 |
| 5-7 | Pipeline integration, coverage tuning, report, demo | 2 | 3, 4 |

Tracks 1 and 2 start **day one in parallel**. Track 5-7 people write the
evaluation harness + demo app while waiting.

## 8. Descope triggers (agree on these NOW)

- End of week 5: seg mAP50(mask) on real val < 0.3 → cut hazard classes,
  focus parts+items.
- End of week 7: anomaly not calibrated → ship presence-only checklist;
  anomaly becomes "future work".
- Any time: video pipeline too flaky → demo on image sequences instead.

## 9. What the report/defense should claim (and not claim)

Claim: synthetic-data pipeline + measured sim-to-real transfer + unsupervised
anomaly detection + schema-driven checklist system. Do **not** claim
airworthiness-grade reliability — say "assistant / second pair of eyes",
and keep the disclaimer line the report generator already adds.
