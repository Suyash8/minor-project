# Cross-Dataset Evaluation Analysis (VisDrone-Trained Models)

**Evaluation protocol:** Unified `v4.3-full-accounting` (`src/metrics`, original image pixel coordinates, rotated IoU, full TP/FP/FN + matched mIoU accounting).  
**Source archives merged:** `runs_yolo-20261207T140858Z-1-{001..004}` (183 CRC32-verified files; 0 errors; only two redundant intermediate checkpoints `epoch1.pt` / `epoch2.pt` were truncated in the browser `.part` tails).  
**Scope:** 6 models completed full 20-epoch VisDrone training and 3-dataset cross-evaluation (`visdrone/test`, `codrone/test`, `dota/test`); 6 additional models had partial training logs in the archives (see Section 5).

---

## 1. Headline Results (Ranked by In-Domain VisDrone mAP50)

| Rank | Model | Family | Params | ImgSz | VisDrone (In-Domain)<br>mAP50 / mAP50-95 / F1 / mIoU | CODrone (Cross-UAV)<br>mAP50 / mAP50-95 / F1 / mIoU | DOTA (Cross-Satellite)<br>mAP50 / mAP50-95 / F1 / mIoU | FPS |
|---:|---|---|---:|---:|---|---|---|---|---:|
| **1** | **`yolo26l-obb`** | YOLO (pretrained) | 27.89M | 1280 | **0.7187 / 0.4792 / 0.6299 / 0.8164** | **0.3244 / 0.1220 / 0.3188 / 0.7185** | **0.0603 / 0.0196 / 0.1433 / 0.6695** | 7.2 |
| **2** | **`yolo11l-obb`** | YOLO (pretrained) | 26.17M | 1280 | 0.5671 / 0.3506 / 0.4681 / 0.7937 | 0.2800 / 0.1036 / 0.2784 / 0.7139 | 0.0517 / 0.0165 / 0.1110 / 0.6581 | 7.3 |
| **3** | `custom-obb` | Dense (scratch) | 0.39M | 1024 | 0.0872 / 0.0287 / 0.0440 / 0.6550 | 0.0412 / 0.0117 / 0.0266 / 0.6245 | 0.0089 / 0.0034 / 0.0232 / 0.6021 | 5.9 |
| **4** | `lsknet` | Dense (scratch) | 0.38M | 1024 | 0.0632 / 0.0195 / 0.0516 / 0.6601 | 0.0317 / 0.0086 / 0.0290 / 0.6325 | 0.0033 / 0.0009 / 0.0238 / 0.6069 | 5.1 |
| **5** | `oriented-former` | DETR (scratch) | 0.57M | 768 | 0.0013 / 0.0004 / 0.0047 / 0.5840 | 0.0002 / 0.0000 / 0.0011 / 0.5654 | 0.0001 / 0.0000 / 0.0006 / 0.5558 | 3.1 |
| **6** | `ao2-detr` | DETR (scratch) | 1.76M | 768 | 0.0002 / 0.0001 / 0.0014 / 0.5722 | 0.0000 / 0.0000 / 0.0004 / 0.5523 | 0.0000 / 0.0000 / 0.0003 / 0.5343 | 2.8 |

---

## 2. What the Results Say & What They Mean

### Finding 1: `yolo26l-obb` Dominates `yolo11l-obb` at Identical Speed (~7.2 FPS)
* **+15.16 mAP50 points on VisDrone** (`0.7187` vs `0.5671`), **+15.05 mAP75** (`0.5194` vs `0.3688`), **+12.86 mAP50-95** (`0.4792` vs `0.3506`), and **+16.18 Macro F1** (`0.6299` vs `0.4681`) at the exact same throughput (**7.21 FPS / 138.6 ms/img**) and nearly identical parameter budget (27.89M vs 26.17M).
* **Massive small-object leap:** `ap_small` jumps **+17.64 pts** (`0.5660` vs `0.3896`). Every hard small VisDrone class improved sharply:
  * `pedestrian`: `0.7035` vs `0.5328` (+17.1 pts)
  * `tricycle`: `0.6789` vs `0.4491` (+23.0 pts)
  * `van`: `0.7092` vs `0.5024` (+20.7 pts)
  * `motorcyclist`: `0.6538` vs `0.5166` (+13.7 pts)
  * `car`: `0.8816` vs `0.7742` (+10.7 pts, **91.3% recall** and **0.8615 mIoU**!)
* **Why:** YOLO26's end-to-end one-to-one NMS-free formulation (notice `results.csv` uses `train/l1_loss` with no DFL) simultaneously boosted true positives (`31,726` vs `27,818`, +14%) while slashing false positives by **39%** (`24,659` vs `40,457`), pushing Macro Precision from `0.3593` → `0.5288`.

### Finding 2: Domain-Shift Drop Ratios Are Dataset-Intrinsic (~50% on CODrone, ~90% on DOTA)
Remarkably, **every learning model** — whether 27.9M pretrained YOLO or 0.38M scratch CNN — exhibits nearly the **exact same relative drop** across domains:

| Model | VisDrone → CODrone Drop % | VisDrone → DOTA Drop % |
|---|---:|---:|
| `yolo26l-obb` | **-54.9%** (`0.7187 → 0.3244`) | **-91.6%** (`0.7187 → 0.0603`) |
| `yolo11l-obb` | **-50.6%** (`0.5671 → 0.2800`) | **-90.9%** (`0.5671 → 0.0517`) |
| `custom-obb` | **-52.8%** (`0.0872 → 0.0412`) | **-89.8%** (`0.0872 → 0.0089`) |
| `lsknet` | **-49.8%** (`0.0632 → 0.0317`) | **-94.8%** (`0.0632 → 0.0033`) |

**What this means:** The ~50% (VisDrone → CODrone) and ~90% (VisDrone → DOTA) generalization gaps are governed primarily by **sensor/altitude/viewpoint/annotation domain shift**, not a quirk of any one detector family. Scaling model capacity raises the absolute floor on every target domain (`yolo26l-obb` still beats `yolo11l-obb` on both CODrone `+4.44 pts` and DOTA `+0.86 pts`), but cannot erase viewpoint/taxonomy shift on its own.

### Finding 3: Zero-Shot VisDrone → CODrone Transfers Strongly on Vehicles — and Has a Hidden 1-Instance `van` Distortion
* `yolo26l-obb` achieves strong zero-shot vehicle detection on CODrone (`35,410` GT instances):
  * `car`: **0.7495 AP50** (retains **85.0%** of its VisDrone car AP50 zero-shot; **81.8% recall** on 19,321 cars!)
  * `bus`: **0.4613 AP50** (58.0% recall)
  * `pedestrian`: **0.4119 AP50** (63.0% recall)
  * `motorcyclist`: **0.3463 AP50** (49.6% recall)
  * `truck`: **0.3056 AP50**
* **Critical annotation nuance (`van` distortion):** CODrone's `test` split contains **only 1 `van` GT instance** (`instances=1` out of 35,410 objects), while `yolo26l-obb` predicted 2,591 vans (`AP50 = 0.0000`). Because `van` has `>=1` GT instance, it enters the 8-class macro average as `0.0000`, depressing macro mAP50 by **4.63 points**:
  * **8-class macro mAP50:** `0.3244` (`yolo26l-obb`) / `0.2800` (`yolo11l-obb`)
  * **7-class macro mAP50 (excluding 1-instance `van`):** **`0.3707`** (`yolo26l-obb`) / **`0.3200`** (`yolo11l-obb`)
* **Localization tightness drops faster than detection recall:** On CODrone, `yolo26l-obb`'s `mAP50` drops 55% (`0.719 → 0.324`), but `mAP75` drops **87%** (`0.519 → 0.069`) and matched `mIoU` drops from `0.8164 → 0.7185`. The detector still finds vehicles across UAV datasets, but tighter OBB alignment degrades due to different drone altitudes, camera pitch angles, and CODrone vs VisDrone box-tightness conventions.

### Finding 4: Why VisDrone → DOTA Collapses (~91% Drop) — Precision Is Decent, Recall Collapses
Looking at `cross_eval_per_class.csv` reveals **exactly** what happened on `dota/test` (`16,411` GT instances):
1. **Only 2 of 8 classes exist in DOTA GT:** `car` (`14,091` instances, mapped from DOTA `small-vehicle`) and `truck` (`2,320` instances, mapped from DOTA `large-vehicle`). The other 6 classes (`pedestrian`, `bicycle`, `van`, `bus`, `tricycle`, `motorcyclist`) have **0 GT instances**.
2. **High Precision, Catastrophic Recall:** On DOTA `car`, `yolo26l-obb` has **56.7% precision** (`TP=1,528`, `FP=1,166`, `mIoU=0.669`), meaning when it fires on a DOTA car it is usually right — **but recall is only 10.8%** (`FN=12,563`)! On `truck`, precision is `29.7%` and recall is only `6.3%` (`TP=147`, `FN=2,173`).
3. **Why:**
   * **Oblique UAV vs Nadir Satellite geometry:** VisDrone models learn oblique 3D car profiles (windshields, side doors, wheel shadows); DOTA's top-down nadir satellite vehicles appear as tiny 10×20 px flat roof rectangles, causing 89% of vehicles to fall below detection threshold.
   * **Unlabeled-class false positives:** On DOTA's aerial scenes, `yolo26l-obb` emitted **18,413 `pedestrian` FPs**, `519` `bus` FPs, and `362` `van` FPs on classes DOTA doesn't annotate (and DOTA labels buses as `large-vehicle`/`truck`, causing cross-label confusion).

### Finding 5: Custom Dense vs Custom DETR Scratch Prototypes
* **Custom Dense (`custom-obb` 0.39M, `lsknet` 0.38M) learned real features from scratch in 20 epochs**, reaching `0.3142` (`custom-obb`) and `0.2710` (`lsknet`) `car` AP50 on VisDrone and `0.2092` / `0.1781` zero-shot `car` AP50 on CODrone, with **40–44% macro recall** and `mIoU = 0.655–0.660`.
  * **Main bottleneck:** Extreme false-positive flooding (**~600,000 FPs** vs YOLO26's 24,659 → Macro Precision ~2.4–2.9%), driven by aggressive objectness positive weighting (`pos_w` up to 100×) combined with low inference threshold (`conf_thresh=0.05`) and a tiny 3-conv scratch backbone.
* **Custom DETR (`oriented-former` 0.57M, `ao2-detr` 1.76M)** stayed near zero (`0.0013` / `0.0002` mAP50, `737,000` raw predictions). Those two 20-epoch checkpoints were trained **before** the `c9b6151` small-box-prior / grad-clip fixes and still used 3-conv scratch backbones (which cannot converge bipartite Hungarian matching in 20 epochs on dense VisDrone scenes).

---

## 3. Per-Class Comparison: `yolo26l-obb` vs `yolo11l-obb` (AP50)

| Class | VisDrone GT | `yolo11l` VisDrone | `yolo26l` VisDrone | CODrone GT | `yolo11l` CODrone | `yolo26l` CODrone | DOTA GT | `yolo11l` DOTA | `yolo26l` DOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `car` | 15,243 | 0.7742 | **0.8816** | 19,321 | 0.7157 | **0.7495** | 14,091 | 0.0886 | **0.0924** |
| `bus` | 884 | 0.7970 | **0.8688** | 424 | 0.3696 | **0.4613** | 0 | — | — |
| `truck` | 1,596 | 0.6494 | **0.8165** | 2,081 | 0.2741 | **0.3056** | 2,320 | 0.0148 | **0.0282** |
| `van` | 2,856 | 0.5024 | **0.7092** | 1* | 0.0000 | 0.0000 | 0 | — | — |
| `pedestrian` | 11,899 | 0.5328 | **0.7035** | 6,759 | 0.3319 | **0.4119** | 0 | — | — |
| `tricycle` | 905 | 0.4491 | **0.6789** | 243 | 0.2117 | **0.2560** | 0 | — | — |
| `motorcyclist` | 3,427 | 0.5166 | **0.6538** | 6,255 | 0.2929 | **0.3463** | 0 | — | — |
| `bicycle` | 1,073 | 0.3155 | **0.4376** | 326 | 0.0440 | **0.0643** | 0 | — | — |
| **Macro mAP50** | **37,883** | **0.5671** | **0.7187** | **35,410** | **0.2800** | **0.3244** | **16,411** | **0.0517** | **0.0603** |

*\*CODrone `test` has only 1 `van` GT instance; excluding `van`, 7-class CODrone mAP50 is `0.3707` (`yolo26l-obb`) vs `0.3200` (`yolo11l-obb`).*

---

## 4. Verification of Recent Bug Fixes in the Remaining 6 Runs

Inspecting the partial runs under `per_model/incomplete_runs/` confirms our `c9b6151` fixes worked on real Colab GPUs:

| Run | Epochs Logged | Peak VRAM | Status & Takeaway |
|---|---:|---:|---|
| `visdrone_std` | 10 | **5.82 GB** | Shifted windowed attention eliminated the 16 GB OOM completely! Ready to resume to 20 epochs & cross-eval. |
| `visdrone_ars-detr` | 5 | **0.94 GB** | `.reshape()` fix eliminated the line 78 crash; training stably without errors. |
| `visdrone_rhino` | 5 | **0.94 GB** | Pre-LN + `safe_atan2_vec` + `max_norm=0.5` eliminated `DETR diverged` blowups. |
| `visdrone_rvsa` | 1 | 15.46 GB | Interrupted after epoch 1; needs smaller batch/imgsz on 15 GB GPU. |
| `visdrone_rio-detr` | 1 | 15.46 GB | Only 1 epoch logged (`eval_visdrone_test.json` mAP50 = `0.0000`). |
| `visdrone_yolo11-obb` | 1 | — | Local 0.26M dense prototype (1 epoch only). |

---

## 5. Folder Contents

* `cross_eval.csv` — Ranked full v4.3 summary table (18 rows: 6 models × 3 datasets).
* `cross_eval_per_class.csv` — Ranked per-class TP/FP/FN/P/R/F1/mIoU/AP50/AP50-95 (144 rows).
* `cross_eval.md` — Formatted comparison matrix + full v4.3 metrics table.
* `cross_eval.json` — Complete structured JSON export.
* `cross_dataset_matrix.csv` & `cross_dataset_summary.md` — Domain-shift `delta_map50` and `drop_pct_map50`.
* `run_inventory.csv` — Status inventory of all 12 runs recovered from the archives.
* `figures/` — Cross-eval heatmaps (`png/svg/pdf`) and YOLO26l / YOLO11l PR/F1/confusion-matrix curves.
* `per_model/01_*` .. `06_*` — Ordered per-model JSONs, `results.csv`, `args.yaml`, `class_schema.json`, manifests (zero `.pt` weights).
* `per_model/incomplete_runs/` — Logs/CSV/manifests for the 6 partial runs.
* Raw extracted weights & checkpoints live in `/runs_yolo/` (gitignored).
