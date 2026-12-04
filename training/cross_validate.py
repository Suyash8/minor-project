#!/usr/bin/env python3
"""
cross_validate.py — Stratified K-Fold Cross-Validation for the unified OBB suite (v5).

Design invariants:
- Pools `train + val` images ONLY; the held-out `test` split is NEVER folded into
  training or validation (zero test leakage).
- Stratifies by each image's rarest foreground class so rare classes are balanced
  across every fold.
- Builds non-destructive symlinked fold views on local scratch disk (images
  symlinked, labels copied — source dataset is never modified).
- Runs every fold through the unified `src.training.dispatcher.train_model` (with
  dataset-specific compact class heads) and `training.evaluate.evaluate_run`
  (v4.3 full-accounting metrics including TP/FP/FN/P/R/F1/mIoU/AP).
- Supports fold-level resume (`--auto-resume`) and emits `cv_summary.json`,
  `cv_summary.csv`, and `cv_summary.md` with mean ± std across folds.

Usage:
  python training/cross_validate.py --models custom-obb --datasets codrone --folds 5
  python training/cross_validate.py --models custom-obb --datasets mock --folds 3 --test --device cpu
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
from src.config import resolve_model_names  # noqa: E402
from src.data.dataset import AerialOBBDataset  # noqa: E402
from src.training.dispatcher import (  # noqa: E402
    apply_tuned_defaults,
    canonicalize_model_name,
    train_model,
)
from training.evaluate import evaluate_run  # noqa: E402

SUMMARY_METRICS = (
    "map50",
    "map75",
    "map50_95",
    "ap_small",
    "ap_medium",
    "ap_large",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "iou_mean",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _parse_sample_classes(raw: AerialOBBDataset, sample: Dict[str, Any]) -> List[int]:
    lbl_path = sample.get("label_path")
    if not lbl_path:
        return []
    parsed = raw._parse_label_file(lbl_path)
    return [int(item[0]) for item in parsed.get("items", [])]


def build_stratified_folds(
    dataset: str,
    data_root: str | Path,
    folds: int = 5,
    seed: int = 42,
) -> Tuple[List[str], List[Dict[str, Any]], List[List[int]], Dict[str, Any]]:
    """Pool `train + val` and partition into `folds` stratified folds.

    Returns `(class_names, pool_entries, fold_indices, test_info)` where:
    - `pool_entries[i]` has `image_path`, `label_path`, `parsed`, `classes`
    - `fold_indices[k]` is the list of indices in `pool_entries` assigned to fold `k` (validation)
    - `test_info` holds the untouched held-out `test` split samples (never folded)
    """
    if folds < 2:
        raise ValueError(f"folds must be >= 2, got {folds}")

    root = Path(data_root).resolve()
    raw_train = AerialOBBDataset(dataset, root, split="train", use_cache=False)
    raw_val = AerialOBBDataset(dataset, root, split="val", use_cache=False)
    raw_test = AerialOBBDataset(dataset, root, split="test", use_cache=False)

    class_names = list(raw_train.class_names)
    seen_images: set[Path] = set()
    pool: List[Dict[str, Any]] = []
    class_freq: Counter[int] = Counter()

    for sp_name, raw in (("train", raw_train), ("val", raw_val)):
        for sample in raw.samples:
            img_p = Path(sample["image_path"]).resolve()
            if img_p in seen_images:
                continue
            seen_images.add(img_p)
            lbl_path = sample.get("label_path")
            parsed = raw._parse_label_file(lbl_path) if lbl_path else {"fmt": "corners_norm", "items": []}
            cids = sorted({int(it[0]) for it in parsed.get("items", [])})
            for c in cids:
                class_freq[c] += 1
            pool.append(
                {
                    "image_path": img_p,
                    "label_path": Path(lbl_path).resolve() if lbl_path else None,
                    "parsed": parsed,
                    "classes": cids,
                    "origin_split": sp_name,
                }
            )

    if len(pool) < folds:
        raise ValueError(
            f"{dataset}: need at least {folds} pooled train+val images for {folds}-fold CV, found {len(pool)}"
        )

    # Group each image by its rarest foreground class for balanced stratification.
    buckets: Dict[int, List[int]] = defaultdict(list)
    for idx, entry in enumerate(pool):
        if entry["classes"]:
            primary = min(entry["classes"], key=lambda c: (class_freq[c], c))
        else:
            primary = -1
        buckets[primary].append(idx)

    rng = random.Random(seed)
    fold_indices: List[List[int]] = [[] for _ in range(folds)]
    cursor = 0
    # Rarest classes first so they spread evenly across folds.
    ordered_keys = sorted(buckets.keys(), key=lambda k: (len(buckets[k]), k))
    for k in ordered_keys:
        idxs = list(buckets[k])
        rng.shuffle(idxs)
        for idx in idxs:
            fold_indices[cursor % folds].append(idx)
            cursor += 1

    for flist in fold_indices:
        flist.sort()

    test_entries: List[Dict[str, Any]] = []
    for sample in raw_test.samples:
        img_p = Path(sample["image_path"]).resolve()
        lbl_path = sample.get("label_path")
        parsed = raw_test._parse_label_file(lbl_path) if lbl_path else {"fmt": "corners_norm", "items": []}
        test_entries.append(
            {
                "image_path": img_p,
                "label_path": Path(lbl_path).resolve() if lbl_path else None,
                "parsed": parsed,
            }
        )

    test_info = {"entries": test_entries, "source_root": str(root)}
    return class_names, pool, fold_indices, test_info


def _write_yolo_obb_label(
    dest_txt: Path,
    image_path: Path,
    parsed: Dict[str, Any],
) -> None:
    from PIL import Image
    from src.data.augment import boxes_to_corners

    lines: List[str] = []
    size: Optional[Tuple[int, int]] = None
    for item in parsed.get("items", []):
        cid = int(item[0])
        if parsed.get("fmt") == "corners_norm":
            coords = item[1:]
        else:
            if size is None:
                with Image.open(image_path) as im:
                    size = im.size
            coords = (
                boxes_to_corners(np.asarray([item[1:]], dtype=np.float32))[0]
                / np.asarray(size, dtype=np.float32)
            ).reshape(-1).tolist()
        lines.append(f"{cid} " + " ".join(f"{float(v):.9g}" for v in coords))
    dest_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _materialize_split(
    dest_split: Path,
    entries: Sequence[Dict[str, Any]],
) -> None:
    imdir = dest_split / "images"
    lbdir = dest_split / "labels"
    imdir.mkdir(parents=True, exist_ok=True)
    lbdir.mkdir(parents=True, exist_ok=True)
    used_stems: Counter[str] = Counter()
    for entry in entries:
        img = Path(entry["image_path"])
        stem = img.stem
        suffix = img.suffix
        count = used_stems[stem]
        used_stems[stem] += 1
        out_stem = stem if count == 0 else f"{stem}__{count}"
        link_path = imdir / f"{out_stem}{suffix}"
        if not link_path.exists():
            link_path.symlink_to(img.resolve())
        _write_yolo_obb_label(lbdir / f"{out_stem}.txt", img, entry["parsed"])


def materialize_fold_view(
    dataset: str,
    class_names: Sequence[str],
    pool: Sequence[Dict[str, Any]],
    fold_indices: Sequence[Sequence[int]],
    test_info: Dict[str, Any],
    fold_idx: int,
    seed: int,
    cache_root: Optional[Path] = None,
) -> Path:
    """Create (or reuse) a non-destructive symlinked dataset root for `fold_idx`."""
    val_set = set(fold_indices[fold_idx])
    train_entries = [pool[i] for i in range(len(pool)) if i not in val_set]
    val_entries = [pool[i] for i in fold_indices[fold_idx]]
    test_entries = test_info.get("entries") or val_entries

    h = hashlib.sha256()
    h.update(f"cv_v5:{dataset}:{len(fold_indices)}:{fold_idx}:{seed}\0".encode("utf-8"))
    for e in train_entries:
        h.update(f"T:{e['image_path']}\0".encode("utf-8"))
    for e in val_entries:
        h.update(f"V:{e['image_path']}\0".encode("utf-8"))
    key = h.hexdigest()[:20]

    base = cache_root or Path(
        os.environ.get("OBB_CV_VIEW_CACHE", str(Path(tempfile.gettempdir()) / "obb_cv_views"))
    )
    target_root = base / f"{dataset}_k{len(fold_indices)}_f{fold_idx}_{key}"
    marker = target_root / dataset / "cv_fold_meta.json"
    if marker.is_file():
        return target_root

    base.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="cv-building-", dir=base))
    dest = tmp_root / dataset
    try:
        _materialize_split(dest / "train", train_entries)
        _materialize_split(dest / "val", val_entries)
        _materialize_split(dest / "test", test_entries)
        yaml_dict = {
            "path": str(target_root / dataset),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "nc": len(class_names),
            "names": {i: n for i, n in enumerate(class_names)},
        }
        (dest / "dataset.yaml").write_text(
            yaml.safe_dump(yaml_dict, sort_keys=False), encoding="utf-8"
        )
        # Also write <dataset>.yaml for generic datasets like 'mock'
        if dataset.lower() not in ("codrone", "dota", "visdrone"):
            (dest / f"{dataset.lower()}.yaml").write_text(
                yaml.safe_dump(yaml_dict, sort_keys=False), encoding="utf-8"
            )
        _atomic_write_json(
            dest / "cv_fold_meta.json",
            {
                "dataset": dataset,
                "folds": len(fold_indices),
                "fold": fold_idx,
                "seed": seed,
                "n_train": len(train_entries),
                "n_val": len(val_entries),
                "n_test": len(test_entries),
                "source_root": test_info.get("source_root"),
            },
        )
        try:
            tmp_root.rename(target_root)
        except OSError:
            shutil.rmtree(tmp_root, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise
    return target_root


def _extract_fold_metrics(res: Dict[str, Any]) -> Dict[str, Optional[float]]:
    acc = res.get("accounting") or {}
    out: Dict[str, Optional[float]] = {}
    for k in ("map50", "map75", "map50_95", "ap_small", "ap_medium", "ap_large"):
        v = res.get(k)
        out[k] = float(v) if isinstance(v, (int, float)) else None
    for k in ("macro_precision", "macro_recall", "macro_f1", "iou_mean"):
        v = acc.get(k)
        out[k] = float(v) if isinstance(v, (int, float)) else None
    return out


def aggregate_cv_results(
    dataset: str,
    model: str,
    folds: int,
    seed: int,
    fold_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute mean/std/min/max across all folds for overall and per-class AP50."""
    agg: Dict[str, Dict[str, Optional[float]]] = {}
    for k in SUMMARY_METRICS:
        vals = [rec["metrics"][k] for rec in fold_records if rec["metrics"].get(k) is not None]
        if vals:
            agg[k] = {
                "mean": round(statistics.mean(vals), 5),
                "std": round(statistics.stdev(vals), 5) if len(vals) > 1 else 0.0,
                "min": round(min(vals), 5),
                "max": round(max(vals), 5),
                "n": len(vals),
            }
        else:
            agg[k] = {"mean": None, "std": None, "min": None, "max": None, "n": 0}

    # Per-class AP50 mean/std across folds
    per_class_vals: Dict[str, List[float]] = defaultdict(list)
    for rec in fold_records:
        for cname, ap50 in (rec.get("per_class_ap50") or {}).items():
            if isinstance(ap50, (int, float)):
                per_class_vals[cname].append(float(ap50))
    per_class_summary = {
        cname: {
            "ap50_mean": round(statistics.mean(vs), 5),
            "ap50_std": round(statistics.stdev(vs), 5) if len(vs) > 1 else 0.0,
        }
        for cname, vs in per_class_vals.items()
    }

    return {
        "cv_version": "v5.0-stratified-kfold",
        "metric_version": common.CURRENT_METRIC_VERSION,
        "dataset": dataset,
        "model": model,
        "folds": folds,
        "completed_folds": len(fold_records),
        "seed": seed,
        "generated": datetime.now(timezone.utc).isoformat(),
        "aggregate": agg,
        "per_class_ap50": per_class_summary,
        "fold_results": fold_records,
    }


def _write_cv_reports(cv_dir: Path, summary: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    json_path = cv_dir / "cv_summary.json"
    csv_path = cv_dir / "cv_summary.csv"
    md_path = cv_dir / "cv_summary.md"

    _atomic_write_json(json_path, summary)

    cols = ["fold", "n_train", "n_val", *SUMMARY_METRICS, "elapsed_s"]
    csv_rows: List[Dict[str, Any]] = []
    for rec in summary["fold_results"]:
        row: Dict[str, Any] = {
            "fold": rec["fold"],
            "n_train": rec.get("n_train", ""),
            "n_val": rec.get("n_val", ""),
            "elapsed_s": rec.get("elapsed_s", ""),
        }
        for k in SUMMARY_METRICS:
            v = rec["metrics"].get(k)
            row[k] = "" if v is None else round(v, 5)
        csv_rows.append(row)

    for stat_name in ("mean", "std"):
        srow: Dict[str, Any] = {"fold": stat_name, "n_train": "", "n_val": "", "elapsed_s": ""}
        for k in SUMMARY_METRICS:
            v = summary["aggregate"][k].get(stat_name)
            srow[k] = "" if v is None else v
        csv_rows.append(srow)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)

    lines = [
        f"# {summary['folds']}-Fold Cross-Validation: `{summary['model']}` on `{summary['dataset']}`",
        "",
        f"- **Seed**: {summary['seed']} | **Completed folds**: {summary['completed_folds']}/{summary['folds']}",
        "",
        "| Fold | mAP50 | mAP75 | mAP50-95 | Macro F1 | Mean IoU | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in summary["fold_results"]:
        m = rec["metrics"]
        miou = f"{m['iou_mean']:.4f}" if m.get("iou_mean") is not None else "n/a"
        lines.append(
            f"| fold_{rec['fold']} | {m.get('map50', 0):.4f} | {m.get('map75', 0):.4f} | "
            f"{m.get('map50_95', 0):.4f} | {m.get('macro_f1', 0):.4f} | {miou} | {rec.get('elapsed_s', 0):.1f} |"
        )
    agg = summary["aggregate"]
    def _pm(k: str) -> str:
        mu, sd = agg[k]["mean"], agg[k]["std"]
        return f"{mu:.4f} ± {sd:.4f}" if mu is not None else "n/a"
    lines.append(
        f"| **Mean ± Std** | **{_pm('map50')}** | **{_pm('map75')}** | **{_pm('map50_95')}** | "
        f"**{_pm('macro_f1')}** | **{_pm('iou_mean')}** | — |"
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def run_cross_validation(
    model: str,
    dataset: str,
    data_root: str | Path,
    runs_dir: str | Path = "runs",
    folds: int = 5,
    seed: int = 42,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    img_size: Optional[int] = None,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    patience: Optional[int] = None,
    device: str = "auto",
    workers: int = 4,
    auto_resume: bool = True,
    test_mode: bool = False,
    max_batches: Optional[int] = None,
    eval_test: bool = False,
    cv_cache_dir: Optional[Path] = None,
    **extra_kwargs: Any,
) -> Dict[str, Any]:
    """Run stratified K-fold cross-validation for one `(model, dataset)` pair."""
    model = canonicalize_model_name(model)
    dataset = dataset.lower().strip()
    resolved_root = Path(common.resolve_data_root(str(data_root))).resolve()

    class_names, pool, fold_indices, test_info = build_stratified_folds(
        dataset=dataset,
        data_root=resolved_root,
        folds=folds,
        seed=seed,
    )

    cv_dir = Path(runs_dir) / "cv" / f"{dataset}_{model}"
    cv_dir.mkdir(parents=True, exist_ok=True)

    tuned = apply_tuned_defaults(
        model,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch,
        img_size=img_size,
        patience=patience,
    )
    eff_imgsz = int(img_size or (160 if test_mode else tuned.get("img_size", 1024)))
    eff_epochs = 1 if test_mode else epochs
    eff_batch = 2 if test_mode else batch
    eff_workers = 0 if test_mode else workers
    eff_max_batches = 2 if (test_mode and max_batches is None) else max_batches

    print(f"\n{'=' * 72}")
    print(f" Stratified {folds}-Fold CV: '{model}' on {dataset.upper()} (seed={seed}, pool={len(pool)} imgs)")
    print(f"{'=' * 72}", flush=True)

    fold_records: List[Dict[str, Any]] = []
    for k in range(folds):
        fold_dir = cv_dir / f"fold_{k}"
        eval_json = fold_dir / f"eval_{dataset}_val.json"
        fold_root = materialize_fold_view(
            dataset=dataset,
            class_names=class_names,
            pool=pool,
            fold_indices=fold_indices,
            test_info=test_info,
            fold_idx=k,
            seed=seed,
            cache_root=cv_cache_dir,
        )
        n_val = len(fold_indices[k])
        n_train = len(pool) - n_val

        # Resume fold if valid v4.3 eval JSON already exists
        if auto_resume and eval_json.is_file():
            try:
                existing = json.loads(eval_json.read_text(encoding="utf-8"))
                if (
                    isinstance(existing, dict)
                    and existing.get("metric_version") == common.CURRENT_METRIC_VERSION
                ):
                    print(
                        f"[cv][fold {k + 1}/{folds}] [resume] {dataset}_{model} "
                        f"mAP50={existing.get('map50', 0):.4f}",
                        flush=True,
                    )
                    fold_records.append(
                        {
                            "fold": k,
                            "n_train": n_train,
                            "n_val": n_val,
                            "run_dir": str(fold_dir),
                            "elapsed_s": 0.0,
                            "metrics": _extract_fold_metrics(existing),
                            "per_class_ap50": existing.get("per_class_ap50", {}),
                        }
                    )
                    continue
            except (OSError, ValueError):
                pass

        t0 = time.time()
        print(
            f"\n[cv][fold {k + 1}/{folds}] START {dataset}_{model} "
            f"(train={n_train}, val={n_val}, imgsz={eff_imgsz})",
            flush=True,
        )
        train_model(
            model_name=model,
            dataset_name=dataset,
            epochs=eff_epochs,
            batch_size=eff_batch,
            img_size=eff_imgsz,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            device=device,
            workers=eff_workers,
            resume=auto_resume,
            data_dir=str(fold_root),
            run_dir=str(fold_dir),
            seed=seed + k,
            test_mode=test_mode,
            max_batches=eff_max_batches,
            **extra_kwargs,
        )
        # Ensure run_manifest.json exists for evaluate_run discovery
        man_path = fold_dir / "run_manifest.json"
        if not man_path.is_file():
            _atomic_write_json(
                man_path,
                {
                    "model": model,
                    "dataset": dataset,
                    "fold": k,
                    "folds": folds,
                    "img_size": eff_imgsz,
                },
            )

        val_res = evaluate_run(
            run_dir=str(fold_dir),
            dataset=dataset,
            split="val",
            data_root=str(fold_root),
            imgsz=eff_imgsz,
            batch=eff_batch or 8,
            device=device,
            max_batches=eff_max_batches,
            test_mode=test_mode,
            save=True,
        )
        if eval_test and test_info.get("entries"):
            evaluate_run(
                run_dir=str(fold_dir),
                dataset=dataset,
                split="test",
                data_root=str(resolved_root),
                imgsz=eff_imgsz,
                batch=eff_batch or 8,
                device=device,
                max_batches=eff_max_batches,
                test_mode=test_mode,
                save=True,
            )

        dt = round(time.time() - t0, 1)
        m = _extract_fold_metrics(val_res)
        print(
            f"[cv][fold {k + 1}/{folds}] DONE in {dt}s | mAP50={m.get('map50', 0):.4f} "
            f"| mAP50-95={m.get('map50_95', 0):.4f} | mIoU={m.get('iou_mean')}",
            flush=True,
        )
        fold_records.append(
            {
                "fold": k,
                "n_train": n_train,
                "n_val": n_val,
                "run_dir": str(fold_dir),
                "elapsed_s": dt,
                "metrics": m,
                "per_class_ap50": val_res.get("per_class_ap50", {}),
            }
        )

    summary = aggregate_cv_results(
        dataset=dataset,
        model=model,
        folds=folds,
        seed=seed,
        fold_records=fold_records,
    )
    json_p, csv_p, md_p = _write_cv_reports(cv_dir, summary)
    agg = summary["aggregate"]
    print(f"\n[cv] Summary for {dataset}_{model} ({folds} folds):")
    print(
        f"     mAP50 = {agg['map50']['mean']} ± {agg['map50']['std']} | "
        f"mAP50-95 = {agg['map50_95']['mean']} ± {agg['map50_95']['std']} | "
        f"mIoU = {agg['iou_mean']['mean']} ± {agg['iou_mean']['std']}"
    )
    print(f"     wrote: {json_p}\n            {csv_p}\n            {md_p}", flush=True)
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stratified K-fold cross-validation for OBB detectors")
    p.add_argument("--models", nargs="+", required=True, help="model name(s) or family alias")
    p.add_argument("--datasets", nargs="+", required=True, help="dataset name(s) or 'all'")
    p.add_argument("--folds", type=int, default=5, help="number of stratified folds (default: 5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--auto-resume", dest="auto_resume", action="store_true", default=True)
    p.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    p.add_argument("--eval-test", action="store_true", help="also evaluate each fold on held-out test")
    p.add_argument("--test", action="store_true", help="CPU/smoke mode (1 epoch, 2 batches, imgsz 160)")
    p.add_argument("--max-batches", type=int, default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    models = resolve_model_names(a.models)
    datasets = [d.lower().strip() for d in a.datasets]
    if "all" in datasets:
        datasets = ["codrone", "visdrone", "dota"]
    data_root = a.data_dir or (str(REPO_ROOT / "data") if a.test else common.resolve_data_root(None))
    if "mock" in datasets:
        from training.run import ensure_mock_data
        ensure_mock_data(common.resolve_data_root(data_root))

    for m in models:
        for ds in datasets:
            run_cross_validation(
                model=m,
                dataset=ds,
                data_root=data_root,
                runs_dir=a.runs_dir,
                folds=a.folds,
                seed=a.seed,
                epochs=a.epochs,
                batch=a.batch,
                img_size=a.img_size,
                lr=a.lr,
                weight_decay=a.weight_decay,
                patience=a.patience,
                device=a.device,
                workers=a.workers,
                auto_resume=a.auto_resume,
                test_mode=a.test,
                max_batches=a.max_batches,
                eval_test=a.eval_test,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
