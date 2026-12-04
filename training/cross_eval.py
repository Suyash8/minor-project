#!/usr/bin/env python3
"""
cross_eval.py — cross-dataset evaluation matrix for trained runs.

For every finished run (best.pt present) under the runs dir, evaluates on the
TEST split of every cleaned dataset and writes:
  <runs_dir>/cross_eval.csv      rows: run, model, trained_on, eval_on, mAP50, mAP50-95
  <runs_dir>/cross_eval.md       the same as a matrix (mAP50 / mAP50-95)
  <runs_dir>/cross_eval.json     full detail incl. per-class
  <results_dir>/cross_dataset_matrix.csv      long-form 3x3 transfer matrix
        (mAP50, mAP50-95, in-domain reference, delta mAP = cross - in-domain)
  <results_dir>/cross_dataset_summary.md      per-model matrices + mean shift
  <results_dir>/figures/cross_dataset_heatmap_*.{pdf,svg,png}  seaborn heatmaps

Cells are never invented: a (model, train, test) cell without a current-
protocol evaluation is reported as missing. Existing eval JSONs that are
newer than the run's weights, from the current protocol and the same split/
imgsz are REUSED (no re-inference, e.g. the in-domain cells the eval step
already produced); --force re-evaluates everything.

Usage:
  python training/cross_eval.py                       # all runs x all datasets
  python training/cross_eval.py --runs r1 r2          # specific run dirs
  python training/cross_eval.py --datasets visdrone dota --split test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import report_lib  # noqa: E402


def discover_runs(runs_dir: str) -> list[str]:
    """Run dirs with trained weights, both layouts."""
    return common.discover_run_dirs(runs_dir)


def _infer_dataset_model_from_name(name: str) -> tuple[str, str]:
    """Infer (trained_on, model) from '<dataset>_<model>' dir name if manifest is absent."""
    lower = name.lower()
    for ds in ("visdrone", "codrone", "dota", "mock"):
        prefix = f"{ds}_"
        if lower.startswith(prefix) and len(name) > len(prefix):
            return ds, name[len(prefix):]
    return "?", "?"


def run_info(run_dir: str) -> dict:
    run_name = os.path.basename(os.path.normpath(run_dir))
    man = os.path.join(run_dir, "run_manifest.json")
    inferred_ds, inferred_model = _infer_dataset_model_from_name(run_name)
    info = dict(run=run_name, model=inferred_model, trained_on=inferred_ds)
    if os.path.isfile(man):
        try:
            with open(man) as f:
                m = json.load(f)
            info.update(
                model=m.get("model") or inferred_model,
                trained_on=m.get("dataset") or inferred_ds,
            )
        except (OSError, ValueError):
            pass
    return info



def reusable_eval(rd: str, ds: str, split: str, weights: str,
                  imgsz: int | None, data_root: str | None = None) -> dict | None:
    """Existing eval JSON that is valid for this exact weights file and dataset contents (F21)."""
    path = os.path.join(rd, f"eval_{ds}_{split}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            r = json.load(f)
        if not common.eval_weights_match(r,weights) or os.path.getmtime(path) < os.path.getmtime(weights):
            return None            # weights changed after this evaluation
    except (OSError, ValueError):
        return None
    if r.get("comparable", True) is False or not common.protocol_current(r):
        return None
    if r.get("split", split) != split or r.get("dataset", ds) != ds:
        return None
    if imgsz is not None and r.get("imgsz") not in (None, imgsz):
        return None
    if data_root and r.get("dataset_fingerprint"):
        cur_fp = common.dataset_split_fingerprint(data_root, ds, split)
        if cur_fp and cur_fp != r.get("dataset_fingerprint"):
            return None            # dataset labels/contents changed (F21)
    try:
        if not (float(r["map50"]) == float(r["map50"])
                and float(r["map50_95"]) == float(r["map50_95"])):
            return None            # NaN
    except (KeyError, TypeError, ValueError):
        return None
    r["json_path"] = path
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description="Cross-dataset evaluation matrix")
    p.add_argument("--runs", nargs="+", help="specific run dirs (default: all "
                   "runs with best.pt under --runs-dir)")
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--datasets", nargs="+", default=common.REAL_DATASETS,
                   choices=common.REAL_DATASETS)
    p.add_argument("--split", default="test", choices=common.SPLITS)
    p.add_argument("--imgsz", type=int, default=None,
                   help="default: each run's trained img_size from its manifest")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--models", nargs="+", default=None,
                   help="only runs of these models (manifest model names)")
    p.add_argument("--results-dir", default=None,
                   help="where the publication matrix/figures go "
                        "(default <repo>/results)")
    p.add_argument("--force", action="store_true",
                   help="re-evaluate every cell even when a valid eval JSON "
                        "for the current weights already exists")
    p.add_argument("--stage", action="store_true",
                   help="stage every requested dataset to fast local disk ONCE "
                        "before the matrix runs (never re-staged per cell, W6.2)")
    a = p.parse_args(argv)

    runs_dir = common.default_runs_dir(a.runs_dir)
    runs = a.runs or discover_runs(runs_dir)
    if not runs:
        sys.exit(f"no finished runs (best.pt/last.pt) found under {runs_dir}")
    if a.models:
        runs = [rd for rd in runs if run_info(rd)["model"] in a.models]
        if not runs:
            sys.exit(f"no runs of models {a.models} under {runs_dir}")
    data_root = common.resolve_data_root(a.data_root)
    results_dir = (os.path.abspath(a.results_dir) if a.results_dir
                   else str(common.REPO_ROOT / "results"))

    if a.stage:
        # Stage once for the whole matrix; cells read the staged copy.
        data_root, _yaml = common.stage_local("all", data_root)

    evaluate = None          # imported lazily: cached cells need no torch
    rows = []
    failures = []
    for rd in runs:
        info = run_info(rd)
        try:
            weights = common.find_weights(rd)
        except FileNotFoundError:
            continue
        print(f"\n##### {info['run']}  (model={info['model']}, "
              f"trained_on={info['trained_on']}) #####")
        for ds in a.datasets:
            try:
                r = None if a.force else reusable_eval(
                    rd, ds, a.split, weights, a.imgsz, data_root=data_root)
                if r is not None:
                    print(f"[reuse] {ds}: valid eval for current weights "
                          f"({os.path.basename(r['json_path'])})")
                else:
                    if evaluate is None:
                        import evaluate  # noqa: E402
                    # v4 (W6): one src/metrics protocol for every family
                    # (Ultralytics runs YOLO inference only).
                    r = evaluate.evaluate_run(
                        rd, ds, split=a.split, data_root=data_root,
                        imgsz=a.imgsz, batch=a.batch, device=a.device,
                        model_name=(None if info["model"] == "?"
                                    else info["model"]),
                        save=True)
                if r.get("comparable", True) is False:
                    # Ultralytics-native fallback metrics are a different,
                    # non-comparable protocol; never mix them into the matrix.
                    print(f"[skip] {ds}: protocol "
                          f"'{r.get('protocol')}' is not comparable")
                    continue
                if not common.protocol_current(r):
                    # B-round note 3: an eval from an older protocol
                    # (coord_space 'letterbox(imgsz)' or missing) mixed
                    # different GT sets per family; never aggregate it with
                    # current results.
                    print(f"[skip] {ds}: coord_space "
                          f"'{r.get('coord_space')}' is from an older, "
                          f"incompatible eval protocol - re-run evaluation")
                    continue
                acc = r.get("accounting") if isinstance(r.get("accounting"), dict) else {}
                spd = r.get("speed_ms") if isinstance(r.get("speed_ms"), dict) else {}
                rows.append(dict(
                    **info,
                    eval_on=ds,
                    split=r.get("split", a.split),
                    imgsz=r.get("imgsz", a.imgsz),
                    map50=float(r["map50"]),
                    map75=r.get("map75"),
                    map50_95=float(r["map50_95"]),
                    ap_small=r.get("ap_small"),
                    ap_medium=r.get("ap_medium"),
                    ap_large=r.get("ap_large"),
                    macro_precision=acc.get("macro_precision"),
                    macro_recall=acc.get("macro_recall"),
                    macro_f1=acc.get("macro_f1"),
                    iou_mean=acc.get("iou_mean"),
                    instances=acc.get("instances"),
                    predictions=acc.get("predictions"),
                    tp=acc.get("tp"),
                    fp=acc.get("fp"),
                    fn=acc.get("fn"),
                    imgs_per_sec=r.get("imgs_per_sec"),
                    latency_ms=spd.get("inference"),
                    parameters=r.get("parameters"),
                    evaluated_from=r.get("evaluated_from"),
                    metric_version=r.get("metric_version"),
                    accounting=acc,
                    per_class=r.get("per_class", []),
                    per_class_ap50=r.get("per_class_ap50", {}),
                    json_path=r.get("json_path"),
                ))
            except FileNotFoundError as e:
                print(f"[skip] {ds}: {e}")
                failures.append(dict(run=info["run"], eval_on=ds,
                                     error=f"missing data/weights: {e}"))
            except Exception as e:
                print(f"[error] {ds}: {e}")
                failures.append(dict(run=info["run"], eval_on=ds, error=str(e)))

    if not rows:
        sys.exit("no evaluations completed" + (
            f" ({len(failures)} cell failures, first: {failures[0]})"
            if failures else ""))

    def _fmt(v, digits=5):
        if v is None or v == "":
            return ""
        if isinstance(v, (int, float)):
            return f"{v:.{digits}f}" if isinstance(v, float) else str(v)
        return str(v)

    # ---- csv (full v4.3 metrics per run x dataset) ----
    csv_path = os.path.join(runs_dir, "cross_eval.csv")
    csv_cols = [
        "run", "model", "trained_on", "eval_on", "split", "imgsz",
        "map50", "map75", "map50_95", "ap_small", "ap_medium", "ap_large",
        "macro_precision", "macro_recall", "macro_f1", "iou_mean",
        "instances", "predictions", "tp", "fp", "fn",
        "imgs_per_sec", "latency_ms", "parameters",
        "evaluated_from", "metric_version",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({
                k: (_fmt(r.get(k)) if isinstance(r.get(k), float) else ("" if r.get(k) is None else r.get(k)))
                for k in csv_cols
            })

    # ---- per-class csv (full v4.3 per-class accounting across all cells) ----
    pc_csv_path = os.path.join(runs_dir, "cross_eval_per_class.csv")
    pc_cols = [
        "run", "model", "trained_on", "eval_on", "split",
        "class_name", "instances", "tp", "fp", "fn",
        "precision", "recall", "f1", "iou_mean", "ap50", "ap50_95",
    ]
    with open(pc_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pc_cols)
        w.writeheader()
        for r in rows:
            pc = r.get("per_class") or []
            if isinstance(pc, list):
                for item in pc:
                    if not isinstance(item, dict):
                        continue
                    w.writerow({
                        "run": r["run"],
                        "model": r["model"],
                        "trained_on": r["trained_on"],
                        "eval_on": r["eval_on"],
                        "split": r["split"],
                        "class_name": item.get("name", ""),
                        "instances": item.get("instances", ""),
                        "tp": item.get("tp", ""),
                        "fp": item.get("fp", ""),
                        "fn": item.get("fn", ""),
                        "precision": _fmt(item.get("precision")),
                        "recall": _fmt(item.get("recall")),
                        "f1": _fmt(item.get("f1")),
                        "iou_mean": _fmt(item.get("iou_mean")),
                        "ap50": _fmt(item.get("ap50")),
                        "ap50_95": _fmt(item.get("ap50_95")),
                    })

    # ---- markdown matrix + full metrics table ----
    md_path = os.path.join(runs_dir, "cross_eval.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Cross-dataset evaluation ({a.split} split, imgsz="
                f"{a.imgsz or 'per-run trained'})\n\n")
        head = "| run (model / trained on) | " + \
               " | ".join(f"{d} mAP50 / mAP50-95" for d in a.datasets) + " |"
        f.write(head + "\n|" + "---|" * (len(a.datasets) + 1) + "\n")
        for rd in runs:
            info = run_info(rd)
            cells = []
            for ds in a.datasets:
                rr = next((x for x in rows if x["run"] == info["run"]
                           and x["eval_on"] == ds), None)
                cells.append(f"{rr['map50']:.3f} / {rr['map50_95']:.3f}"
                             if rr else "—")
            f.write(f"| {info['run']}<br>({info['model']} / {info['trained_on']}) | "
                    + " | ".join(cells) + " |\n")

        f.write("\n## Detailed metrics per (run, dataset)\n\n")
        f.write("| run | trained_on | eval_on | mAP50 | mAP75 | mAP50-95 | Macro P | Macro R | Macro F1 | mIoU | TP | FP | FN | FPS |\n")
        f.write("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['run']} | {r['trained_on']} | {r['eval_on']} | "
                f"{_fmt(r.get('map50'), 4)} | {_fmt(r.get('map75'), 4) or '—'} | {_fmt(r.get('map50_95'), 4)} | "
                f"{_fmt(r.get('macro_precision'), 4) or '—'} | {_fmt(r.get('macro_recall'), 4) or '—'} | "
                f"{_fmt(r.get('macro_f1'), 4) or '—'} | {_fmt(r.get('iou_mean'), 4) or '—'} | "
                f"{r.get('tp') if r.get('tp') is not None else '—'} | "
                f"{r.get('fp') if r.get('fp') is not None else '—'} | "
                f"{r.get('fn') if r.get('fn') is not None else '—'} | "
                f"{_fmt(r.get('imgs_per_sec'), 1) or '—'} |\n"
            )

    # ---- json ----
    json_path = os.path.join(runs_dir, "cross_eval.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dict(split=a.split, imgsz=(a.imgsz or "per-run trained"), rows=rows,
                       failures=failures), f, indent=2)

    # ---- heatmap (mAP50, runs x datasets) ----
    heat_path = os.path.join(runs_dir, "cross_eval_heatmap.png")
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        run_names = [run_info(rd)["run"] for rd in runs]
        mat = np.full((len(run_names), len(a.datasets)), np.nan)
        for i, rn in enumerate(run_names):
            for j, ds in enumerate(a.datasets):
                rr = next((x for x in rows if x["run"] == rn
                           and x["eval_on"] == ds), None)
                if rr:
                    mat[i, j] = rr["map50"]
        fig_h = max(3.0, 0.45 * len(run_names) + 1.5)
        fig, ax = plt.subplots(figsize=(max(6.0, 1.8 * len(a.datasets)), fig_h))
        vmax = float(np.nanmax(mat)) if len(rows) else 0.6
        im = ax.imshow(np.ma.masked_invalid(mat), cmap="viridis", vmin=0.0,
                       vmax=max(0.6, vmax))
        ax.set_xticks(range(len(a.datasets)), a.datasets)
        ax.set_yticks(range(len(run_names)), run_names)
        ax.set_title(f"Cross-dataset mAP50 ({a.split} split)")
        for i in range(len(run_names)):
            for j in range(len(a.datasets)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center",
                            va="center", fontsize=8,
                            color="white" if mat[i, j] < 0.3 else "black")
        fig.colorbar(im, ax=ax, label="mAP50")
        fig.tight_layout()
        fig.savefig(heat_path, dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] heatmap not written: {e}")
        heat_path = None


    # ---- C6 publication matrix: <results>/cross_dataset_matrix.csv + figs ----
    pub = []
    try:
        recs, _sk = report_lib.load_eval_records([runs_dir], split=a.split)
        # restrict to the runs of THIS invocation
        wanted = {os.path.realpath(rd) for rd in runs}
        recs = [r for r in recs if os.path.realpath(r["run_dir"]) in wanted]
        dsets = [d for d in report_lib.DATASETS if d in a.datasets]
        recs = [r for r in recs if r["eval_on"] in dsets
                and r["trained_on"] in report_lib.DATASETS]
        df = report_lib.build_cross_matrix(recs, dsets)
        os.makedirs(results_dir, exist_ok=True)
        mat_csv = os.path.join(results_dir, "cross_dataset_matrix.csv")
        df.to_csv(mat_csv, index=False, float_format="%.5f")
        sum_md = os.path.join(results_dir, "cross_dataset_summary.md")
        missing = report_lib.cross_coverage(
            df, sorted({r["model"] for r in recs}), dsets)
        with open(sum_md, "w") as f:
            f.write(report_lib.cross_markdown(df, dsets))
            if missing:
                f.write("\n## Missing cells (not evaluated)\n\n"
                        + "\n".join(f"- {m}" for m in missing) + "\n")
        pub += [mat_csv, sum_md]
        pub += report_lib.plot_cross_heatmaps(
            df, Path(results_dir) / "figures", dsets)
        if missing:
            print(f"[cross][warn] {len(missing)} of the 3x3 cells have no "
                  f"result (listed in {sum_md})")
    except Exception as e:
        print(f"[cross][warn] publication matrix/figures not written: {e}")

    print(f"\nwrote:\n  {csv_path}\n  {pc_csv_path}\n  {md_path}\n  {json_path}")
    if heat_path:
        print(f"  {heat_path}")
    for pth in pub:
        print(f"  {pth}")
    print("\nMatrix (mAP50 / mAP50-95):")
    with open(md_path) as f:
        print(f.read())


if __name__ == "__main__":
    main()
