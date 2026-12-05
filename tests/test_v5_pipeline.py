#!/usr/bin/env python3
"""End-to-end verification suite for the standardized v5.0 OBB pipeline.

Covers (all lightweight on CPU, <300 MB RAM, no GPU/Drive required):
1. All 11 custom PyTorch models (6 Dense + 5 DETR) forward pass in channels_last
   memory format (regression guard for the ars_detr/std/swin_obb .view() crash).
2. Alternating cost-ranked job ordering in training/run.py.
3. Full standardized pipeline: stage -> train -> inline eval (val+test) ->
   summary -> export with --loop-by model --eval-after-each --order alternating.
4. Stratified K-fold cross-validation (build_stratified_folds leakage/balance
   checks + 3-fold CV run + fold-level resume + cv_summary.{json,csv,md}).
5. Legacy CLI compatibility (training/train.py --dry-run).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestV5StandardizedPipeline(unittest.TestCase):
    def test_all_custom_models_channels_last_forward(self) -> None:
        """Every Dense & DETR model must run cleanly under channels_last (no .view() stride crash)."""
        from src.config import DENSE_SUITE_MODELS, DETR_SUITE_MODELS
        from src.models import get_model

        x = torch.randn(1, 3, 128, 128).to(memory_format=torch.channels_last)
        for name in list(DENSE_SUITE_MODELS) + list(DETR_SUITE_MODELS):
            det = get_model(name, device="cpu", num_classes=3)
            det.load()
            net = det.net.eval().to(memory_format=torch.channels_last)
            with torch.no_grad():
                out = net(x)
            self.assertIsNotNone(out, f"{name} returned None")

    def test_alternating_job_ordering(self) -> None:
        from training.run import order_jobs

        models = ["lsknet", "yolov8l-obb", "custom-obb", "yolo11l-obb", "ao2-detr"]
        ordered = order_jobs(models, "alternating")
        self.assertEqual(set(ordered), set(models))
        self.assertEqual(len(ordered), len(models))
        # First model should be one of the heaviest, second one of the lightest
        self.assertIn(ordered[0], {"yolov8l-obb", "yolo11l-obb"})
        self.assertIn(ordered[1], {"custom-obb", "lsknet"})

    def test_full_pipeline_stage_train_eval_summary_export(self) -> None:
        from training import run as run_mod

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data_root = tmp / "data"
            stage_root = tmp / "staged"
            runs_dir = tmp / "runs"

            rc = run_mod.main(
                [
                    "--models", "custom-obb", "ao2-detr",
                    "--datasets", "mock",
                    "--steps", "stage,train,eval,summary,export",
                    "--order", "alternating",
                    "--loop-by", "model",
                    "--eval-after-each",
                    "--test",
                    "--device", "cpu",
                    "--no-auto-resume",
                    "--data-dir", str(data_root),
                    "--stage-dir", str(stage_root),
                    "--runs-dir", str(runs_dir),
                ]
            )
            self.assertEqual(rc, 0)

            for m in ("custom-obb", "ao2-detr"):
                rdir = runs_dir / "train" / f"mock_{m}"
                self.assertTrue((rdir / "eval_mock_val.json").is_file(), f"missing val eval for {m}")
                self.assertTrue((rdir / "eval_mock_test.json").is_file(), f"missing test eval for {m}")
                self.assertTrue((rdir / "class_schema.json").is_file(), f"missing class_schema for {m}")

            # Verify summary.csv includes v4.3 macro_f1_test & miou_test columns
            summary_csv = runs_dir / "summary.csv"
            self.assertTrue(summary_csv.is_file())
            with summary_csv.open(encoding="utf-8") as f:
                srows = list(csv.DictReader(f))
            self.assertEqual(len(srows), 2)
            for r in srows:
                self.assertEqual(r["eval_status"], "verified")
                self.assertIn("macro_f1_test", r)
                self.assertIn("miou_test", r)

            # Verify export_results.py populates precision, recall, f1, fps, mean_latency_ms
            latest_csv = runs_dir / "excel_export" / "summary_latest.csv"
            self.assertTrue(latest_csv.is_file())
            with latest_csv.open(encoding="utf-8") as f:
                erows = list(csv.DictReader(f))
            self.assertEqual(len(erows), 2)
            for r in erows:
                self.assertNotEqual(r["precision"], "")
                self.assertNotEqual(r["recall"], "")
                self.assertNotEqual(r["f1"], "")
                self.assertNotEqual(r["fps"], "")
                self.assertNotEqual(r["mean_latency_ms"], "")

            cw_csv = runs_dir / "excel_export" / "class_wise_all.csv"
            with cw_csv.open(encoding="utf-8") as f:
                crows = list(csv.DictReader(f))
            self.assertGreaterEqual(len(crows), 10)
            self.assertIn("mIoU", crows[0])

    def test_stratified_kfold_cv_and_resume(self) -> None:
        from tests.mock_data import create_mock_dataset
        from training.cross_validate import build_stratified_folds, run_cross_validation

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data_root = tmp / "data"
            runs_dir = tmp / "runs"
            cv_cache = tmp / "cv_cache"
            create_mock_dataset("mock", data_root, num_train=6, num_val=3, img_size=(160, 160))

            # 1. Verify zero test leakage & disjoint folds
            class_names, pool, fold_indices, test_info = build_stratified_folds(
                "mock", data_root, folds=3, seed=42
            )
            self.assertEqual(len(pool), 9)
            self.assertEqual(len(fold_indices), 3)
            flat = [i for fl in fold_indices for i in fl]
            self.assertEqual(sorted(flat), list(range(9)))
            pool_imgs = {e["image_path"] for e in pool}
            test_imgs = {e["image_path"] for e in test_info["entries"]}
            self.assertTrue(pool_imgs.isdisjoint(test_imgs), "held-out test leaked into CV pool!")

            # 2. Run 3-fold CV on custom-obb (CPU smoke)
            summary = run_cross_validation(
                model="custom-obb",
                dataset="mock",
                data_root=data_root,
                runs_dir=runs_dir,
                folds=3,
                seed=42,
                device="cpu",
                auto_resume=False,
                test_mode=True,
                cv_cache_dir=cv_cache,
            )
            self.assertEqual(summary["completed_folds"], 3)
            self.assertIsNotNone(summary["aggregate"]["map50"]["mean"])
            cv_dir = runs_dir / "cv" / "mock_custom-obb"
            self.assertTrue((cv_dir / "cv_summary.json").is_file())
            self.assertTrue((cv_dir / "cv_summary.csv").is_file())
            self.assertTrue((cv_dir / "cv_summary.md").is_file())

            # 3. Verify resume skips all 3 completed folds (elapsed_s == 0.0)
            resumed = run_cross_validation(
                model="custom-obb",
                dataset="mock",
                data_root=data_root,
                runs_dir=runs_dir,
                folds=3,
                seed=42,
                device="cpu",
                auto_resume=True,
                test_mode=True,
                cv_cache_dir=cv_cache,
            )
            self.assertEqual(resumed["completed_folds"], 3)
            self.assertTrue(all(f["elapsed_s"] == 0.0 for f in resumed["fold_results"]))

    def test_legacy_train_cli_dry_run(self) -> None:
        proc = subprocess.run(
            [sys.executable, "training/train.py", "--models", "custom-obb", "--datasets", "visdrone", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_run_py_cv_mode(self) -> None:
        from training import run as run_mod

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            runs_dir = tmp_p / "runs"
            rc = run_mod.main([
                "--mode", "cv",
                "--models", "custom-obb",
                "--datasets", "mock",
                "--cv-folds", "2",
                "--data-dir", str(tmp_p / "data"),
                "--stage-dir", str(tmp_p / "staged"),
                "--runs-dir", str(runs_dir),
                "--device", "cpu",
                "--test",
                "--no-auto-resume",
            ])
            self.assertEqual(rc, 0)
            cv_dir = runs_dir / "cv" / "mock_custom-obb"
            self.assertTrue((cv_dir / "cv_summary.json").is_file())
            summary = json.loads((cv_dir / "cv_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["completed_folds"], 2)

    def test_cross_dataset_eval_full_v43_metrics_and_manifestless_run(self) -> None:
        import os
        from tests.mock_data import create_mock_dataset
        from src.models import get_model
        from training import cross_eval
        import torch

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data_root = tmp / "data"
            runs_dir = tmp / "runs"
            res_dir = tmp / "results"

            # Create tiny synthetic visdrone, dota, codrone splits in cleaned 8-class layout
            from training.common import CLASSES as CANONICAL_CLASSES
            for ds in ("visdrone", "dota", "codrone"):
                create_mock_dataset("mock", tmp / f"raw_{ds}", num_train=2, num_val=2, img_size=(160, 160))
                raw_ds = tmp / f"raw_{ds}" / "mock"
                ds_dir = data_root / ds
                ds_dir.mkdir(parents=True, exist_ok=True)
                for split in ("train", "val", "test"):
                    (ds_dir / split).mkdir(exist_ok=True)
                    for sub in ("images", "labels"):
                        os.symlink(raw_ds / sub / split, ds_dir / split / sub)
                yaml_lines = [
                    f"path: {ds_dir.resolve()}",
                    "train: train/images",
                    "val: val/images",
                    "test: test/images",
                    "names:",
                ] + [f"  {i}: {name}" for i, name in enumerate(CANONICAL_CLASSES)]
                (ds_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

            # Build a manifest-less run dir named visdrone_custom-obb (like standalone Colab runs)
            run_dir = runs_dir / "train" / "visdrone_custom-obb"
            (run_dir / "weights").mkdir(parents=True)
            det = get_model("custom-obb", device="cpu", num_classes=8)
            det.load()
            torch.save(det.net.state_dict(), run_dir / "weights" / "best.pt")

            # Verify run_info infers trained_on & model from folder name without run_manifest.json
            info = cross_eval.run_info(str(run_dir))
            self.assertEqual(info["trained_on"], "visdrone")
            self.assertEqual(info["model"], "custom-obb")

            # Evaluate visdrone_custom-obb across ALL THREE datasets: visdrone, dota, codrone
            cross_eval.main([
                "--runs-dir", str(runs_dir),
                "--results-dir", str(res_dir),
                "--data-root", str(data_root),
                "--datasets", "visdrone", "dota", "codrone",
                "--split", "test",
                "--imgsz", "160",
                "--batch", "2",
                "--device", "cpu",
            ])

            # 1. Per-dataset v4.3 eval JSON saved in run_dir for all 3 datasets
            from training import common as _common
            for ds in ("visdrone", "dota", "codrone"):
                jf = run_dir / f"eval_{ds}_test.json"
                self.assertTrue(jf.is_file(), f"missing {jf}")
                data = json.loads(jf.read_text(encoding="utf-8"))
                self.assertEqual(data["metric_version"], _common.CURRENT_METRIC_VERSION)
                self.assertIn("accounting", data)
                self.assertIn("iou_mean", data["accounting"])
                self.assertIn("per_class", data)

            # 2. cross_eval.csv has all 3 rows + full v4.3 metric columns
            ce_csv = runs_dir / "cross_eval.csv"
            self.assertTrue(ce_csv.is_file())
            with ce_csv.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual({r["eval_on"] for r in rows}, {"visdrone", "dota", "codrone"})
            for r in rows:
                self.assertEqual(r["trained_on"], "visdrone")
                self.assertEqual(r["model"], "custom-obb")
                for col in ("map50", "map75", "map50_95", "macro_precision", "macro_recall", "macro_f1", "tp", "fp", "fn", "imgs_per_sec"):
                    self.assertIn(col, r)

            # 3. cross_eval_per_class.csv has per-class rows for all 3 datasets
            pc_csv = runs_dir / "cross_eval_per_class.csv"
            self.assertTrue(pc_csv.is_file())
            with pc_csv.open(encoding="utf-8") as f:
                pc_rows = list(csv.DictReader(f))
            self.assertGreaterEqual(len(pc_rows), 3 * 8)
            self.assertIn("iou_mean", pc_rows[0])

            # 4. cross_eval.md & cross_eval.json written cleanly
            self.assertIn("Detailed metrics per (run, dataset)", (runs_dir / "cross_eval.md").read_text(encoding="utf-8"))
            self.assertTrue((runs_dir / "cross_eval.json").is_file())

    def test_std_windowed_attention_and_detr_numerical_stability(self) -> None:
        import torch
        from src.models import get_model
        from src.models.base import safe_atan2_vec
        from src.training.detr_loss import DETROBBLoss
        from src.training.train_detr import extract_detr_predictions

        # 1. safe_atan2_vec must produce finite forward & backward even at exact (0, 0)
        z = torch.zeros((2, 4, 2), dtype=torch.float32, requires_grad=True)
        ang = safe_atan2_vec(z)
        self.assertTrue(torch.isfinite(ang).all())
        ang.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

        # 2. STD windowed attention handles arbitrary & large feature maps cleanly (no O((HW)^2) blowup)
        std_det = get_model("std", device="cpu", num_classes=8)
        std_det.load()
        std_det.net.eval()
        with torch.no_grad():
            for h, w in ((136, 152), (256, 256)):
                preds, (fh, fw) = std_det.net(torch.randn(1, 3, h, w))
                self.assertEqual((fh, fw), (h // 8, w // 8))
                self.assertEqual(preds["cls_logits"].shape, (1, fh * fw, 8))
                self.assertTrue(torch.isfinite(preds["cls_logits"]).all())

        # 3. All 5 DETR models: finite forward + loss + backward + small initial box prior (< 0.25)
        crit = DETROBBLoss(num_classes=8)
        targets = [{
            "labels": torch.tensor([0, 2], dtype=torch.long),
            "boxes": torch.tensor([[32.0, 40.0, 12.0, 8.0, 15.0], [90.0, 80.0, 14.0, 10.0, 45.0]], dtype=torch.float32),
        }]
        for name in ("ao2-detr", "ars-detr", "oriented-former", "rhino", "rio-detr"):
            det = get_model(name, device="cpu", num_classes=8)
            det.load()
            det.net.train()
            x = torch.randn(1, 3, 128, 128)
            out = det.net(x)
            logits, boxes, angles = extract_detr_predictions(out, name)
            self.assertTrue(torch.isfinite(logits).all(), f"{name}: non-finite logits")
            self.assertTrue(torch.isfinite(boxes).all(), f"{name}: non-finite boxes")
            self.assertTrue(torch.isfinite(angles).all(), f"{name}: non-finite angles")
            self.assertLess(float(boxes[..., 2:4].mean()), 0.25, f"{name}: initial box w/h too large")
            loss_dict = crit(logits, boxes, angles, targets, img_size=128, aux_outputs=out.get("aux_outputs"), model_name=name)
            loss_dict["total_loss"].backward()
            for p_name, p in det.net.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"{name}: non-finite grad in {p_name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
