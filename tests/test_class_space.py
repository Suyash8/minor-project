#!/usr/bin/env python3
"""Regression & end-to-end tests for dataset-specific compact foreground heads.

Runs on CPU with zero external dependencies (works both directly via
`python tests/test_class_space.py` and under `pytest`).
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import CLEANED_DATASET_CLASSES
from src.data.class_space import (
    clear_view_cache,
    prepare_class_view,
    remap_class_id,
    remap_decoded_predictions,
    resolve_head_mapping,
    save_schema,
    schema_for_weights,
)
from src.data.dataset import AerialOBBDataset


def fixture_data(root: Path, ids=(2, 7), val_ids=None, test_ids=None) -> Path:
    for si, sp in enumerate(("train", "val", "test")):
        d = root / "codrone" / sp
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(exist_ok=True)
        if sp == "val" and val_ids is not None:
            labels = val_ids
        elif sp == "test" and test_ids is not None:
            labels = test_ids
        else:
            labels = ids
        for i in range(4):
            rng = np.random.default_rng(si * 10 + i)
            Image.fromarray(
                rng.integers(0, 255, (160, 160, 3), dtype=np.uint8)
            ).save(d / "images" / f"{sp}_{i}.jpg")
            (d / "labels" / f"{sp}_{i}.txt").write_text(
                "\n".join(f"{cid} .2 .2 .5 .2 .5 .4 .2 .4" for cid in labels) + "\n",
                encoding="utf-8",
            )
    (root / "codrone" / "dataset.yaml").write_text(
        yaml.safe_dump({"names": CLEANED_DATASET_CLASSES["codrone"]}),
        encoding="utf-8",
    )
    return root


class TestClassSpace(unittest.TestCase):
    def setUp(self) -> None:
        clear_view_cache()

    def test_nonprefix_compact_and_source_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root = fixture_data(tmp / "data", ids=(2, 7))
            src = root / "codrone/train/labels/train_0.txt"
            before = src.read_bytes()

            view, schema = prepare_class_view("codrone", root)
            self.assertEqual(schema["source_ids"], [2, 7])
            self.assertEqual(schema["head_to_canonical"], [2, 7])
            self.assertEqual(schema["class_names"], ["car", "motorcyclist"])
            self.assertEqual(schema["num_classes"], 2)
            self.assertEqual(src.read_bytes(), before)
            self.assertEqual(list(root.rglob("*.cache")), [])

            raw = AerialOBBDataset("codrone", Path(view), split="val")
            self.assertEqual(raw.class_names, ["car", "motorcyclist"])
            gt = raw.get_ground_truth(0, 160, 160)
            self.assertEqual(len(gt), 2)
            self.assertTrue(all(len(g["boxes"]) == 1 for g in gt))

            # Idempotent on an already-compacted view and fast cache hit on root.
            self.assertEqual(prepare_class_view("codrone", view)[0], view)
            self.assertEqual(prepare_class_view("codrone", root)[0], view)

    def test_val_only_class_cannot_expand_head(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = fixture_data(Path(td) / "data", ids=(2,), val_ids=(2, 7))
            with self.assertRaisesRegex(ValueError, "absent from training"):
                prepare_class_view("codrone", root)

    def test_single_and_identity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for label, ids in [("single", (7,)), ("identity", tuple(range(8)))]:
                root = fixture_data(tmp / label, ids=ids)
                _, schema = prepare_class_view("codrone", root)
                self.assertEqual(schema["source_ids"], list(ids))
                self.assertEqual(schema["num_classes"], len(ids))

    def test_resume_rejects_same_size_different_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            schema = {"class_names": ["car"], "source_ids": [2], "train_fingerprint": "aaa"}
            save_schema(run, schema)
            (run / "weights/last.pt").write_bytes(b"fake")
            with self.assertRaisesRegex(ValueError, "mapping changed"):
                save_schema(
                    run,
                    {"class_names": ["bus"], "source_ids": [5], "train_fingerprint": "aaa"},
                    resume=True,
                )
            (run / "class_schema.json").unlink()
            with self.assertRaisesRegex(ValueError, "Legacy"):
                save_schema(run, schema, resume=True)

    def test_empty_train_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = fixture_data(Path(td) / "empty", ids=())
            with self.assertRaisesRegex(ValueError, "empty head"):
                prepare_class_view("codrone", root)

    def test_missing_test_not_validation_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = fixture_data(Path(td) / "data")
            shutil.rmtree(root / "codrone/test")
            with self.assertRaisesRegex(ValueError, "no split fallback"):
                prepare_class_view("codrone", root)

    def test_train_label_change_invalidates_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root = fixture_data(tmp / "data")
            _, old = prepare_class_view("codrone", root)
            run = tmp / "run"
            save_schema(run, old)
            (run / "weights/last.pt").write_bytes(b"fake")
            label = root / "codrone/train/labels/train_0.txt"
            label.write_text(label.read_text().replace(".5", ".6"), encoding="utf-8")
            _, new = prepare_class_view("codrone", root)
            self.assertEqual(old["class_names"], new["class_names"])
            self.assertNotEqual(old["train_fingerprint"], new["train_fingerprint"])
            with self.assertRaisesRegex(ValueError, "mapping changed"):
                save_schema(run, new, resume=True)

    def test_head_mapping_and_remapping_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "weights" / "best.pt"
            w.parent.mkdir(parents=True)
            torch.save({"class_schema": {"class_names": ["car", "motorcyclist"]}}, w)
            # Embedded schema loads even without sidecar JSON
            embedded = schema_for_weights(w)
            self.assertIsNotNone(embedded)
            self.assertEqual(embedded["class_names"], ["car", "motorcyclist"])

            canonical = CLEANED_DATASET_CLASSES["codrone"]  # 8 classes
            mapping = resolve_head_mapping(w, canonical)
            self.assertFalse(mapping.is_identity)
            self.assertEqual(mapping.head_num_classes, 2)
            self.assertEqual(mapping.eval_num_classes, 8)
            self.assertEqual(remap_class_id(0, mapping), canonical.index("car"))
            self.assertEqual(remap_class_id(1, mapping), canonical.index("motorcyclist"))
            self.assertEqual(remap_class_id(2, mapping), -1)  # out of range
            self.assertEqual(remap_class_id(-1, mapping), -1)

            # Remap handles empty arrays + out-of-range labels cleanly
            decoded = [
                (np.zeros((0, 5), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)),
                (
                    np.ones((3, 5), dtype=np.float32),
                    np.array([0.9, 0.8, 0.7], dtype=np.float32),
                    np.array([0, 99, 1], dtype=np.int64),
                ),
            ]
            remapped = remap_decoded_predictions(decoded, mapping)
            self.assertEqual(len(remapped[0][2]), 0)
            self.assertEqual(remapped[1][2].tolist(), [canonical.index("car"), canonical.index("motorcyclist")])
            self.assertTrue(np.allclose(remapped[1][1], np.array([0.9, 0.7], dtype=np.float32)))

    def test_end_to_end_compact_head_dense_and_detr_eval(self) -> None:
        """Train/build 2-class compact checkpoints (Dense & DETR) and evaluate in 8-class canonical space."""
        from src.models import get_model
        from src.training.engine_common import save_training_checkpoint
        from training.evaluate import evaluate_run

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data_root = fixture_data(tmp / "data", ids=(2, 7))
            _, schema = prepare_class_view("codrone", data_root)
            self.assertEqual(schema["num_classes"], 2)

            for model_name in ("custom-obb", "ao2-detr"):
                run_dir = tmp / "runs" / "train" / f"codrone_{model_name}"
                save_schema(run_dir, schema)
                det = get_model(model_name, device="cpu", num_classes=2)
                det.load()
                # Verify model head actually has 2 foreground classes (DETR has 2 + 1 bg)
                if model_name == "ao2-detr":
                    self.assertEqual(det.net.cls_head.out_features, 3)
                else:
                    self.assertEqual(det.num_classes, 2)
                ckpt_path = run_dir / "weights" / "best.pt"
                save_training_checkpoint(ckpt_path, model_state=det.net.state_dict(), epoch=1)
                (run_dir / "run_manifest.json").write_text(
                    json.dumps({"model": model_name, "dataset": "codrone"}), encoding="utf-8"
                )

                res = evaluate_run(
                    run_dir=str(run_dir),
                    dataset="codrone",
                    split="test",
                    data_root=str(data_root),
                    imgsz=160,
                    batch=2,
                    device="cpu",
                    max_batches=2,
                    save=True,
                )
                self.assertEqual(res["head_num_classes"], 2)
                self.assertEqual(res["head_class_names"], ["car", "motorcyclist"])
                self.assertEqual(len(res["class_names"]), 8)
                self.assertEqual(len(res["per_class"]), 8)
                # Only car (id 2) and motorcyclist (id 7) have GT instances in the fixture
                by_name = {d["name"]: d for d in res["per_class"]}
                self.assertEqual(by_name["car"]["instances"], 4)
                self.assertEqual(by_name["motorcyclist"]["instances"], 4)
                self.assertEqual(by_name["bus"]["instances"], 0)
                self.assertEqual(res["accounting"]["instances"], 8)

    def test_current_run_excel_export_has_per_class_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            run = tmp / "runs/train/codrone_custom-obb"
            run.mkdir(parents=True)
            (run / "run_manifest.json").write_text(
                json.dumps({"model": "custom-obb", "dataset": "codrone"}), encoding="utf-8"
            )
            (run / "eval_codrone_test.json").write_text(
                json.dumps(
                    {
                        "model": "custom-obb",
                        "dataset": "codrone",
                        "split": "test",
                        "map50": 0.2,
                        "map50_95": 0.1,
                        "per_class": [
                            {
                                "name": "car",
                                "instances": 1,
                                "tp": 1,
                                "fp": 0,
                                "fn": 0,
                                "precision": 1.0,
                                "recall": 1.0,
                                "f1": 1.0,
                                "ap50": 1.0,
                                "ap75": 1.0,
                                "ap50_95": 1.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # Corrupt eval JSON should be skipped gracefully, not crash export
            (run / "eval_broken_test.json").write_text("{corrupt", encoding="utf-8")
            out = tmp / "export"
            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/export_results.py",
                    "--results-root",
                    str(tmp / "runs"),
                    "--output-dir",
                    str(out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            with (out / "class_wise_all.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["class"], "car")


if __name__ == "__main__":
    unittest.main(verbosity=2)
