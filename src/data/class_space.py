"""Dataset-specific foreground class heads and non-destructive compact label views.

Design invariants:
- Only TRAIN annotations choose a model's foreground class head. Validation and
  test splits can never enlarge the head; a class present in val/test but absent
  from train raises an explicit preflight error.
- The source dataset is never modified in place. Compact views live in local
  scratch storage (images symlinked, compacted YOLO-OBB labels copied).
- Evaluation scatters compact head predictions back into the dataset's canonical
  class slots via `resolve_head_mapping` / `remap_decoded_predictions` so all
  metrics, confusion matrices, and cross-dataset tables stay comparable.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

SCHEMA_FILENAME = "class_schema.json"
_VIEW_CACHE: Dict[Tuple[str, str, str], Tuple[str, Dict[str, Any]]] = {}


@dataclass(frozen=True)
class HeadMapping:
    """Mapping between a model's foreground head indices and an evaluation dataset's class indices."""

    head_class_names: Tuple[str, ...]
    eval_class_names: Tuple[str, ...]
    head_to_eval: np.ndarray  # int64 array of shape (head_num_classes,), -1 if unmapped
    is_identity: bool
    schema: Optional[Dict[str, Any]] = None

    @property
    def head_num_classes(self) -> int:
        return len(self.head_class_names)

    @property
    def eval_num_classes(self) -> int:
        return len(self.eval_class_names)


def clear_view_cache() -> None:
    """Clear the in-process prepared-view cache (primarily for tests)."""
    _VIEW_CACHE.clear()


def _validate_schema(data: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict):
        return None
    names = data.get("class_names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        return None
    return data


def read_schema_file(directory: str | Path) -> Optional[Dict[str, Any]]:
    """Read and validate `<directory>/class_schema.json` if present."""
    path = Path(directory) / SCHEMA_FILENAME
    if not path.is_file():
        return None
    try:
        return _validate_schema(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _inventory(dataset: str, data_root: Path) -> Dict[str, Any]:
    from src.data.dataset import AerialOBBDataset

    return {
        sp: AerialOBBDataset(dataset, data_root, split=sp, use_cache=False)
        for sp in ("train", "val", "test")
    }


def _read_label_bytes(sample: Dict[str, Any]) -> bytes:
    path = sample.get("label_path")
    if not path:
        return b""
    try:
        return Path(path).read_bytes()
    except OSError:
        return b""


def _parsed(raw: Any, sample: Dict[str, Any]) -> Dict[str, Any]:
    path = sample.get("label_path")
    return raw._parse_label_file(path) if path else {"fmt": "corners_norm", "items": []}


def _compute_fingerprints(
    root: Path,
    dataset: str,
    inventories: Dict[str, Any],
    source_names: List[str],
) -> Tuple[str, str]:
    """Compute (full_view_digest, train_label_fingerprint) using raw bytes/stats."""
    view_hash = hashlib.sha256()
    view_hash.update(b"class_view_v2\0")
    view_hash.update(str(root).encode("utf-8"))
    view_hash.update(b"\0")
    view_hash.update(dataset.encode("utf-8"))
    view_hash.update(b"\0")
    view_hash.update(json.dumps(source_names).encode("utf-8"))

    train_hash = hashlib.sha256()
    train_hash.update(b"train_labels_v2\0")
    train_hash.update(json.dumps(source_names).encode("utf-8"))

    for sp in ("train", "val", "test"):
        view_hash.update(f"\0split:{sp}\0".encode("utf-8"))
        for sample in inventories[sp].samples:
            img_path = Path(sample["image_path"])
            st = img_path.stat()
            lbl_bytes = _read_label_bytes(sample)
            view_hash.update(str(img_path).encode("utf-8"))
            view_hash.update(f"\0{st.st_size}:{st.st_mtime_ns}\0".encode("utf-8"))
            view_hash.update(lbl_bytes)
            view_hash.update(b"\0")
            if sp == "train":
                train_hash.update(img_path.name.encode("utf-8"))
                train_hash.update(b"\0")
                train_hash.update(lbl_bytes)
                train_hash.update(b"\0")

    return view_hash.hexdigest()[:24], train_hash.hexdigest()


def prepare_class_view(dataset: str, data_root: str | Path) -> Tuple[str, Dict[str, Any]]:
    """Build or reuse a non-destructive compact-label view derived from TRAIN only.

    Returns `(view_root, schema)`. If `data_root/<dataset>/class_schema.json`
    already exists, returns `(str(resolved_root), schema)` unchanged.
    """
    root = Path(data_root).resolve()
    existing = read_schema_file(root / dataset)
    if existing is not None:
        return str(root), existing

    inventories = _inventory(dataset, root)
    for sp, raw in inventories.items():
        if not raw.samples or not any(sample.get("label_path") for sample in raw.samples):
            raise ValueError(
                f"{dataset}/{sp}: missing images or ground-truth labels; no split fallback is allowed"
            )

    source_names = list(inventories["train"].class_names)
    view_key, train_fp = _compute_fingerprints(root, dataset, inventories, source_names)

    cache_key = (str(root), dataset, view_key)
    cached = _VIEW_CACHE.get(cache_key)
    if cached is not None and (Path(cached[0]) / dataset / SCHEMA_FILENAME).is_file():
        return cached

    base = Path(
        os.environ.get("OBB_CLASS_VIEW_CACHE", str(Path(tempfile.gettempdir()) / "obb_class_views"))
    )
    target_root = base / view_key
    target = target_root / dataset
    disk_schema = read_schema_file(target)
    if disk_schema is not None and disk_schema.get("train_fingerprint") == train_fp:
        result = (str(target_root), disk_schema)
        _VIEW_CACHE[cache_key] = result
        return result

    # Cache miss: parse annotations across splits and build view atomically.
    rows: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for sp in ("train", "val", "test"):
        raw = inventories[sp]
        rows[sp] = [(sample, _parsed(raw, sample)) for sample in raw.samples]

    present = sorted({int(it[0]) for _, p in rows["train"] for it in p["items"]})
    if not present:
        raise ValueError(f"{dataset}: no foreground training labels; refusing an empty head")

    for cid in present:
        if cid < 0 or cid >= len(source_names):
            raise ValueError(
                f"{dataset}/train: class id {cid} out of range for source classes ({len(source_names)})"
            )

    names = [source_names[i] for i in present]
    name_to_head = {name: idx for idx, name in enumerate(names)}

    observed_extras = sorted(
        {
            source_names[int(it[0])]
            for sp in ("val", "test")
            for _, p in rows[sp]
            for it in p["items"]
            if 0 <= int(it[0]) < len(source_names) and source_names[int(it[0])] not in name_to_head
        }
    )
    if observed_extras:
        raise ValueError(
            f"{dataset}: validation/test contains classes absent from training: {observed_extras}"
        )

    schema: Dict[str, Any] = {
        "version": 1,
        "dataset": dataset,
        "source_names": source_names,
        "source_ids": present,
        "head_to_canonical": present,
        "canonical_to_head": {
            str(i): (present.index(i) if i in present else -1)
            for i in range(len(source_names))
        },
        "class_names": names,
        "head_class_names": list(names),
        "num_classes": len(names),
        "selected_from": "train",
        "train_fingerprint": train_fp,
        "source_root": str(root),
    }

    base.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="building-", dir=base))
    dest = tmp_root / dataset
    try:
        from PIL import Image
        from src.data.augment import boxes_to_corners

        for sp, entries in rows.items():
            imdir, lbdir = dest / sp / "images", dest / sp / "labels"
            imdir.mkdir(parents=True, exist_ok=True)
            lbdir.mkdir(parents=True, exist_ok=True)
            for sample, parsed in entries:
                image = Path(sample["image_path"])
                (imdir / image.name).symlink_to(image.resolve())
                lines: List[str] = []
                size: Optional[Tuple[int, int]] = None
                for item in parsed["items"]:
                    old = int(item[0])
                    if old < 0 or old >= len(source_names):
                        raise ValueError(f"{dataset}/{sp}: class id {old} out of range")
                    name = source_names[old]
                    if name not in name_to_head:
                        raise ValueError(f"{dataset}/{sp}: unmapped label '{name}'")
                    cid = name_to_head[name]
                    if parsed["fmt"] == "corners_norm":
                        coords = item[1:]
                    else:
                        if size is None:
                            with Image.open(image) as im:
                                size = im.size
                        coords = (
                            boxes_to_corners(np.asarray([item[1:]], dtype=np.float32))[0]
                            / np.asarray(size, dtype=np.float32)
                        ).reshape(-1).tolist()
                    lines.append(f"{cid} " + " ".join(f"{float(v):.9g}" for v in coords))
                (lbdir / f"{image.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""),
                    encoding="utf-8",
                )

        yaml_dict = {
            "path": str(target),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "nc": len(names),
            "names": {i: n for i, n in enumerate(names)},
        }
        (dest / "dataset.yaml").write_text(
            yaml.safe_dump(yaml_dict, sort_keys=False), encoding="utf-8"
        )
        _atomic_write_json(dest / SCHEMA_FILENAME, schema)
        try:
            tmp_root.rename(target_root)
        except OSError:
            # Another worker/process finished building the identical content-addressed view.
            shutil.rmtree(tmp_root, ignore_errors=True)
            disk_schema = read_schema_file(target)
            if disk_schema is not None:
                schema = disk_schema
    except Exception:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise

    result = (str(target_root), schema)
    _VIEW_CACHE[cache_key] = result
    return result


def save_schema(run_dir: str | Path, schema: Dict[str, Any], resume: bool = False) -> Path:
    """Persist `class_schema.json` in `run_dir` and `run_dir/weights`, enforcing resume safety."""
    run_path = Path(run_dir)
    path = run_path / SCHEMA_FILENAME
    run_path.mkdir(parents=True, exist_ok=True)
    has_ckpt = any((run_path / "weights" / name).exists() for name in ("last.pt", "best.pt"))
    if resume and has_ckpt:
        old = read_schema_file(run_path)
        if old is None:
            raise ValueError(
                "Legacy checkpoint has no class mapping; use a fresh runs directory and --no-auto-resume"
            )
        if (
            old.get("class_names") != schema.get("class_names")
            or old.get("source_ids") != schema.get("source_ids")
            or old.get("train_fingerprint") != schema.get("train_fingerprint")
        ):
            raise ValueError(
                "Checkpoint class mapping changed; retrain in a fresh runs directory"
            )
    _atomic_write_json(path, schema)
    _atomic_write_json(run_path / "weights" / SCHEMA_FILENAME, schema)
    return path


def schema_for_weights(weights: str | Path) -> Optional[Dict[str, Any]]:
    """Locate the class schema for a weights file (sidecar JSON first, then embedded checkpoint)."""
    p = Path(weights)
    for folder in (p.parent, p.parent.parent):
        schema = read_schema_file(folder)
        if schema is not None:
            return schema
    if not p.is_file():
        return None
    try:
        from src.utils.security import safe_load_checkpoint

        checkpoint = safe_load_checkpoint(p, map_location="cpu", allow_unsafe_legacy=True)
        if isinstance(checkpoint, dict):
            return _validate_schema(checkpoint.get("class_schema"))
    except Exception:
        return None
    return None


def _normalize_yolo_names(yolo_names: Any) -> Optional[List[str]]:
    if isinstance(yolo_names, dict) and yolo_names:
        try:
            keys = sorted(int(k) for k in yolo_names.keys())
            return [str(yolo_names[k] if k in yolo_names else yolo_names[str(k)]) for k in keys]
        except (TypeError, ValueError, KeyError):
            return [str(v) for _, v in sorted(yolo_names.items(), key=lambda kv: str(kv[0]))]
    if isinstance(yolo_names, (list, tuple)) and yolo_names:
        return [str(n) for n in yolo_names]
    return None


def resolve_head_mapping(
    weights: str | Path,
    eval_class_names: Sequence[str],
    yolo_names: Any = None,
) -> HeadMapping:
    """Resolve the model's head class order and build a fast head->eval index LUT."""
    eval_names = tuple(str(n) for n in eval_class_names)
    schema = schema_for_weights(weights)
    if schema is not None:
        head_names = tuple(str(n) for n in schema["class_names"])
    else:
        parsed_yolo = _normalize_yolo_names(yolo_names)
        head_names = tuple(parsed_yolo) if parsed_yolo is not None else eval_names

    eval_index = {name: i for i, name in enumerate(eval_names)}
    lut = np.asarray([eval_index.get(name, -1) for name in head_names], dtype=np.int64)
    is_identity = (len(head_names) == len(eval_names)) and (head_names == eval_names)
    return HeadMapping(
        head_class_names=head_names,
        eval_class_names=eval_names,
        head_to_eval=lut,
        is_identity=is_identity,
        schema=schema,
    )


def remap_class_id(cls_id: int, mapping: HeadMapping) -> int:
    """Map a single head class index to an evaluation class index (-1 if unmapped/out-of-range)."""
    idx = int(cls_id)
    if idx < 0 or idx >= len(mapping.head_to_eval):
        return -1
    return int(mapping.head_to_eval[idx])


def remap_decoded_predictions(
    decoded: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    mapping: HeadMapping,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Scatter decoded `(boxes, scores, labels)` from head indices into eval class slots."""
    if mapping.is_identity:
        return decoded
    lut = mapping.head_to_eval
    n_head = len(lut)
    mapped: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for boxes, scores, labels in decoded:
        lbl = np.asarray(labels, dtype=np.int64)
        if lbl.size == 0:
            mapped.append((boxes, scores, lbl))
            continue
        in_range = (lbl >= 0) & (lbl < n_head)
        safe_lbl = np.where(in_range, lbl, 0)
        eval_ids = np.where(in_range, lut[safe_lbl], -1)
        keep = eval_ids >= 0
        mapped.append((boxes[keep], scores[keep], eval_ids[keep]))
    return mapped
