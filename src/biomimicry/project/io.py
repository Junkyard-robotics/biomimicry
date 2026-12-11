"""Deterministic file writers and hashing (V7): same content, same bytes."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_EPOCH = (1980, 1, 1, 0, 0, 0)


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def hash_obj(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def clean(obj: Any, digits: int = 6) -> Any:
    """Plain JSON types with rounded floats; NaN becomes None (unknown is null)."""
    if isinstance(obj, dict):
        return {str(k): clean(v, digits) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean(v, digits) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist(), digits)
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        v = float(obj)
        if v != v or v in (float("inf"), float("-inf")):
            return None
        r = round(v, digits)
        return 0.0 if r == 0 else r
    if hasattr(obj, "value") and not isinstance(obj, str):  # enum
        return obj.value
    return obj


def _scalar_list(v: Any) -> bool:
    return isinstance(v, list) and all(not isinstance(i, dict | list) for i in v)


def _dump(obj: Any, indent: int) -> str:
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        rows = [f"{pad} {json.dumps(k)}: {_dump(v, indent + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(rows) + f"\n{pad}}}"
    if isinstance(obj, list):
        if _scalar_list(obj) or (obj and all(_scalar_list(i) for i in obj) and len(obj) > 8):
            return json.dumps(obj, separators=(",", ":"))
        if not obj:
            return "[]"
        rows = [f"{pad} {_dump(v, indent + 1)}" for v in obj]
        return "[\n" + ",\n".join(rows) + f"\n{pad}]"
    return json.dumps(obj)


def dumps_json(obj: Any, digits: int = 6) -> str:
    """Readable JSON: objects indented, lists of numbers on one line."""
    return _dump(clean(obj, digits), 0) + "\n"


def write_json(path: Path, obj: Any, digits: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_json(obj, digits))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def write_yaml(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(clean(obj), sort_keys=False, allow_unicode=True, width=100))


def read_yaml(path: Path) -> Any:
    return yaml.safe_load(Path(path).read_text())


def npz_bytes(arrays: dict[str, np.ndarray], meta: dict | None = None) -> bytes:
    """An ``.npz`` archive without timestamps. ``meta`` is stored as JSON under ``__meta__``."""
    buf = io.BytesIO()
    items = dict(arrays)
    if meta is not None:
        items["__meta__"] = np.frombuffer(
            json.dumps(clean(meta), sort_keys=True).encode(), dtype=np.uint8
        )
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(items):
            raw = io.BytesIO()
            arr = np.asarray(items[name])
            np.lib.format.write_array(
                raw, np.ascontiguousarray(arr) if arr.ndim else arr, allow_pickle=False
            )
            info = zipfile.ZipInfo(name + ".npy", date_time=_EPOCH)
            info.external_attr = 0o644 << 16
            archive.writestr(info, raw.getvalue())
    return buf.getvalue()


def write_npz(path: Path, arrays: dict[str, np.ndarray], meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(npz_bytes(arrays, meta))


def read_npz(path: Path) -> tuple[dict[str, np.ndarray], dict | None]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files if k != "__meta__"}
        meta = json.loads(bytes(data["__meta__"]).decode()) if "__meta__" in data.files else None
    return arrays, meta
