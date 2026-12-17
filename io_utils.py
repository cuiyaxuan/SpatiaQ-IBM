"""Small, deterministic serialization helpers."""

import csv
import json
import os
import uuid
from pathlib import Path

import numpy as np

from config import PROJECT_DIR


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(rows, path):
    if not rows:
        raise ValueError("manifest has no rows")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def portable_path(path):
    """Return a path relative to the project when possible, so records can be shared."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def load_block(path):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    saved = np.load(path, allow_pickle=False)
    return {key: saved[key] for key in saved.files}



