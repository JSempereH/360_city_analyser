"""A dataset is a folder of ``data/`` with a ``manifest.json`` listing its panoramas."""

from __future__ import annotations

import json
import re
from pathlib import Path

# Dataset ids are folder names: never a path that leaves data/.
DATASET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]*$")


def load_manifest(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid manifest: {path.name}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
        raise ValueError(f"manifest has no image list: {path.name}")
    return payload


def dataset_manifest(data_root: Path, dataset_id: str) -> dict:
    if not DATASET_ID.fullmatch(dataset_id):
        raise ValueError("invalid dataset id")
    return load_manifest(data_root / dataset_id / "manifest.json")
