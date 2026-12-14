"""Per-dataset SQLite index of the analysis metadata: which panoramas show each building, and their diagnostics.

The analysis is stored per panorama (``analysis/<image id>.json``), and questions
the viewer asks per building ("which panoramas show way/123?") would otherwise
read every one of those files on every click: linear in the dataset, minutes
for a city. The index answers them with one query.

It is derived data, rebuilt from the JSON files and never the reverse. Each
query first brings it up to date: every file is checked with ``stat``, files
whose size or modification time changed are read again and files that
disappeared are dropped. The check costs one directory listing (well under a
second for 100 000 panoramas) and also catches files rewritten in place, e.g.
by unpacking shared results over a dataset. Rows keep the analysis version
they were read with; callers ask for the current one. The index lives next to
the analyses, at ``<dataset>/analysis-index.sqlite``, and is not part of shared
results.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

INDEX_NAME = "analysis-index.sqlite"
# Bump when the tables or what is extracted into them change: the index is then rebuilt.
INDEX_SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    image_id TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, size INTEGER NOT NULL,
    version INTEGER, diagnostics TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS views (
    image_id TEXT NOT NULL, osm_id TEXT NOT NULL, pixels INTEGER NOT NULL, confidence REAL NOT NULL,
    facades INTEGER NOT NULL, geometry TEXT
);
CREATE INDEX IF NOT EXISTS views_by_building ON views (osm_id);
CREATE INDEX IF NOT EXISTS views_by_image ON views (image_id);
"""

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def index_path(dataset_dir: Path) -> Path:
    return dataset_dir / INDEX_NAME


def _lock(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(str(path), threading.Lock())


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=30)
    # WAL lets the viewer read while a batch run in another process refreshes the index.
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    return connection


def _open(path: Path) -> sqlite3.Connection:
    connection = _connect(path)
    connection.executescript(_SCHEMA)
    row = connection.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
    if row is None or row[0] != str(INDEX_SCHEMA_VERSION):
        with connection:
            connection.execute("DELETE FROM files")
            connection.execute("DELETE FROM views")
            connection.execute("INSERT OR REPLACE INTO meta VALUES ('schema', ?)", (str(INDEX_SCHEMA_VERSION),))
    return connection


def _analysis_files(analysis_dir: Path) -> dict[str, os.stat_result]:
    """Every ``*.json`` of the folder by stem. The ``-sfm`` and ``-nearby`` files are indexed too, harmlessly: queries
    join with the manifest's image ids, and those files carry no buildings or diagnostics."""
    files = {}
    try:
        entries = list(os.scandir(analysis_dir))
    except OSError:
        return files
    for entry in entries:
        name = entry.name
        if name.endswith(".json") and not name.startswith("."):
            try:
                files[name[:-5]] = entry.stat()
            except OSError:
                continue
    return files


def _rows(image_id: str, payload: Any) -> tuple[int | None, str, list[tuple[Any, ...]]]:
    if not isinstance(payload, dict):
        return None, "[]", []
    version = payload.get("version") if isinstance(payload.get("version"), int) else None
    diagnostics = payload.get("footprint_diagnostics")
    views = []
    buildings = payload.get("building_ids")
    for building in (buildings.values() if isinstance(buildings, dict) else ()):
        if not isinstance(building, dict) or not isinstance(building.get("osm_id"), str):
            continue
        geometry = building.get("footprint_geometry")
        views.append((
            image_id, building["osm_id"], int(building.get("pixels", 0)), float(building.get("confidence", 0.0)),
            int(building.get("facades", 0)), json.dumps(geometry) if geometry is not None else None,
        ))
    return version, json.dumps(diagnostics if isinstance(diagnostics, list) else []), views


def refresh(dataset_dir: Path) -> sqlite3.Connection:
    """An open connection to the dataset's index, brought up to date with its analysis folder."""
    path = index_path(dataset_dir)
    analysis_dir = dataset_dir / "analysis"
    with _lock(path):
        connection = _open(path)
        on_disk = _analysis_files(analysis_dir)
        known = {image_id: (mtime, size) for image_id, mtime, size in connection.execute("SELECT image_id, mtime_ns, size FROM files")}
        changed = [image_id for image_id, status in on_disk.items() if known.get(image_id) != (status.st_mtime_ns, status.st_size)]
        removed = [image_id for image_id in known if image_id not in on_disk]
        if changed or removed:
            with connection:
                for image_id in removed:
                    connection.execute("DELETE FROM files WHERE image_id = ?", (image_id,))
                    connection.execute("DELETE FROM views WHERE image_id = ?", (image_id,))
                for image_id in changed:
                    status = on_disk[image_id]
                    try:
                        payload = json.loads((analysis_dir / f"{image_id}.json").read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        payload = None  # a torn or vanished file: recorded as no analysis, read again once it changes
                    version, diagnostics, views = _rows(image_id, payload)
                    connection.execute("DELETE FROM views WHERE image_id = ?", (image_id,))
                    connection.executemany("INSERT INTO views VALUES (?, ?, ?, ?, ?, ?)", views)
                    connection.execute(
                        "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?)",
                        (image_id, status.st_mtime_ns, status.st_size, version, diagnostics),
                    )
        return connection


def building_views(dataset_dir: Path, osm_id: str, version: int, image_order: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Views of ``osm_id`` in analyses of ``version`` for the panoramas of ``image_order`` (image id -> manifest
    position), best evidence first, and the footprint geometry of the first of them in manifest order."""
    with closing(refresh(dataset_dir)) as connection:
        rows = connection.execute(
            "SELECT views.image_id, pixels, confidence, facades, geometry FROM views JOIN files USING (image_id) "
            "WHERE osm_id = ? AND version = ?", (osm_id, version),
        ).fetchall()
    rows = sorted((row for row in rows if row[0] in image_order), key=lambda row: image_order[row[0]])
    views = [{"image": image_id, "pixels": pixels, "confidence": confidence, "facades": facades} for image_id, pixels, confidence, facades, _ in rows]
    geometry = next((json.loads(row[4]) for row in rows if row[4] is not None), None)
    views.sort(key=lambda view: (-view["pixels"], view["image"]))
    return views, geometry


def diagnostics(dataset_dir: Path, version: int) -> dict[str, list[dict[str, Any]]]:
    """Footprint diagnostics of every analysis of ``version``, by image id."""
    with closing(refresh(dataset_dir)) as connection:
        rows = connection.execute("SELECT image_id, diagnostics FROM files WHERE version = ?", (version,)).fetchall()
    return {image_id: json.loads(text) for image_id, text in rows}
