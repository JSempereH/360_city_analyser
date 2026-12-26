"""city-analyser-osm: pin, check and rebuild the OpenStreetMap footprints a dataset was analyzed against.

Footprints come from Overpass in cells of OSM_CELL_DEGREES, cached under
``data/.osm-cache``. A cached cell is refetched once it is older than
BUILDING_ANALYSIS_OSM_CACHE_DAYS, and OSM changes every day, so without a
pinned snapshot a later re-association, mask score or measurement can use other
footprints than the published analysis. Every analysis records
``footprints_sha256`` (OSM IDs, versions and corrections of the footprints it
used), which makes the mismatch detectable:

    uv run city-analyser-osm verify valencia-ciutat-vella
    uv run city-analyser-osm freeze valencia-ciutat-vella
    uv run city-analyser-osm rebuild valencia-ciutat-vella --date 2026-10-24T00:00:00Z --mismatched

``freeze`` marks the dataset's cells so they are never refetched. ``rebuild``
downloads cells as OSM was on a date (an Overpass attic query, so the snapshot
is reproducible by anyone from the date alone), keeps every replaced snapshot
under ``replaced/`` and freezes the result.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .analysis_cache import atomic_write_bytes
from .building_analysis import ANALYSIS_VERSION, panorama_analysis_files
from .footprint_corrections import apply_corrections, footprints_sha256
from .multi_view_analysis import panorama_coordinates
from .osm_footprints import (
    cell_buildings,
    fetch_osm_cell,
    nearby_buildings,
    osm_cell,
    osm_cell_path,
    read_osm_cell,
)

# Public Overpass servers are often busy; a failed cell is retried, then left as it was.
ATTEMPTS = 3
RETRY_SECONDS = 20
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def cached_buildings(images: Iterable[dict[str, Any]]) -> tuple[dict[tuple[int, int], list[dict[str, Any]]], list[str]]:
    """``({cell: buildings}, [missing cells])`` around the panoramas, from the disk snapshots only.

    Unlike ``nearby_buildings`` this never downloads, whatever a snapshot's age, so a comparison made
    months later reads the footprints and tags the analyses used. Accepted corrections are applied.
    """
    names = sorted({osm_cell(coordinates[1], coordinates[0]) for image in images if (coordinates := panorama_coordinates(image))})
    cells, missing = {}, []
    for cell in names:
        snapshot = read_osm_cell(*cell)
        if snapshot is None:
            missing.append(f"{cell[0]}_{cell[1]}")
        else:
            cells[cell] = apply_corrections(snapshot["features"])
    return cells, missing


def snapshot_features(images: Iterable[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """``({building: feature}, [missing cells])`` around the panoramas; the newest OSM version where cells overlap."""
    cells, missing = cached_buildings(images)
    features: dict[str, dict[str, Any]] = {}
    for feature in (feature for cell in cells.values() for feature in cell):
        known = features.setdefault(feature["properties"]["osm_id"], feature)
        if (feature["properties"].get("osm_version") or 0) > (known["properties"].get("osm_version") or 0):
            features[feature["properties"]["osm_id"]] = feature
    return {osm_id: features[osm_id] for osm_id in sorted(features)}, missing


def dataset_analyses(dataset_dir: Path) -> list[tuple[dict[str, Any], tuple[float, float]]]:
    """``(analysis, (longitude, latitude))`` of every current analysis with a recorded footprint hash.

    The cell is chosen by the recorded GPS position, as ``analyze_panorama`` does (refined poses never change it).
    """
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    images = {str(image["id"]): image for image in manifest.get("images", []) if isinstance(image, dict) and "id" in image}
    found = []
    for path in panorama_analysis_files(dataset_dir):
        analysis = json.loads(path.read_text(encoding="utf-8"))
        image = images.get(str(analysis.get("image_id")))
        coordinates = panorama_coordinates(image) if image else None
        if analysis.get("version") == ANALYSIS_VERSION and analysis.get("footprints_sha256") and coordinates is not None:
            found.append((analysis, coordinates))
    return found


def verify(dataset_dir: Path) -> dict[str, Any]:
    """Which analyses the cached footprints still reproduce, grouped by cell."""
    cells: dict[tuple[int, int], dict[str, list[str]]] = defaultdict(lambda: {"match": [], "mismatch": []})
    for analysis, (longitude, latitude) in dataset_analyses(dataset_dir):
        matches = footprints_sha256(nearby_buildings(latitude, longitude)) == analysis["footprints_sha256"]
        cells[osm_cell(latitude, longitude)]["match" if matches else "mismatch"].append(str(analysis["image_id"]))
    report = {}
    for cell, result in sorted(cells.items()):
        cached = read_osm_cell(*cell) or {}
        report[f"{cell[0]}_{cell[1]}"] = {
            **result, "fetched_at": cached.get("fetched_at"), "date": cached.get("date"), "frozen": bool(cached.get("frozen")),
        }
    return report


def freeze(dataset_dir: Path) -> list[str]:
    """Mark every cell the dataset's analyses use as frozen (never refetched); returns the cells changed."""
    changed = []
    for _, (longitude, latitude) in dataset_analyses(dataset_dir):
        cell = osm_cell(latitude, longitude)
        cached, path = read_osm_cell(*cell), osm_cell_path(*cell)
        if cached is None or path is None or cached.get("frozen"):
            continue
        cached["frozen"] = True
        atomic_write_bytes(path, json.dumps(cached).encode("utf-8"))
        changed.append(path.stem)
    return changed


def _fetch_with_retries(latitude_cell: int, longitude_cell: int, date: str, log: Any) -> bool:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            features = fetch_osm_cell(latitude_cell, longitude_cell, date=date, frozen=True)
        except RuntimeError as error:
            log(f"  {latitude_cell}_{longitude_cell}: attempt {attempt} failed ({str(error)[:160]})")
            time.sleep(RETRY_SECONDS * attempt)
            continue
        log(f"  {latitude_cell}_{longitude_cell}: {len(features)} footprints as of {date}")
        return True
    return False


def _cell_matches(dataset_dir: Path, name: str) -> int:
    cell_buildings.cache_clear()
    return len(verify(dataset_dir).get(name, {}).get("match", []))


def rebuild(dataset_dir: Path, dates: list[str], mismatched_only: bool, log: Any = print) -> dict[str, Any]:
    """Refetch the dataset's cells as OSM was on one of ``dates``, freeze them and verify again.

    With several dates, each cell keeps the snapshot that reproduces the most analyses (a cell is fetched once,
    so one date reproduces all of its analyses when it falls between that fetch and the next edit).
    """
    report = verify(dataset_dir)
    for name, result in report.items():
        if mismatched_only and not result["mismatch"]:
            continue
        latitude_cell, longitude_cell = (int(part) for part in name.split("_"))
        path = osm_cell_path(latitude_cell, longitude_cell)
        best = (len(result["match"]), path.read_bytes() if path is not None and path.is_file() else None)
        for date in dates:
            if not _fetch_with_retries(latitude_cell, longitude_cell, date, log):
                continue
            matches = _cell_matches(dataset_dir, name)
            log(f"  {name}: {matches} of {len(result['match']) + len(result['mismatch'])} analyses reproduced as of {date}")
            if matches > best[0] and path is not None:
                best = (matches, path.read_bytes())
            if not _remaining(dataset_dir, name):
                break
        if path is not None and best[1] is not None and path.read_bytes() != best[1]:
            atomic_write_bytes(path, best[1])  # the best snapshot tried (the others are kept under replaced/)
    cell_buildings.cache_clear()
    return verify(dataset_dir)


def _remaining(dataset_dir: Path, name: str) -> int:
    cell_buildings.cache_clear()
    return len(verify(dataset_dir).get(name, {}).get("mismatch", []))


def _summary(report: dict[str, Any]) -> str:
    match = sum(len(result["match"]) for result in report.values())
    mismatch = sum(len(result["mismatch"]) for result in report.values())
    return f"{match} analyses reproduced, {mismatch} not, over {len(report)} cells"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("verify", "check the cached footprints against every analysis' footprints_sha256"),
                       ("freeze", "never refetch the cells this dataset's analyses use")):
        commands.add_parser(name, help=text).add_argument("dataset")
    rebuilt = commands.add_parser("rebuild", help="refetch the dataset's cells as OSM was on a date, then freeze them")
    rebuilt.add_argument("dataset")
    rebuilt.add_argument("--date", required=True, action="append", help="UTC date and time, e.g. 2026-10-24T00:00:00Z; repeat to try several, best per cell")
    rebuilt.add_argument("--mismatched", action="store_true", help="only the cells with an analysis they do not reproduce")
    args = parser.parse_args()
    dataset_dir = args.data_root / args.dataset
    if not (dataset_dir / "manifest.json").is_file():
        parser.error(f"no dataset at {dataset_dir}")
    if args.command == "freeze":
        changed = freeze(dataset_dir)
        print(f"{len(changed)} cells frozen" + (f": {', '.join(changed)}" if changed else ""))
        return
    if args.command == "rebuild":
        if not all(ISO_DATE.fullmatch(date) for date in args.date):
            parser.error("--date must look like 2026-10-24T00:00:00Z")
        report = rebuild(dataset_dir, args.date, args.mismatched)
    else:
        report = verify(dataset_dir)
    for name, result in report.items():
        if result["mismatch"]:
            print(f"  {name}: {len(result['mismatch'])} not reproduced (fetched {result['fetched_at']}, date {result['date']}, frozen {result['frozen']})")
    print(_summary(report))
    if any(result["mismatch"] for result in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
