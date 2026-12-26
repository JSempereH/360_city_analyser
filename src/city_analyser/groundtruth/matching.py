"""Matching a dataset's OSM footprints one to one with the buildings of a reference source.

Every reference source (the Spanish cadastre, the French BDNB) publishes its own
footprints. A pair must be each other's best match and overlap with an
intersection over union of at least ``MIN_IOU``. Unmatched footprints are left
out, never guessed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from shapely.geometry import shape
from shapely.ops import transform
from shapely.strtree import STRtree

from ..building_analysis import panorama_analysis_files
from ..datasets import dataset_manifest
from ..multi_view_analysis import panorama_coordinates

MIN_IOU = 0.5
# Area around the panoramas whose reference buildings are read, in meters.
MARGIN_M = 150.0


def match(osm: dict[str, Any], reference: dict[str, Any], min_iou: float = MIN_IOU) -> list[tuple[str, str, float]]:
    """One-to-one pairs (osm id, reference id, IoU) that are each other's best match above ``min_iou``.

    ``osm`` maps ids to shapely geometries and ``reference`` maps ids to records with a ``geometry``, both in one projected CRS.
    """
    references = list(reference)
    tree = STRtree([reference[key]["geometry"] for key in references])
    scores: list[tuple[str, str, float]] = []
    for osm_id, geometry in osm.items():
        for index in tree.query(geometry):
            other = reference[references[int(index)]]["geometry"]
            union = geometry.union(other).area
            if union > 0:
                scores.append((osm_id, references[int(index)], geometry.intersection(other).area / union))
    best_osm: dict[str, tuple[str, float]] = {}
    best_reference: dict[str, tuple[str, float]] = {}
    for osm_id, key, iou in scores:
        if iou > best_osm.get(osm_id, ("", 0.0))[1]:
            best_osm[osm_id] = (key, iou)
        if iou > best_reference.get(key, ("", 0.0))[1]:
            best_reference[key] = (osm_id, iou)
    return sorted((osm_id, key, round(iou, 4)) for osm_id, (key, iou) in best_osm.items()
                  if iou >= min_iou and best_reference[key][0] == osm_id)


def unmatched(osm: dict[str, Any], reference: dict[str, Any], pairs: list[tuple[str, str, float]]) -> dict[str, dict[str, Any]]:
    """Why each OSM footprint without a pair has none, with the reference buildings it overlaps.

    ``one_to_many``: at least two reference buildings lie mostly inside it. ``many_to_one``: it lies mostly inside
    a larger one. ``low_overlap``: neither. ``no_counterpart``: it overlaps none by a tenth of either area.
    """
    matched = {osm_id for osm_id, _, _ in pairs}
    keys = list(reference)
    tree = STRtree([reference[key]["geometry"] for key in keys])
    out: dict[str, dict[str, Any]] = {}
    for osm_id, geometry in osm.items():
        if osm_id in matched:
            continue
        candidates = []
        for index in tree.query(geometry):
            other = reference[keys[int(index)]]["geometry"]
            shared = geometry.intersection(other).area
            inside, covers = (shared / area if area else 0.0 for area in (geometry.area, other.area))
            if max(inside, covers) >= 0.1:
                candidates.append({"reference": keys[int(index)], "iou": round(shared / geometry.union(other).area, 4),
                                   "osm_share": round(inside, 4), "reference_share": round(covers, 4)})
        candidates.sort(key=lambda item: (-item["iou"], item["reference"]))
        if not candidates:
            kind = "no_counterpart"
        elif sum(item["reference_share"] >= 0.5 for item in candidates) >= 2:
            kind = "one_to_many"
        elif any(item["osm_share"] >= 0.5 for item in candidates):
            kind = "many_to_one"
        else:
            kind = "low_overlap"
        out[osm_id] = {"kind": kind, "candidates": candidates}
    return out


def dataset_footprints(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    """OSM footprints (GeoJSON geometry) of the buildings the dataset's analyses name."""
    footprints: dict[str, dict[str, Any]] = {}
    for path in panorama_analysis_files(dataset_dir):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for record in (payload.get("building_ids") or {}).values():
            if isinstance(record, dict) and record.get("footprint_geometry") and record.get("osm_id"):
                footprints.setdefault(record["osm_id"], record["footprint_geometry"])
    return footprints


def panorama_points(data_root: Path, dataset_id: str) -> list[tuple[float, float]]:
    """(longitude, latitude) of every georeferenced panorama of the dataset."""
    points = [coordinates for image in dataset_manifest(data_root, dataset_id)["images"] if (coordinates := panorama_coordinates(image))]
    if not points:
        raise ValueError(f"{dataset_id} has no georeferenced panorama")
    return points


def median_point(points: list[tuple[float, float]]) -> tuple[float, float]:
    return sorted(point[0] for point in points)[len(points) // 2], sorted(point[1] for point in points)[len(points) // 2]


def projected_area(points: list[tuple[float, float]], epsg: int, margin_m: float = MARGIN_M) -> tuple[Callable[..., Any], tuple[float, float, float, float]]:
    """The WGS84 to ``epsg`` transform and the bounds, in that CRS, of the panoramas plus ``margin_m``."""
    from pyproj import Transformer

    forward = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    projected = [forward(*point) for point in points]
    return forward, (min(x for x, _ in projected) - margin_m, min(y for _, y in projected) - margin_m,
                     max(x for x, _ in projected) + margin_m, max(y for _, y in projected) + margin_m)


def projected_footprints(dataset_dir: Path, forward: Callable[..., Any], footprints: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """The dataset's OSM footprints as shapely geometries in the CRS ``forward`` projects to."""
    return {osm_id: transform(forward, shape(geometry)) for osm_id, geometry in (dataset_footprints(dataset_dir) if footprints is None else footprints).items()}
