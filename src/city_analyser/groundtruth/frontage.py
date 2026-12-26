"""The walls the panoramas can see, and the storeys of the cadastral parts behind them.

The cadastre splits a building into parts with one storey count each. Its
maximum may belong to a set-back attic or a body behind a courtyard that no
pedestrian sees. ``street_floors`` reads the parts along the photographed walls
instead. Walls are "photographed" by geometry alone: a clear line of sight over
the OSM footprints from a recorded camera position, as in ``building_index``.
No image and no model answer takes part, so the reference stays independent of
what it scores.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from shapely import points as shapely_points
from shapely.geometry import LineString
from shapely.strtree import STRtree

from ..building_index import DEFAULT_MAX_DISTANCE_M
from ..facade_geometry import (
    build_scene,
    free_space_offset,
    local_transformer,
    visible_facades,
)
from ..pose_search import (
    GPS_REPAIR_CLEARANCE_M,
    GPS_REPAIR_MAXIMUM_SHIFT_M,
    is_overhead,
)

SAMPLE_M = 0.5
# A sample of the OSM outline counts as seen this close to a visible wall interval (the interval lies on the outline).
# So each end of a wall may gain one sample (0.5 m), also around a corner.
SEEN_M = 0.3
# OSM and cadastral outlines of the same wall may be drawn this far apart.
MAX_OFFSET_M = 3.0
MIN_FRONTAGE_M = 2.0


def visible_walls(
    cameras: Iterable[tuple[float, float, list[dict[str, Any]]]], forward: Callable[..., Any], max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
) -> dict[str, list[LineString]]:
    """Visible wall intervals per OSM building, in the CRS of ``forward``; ``cameras`` are (longitude, latitude, nearby buildings)."""
    walls: dict[str, list[LineString]] = defaultdict(list)
    for longitude, latitude, features in cameras:
        recorded = build_scene(features, latitude, longitude)
        blocking = np.array([not is_overhead(feature.get("properties", {})) for feature in features], dtype=bool)
        repair = free_space_offset(recorded, blocking, GPS_REPAIR_CLEARANCE_M, GPS_REPAIR_MAXIMUM_SHIFT_M) or (0.0, 0.0)
        to_geographic = local_transformer(latitude, longitude)
        for facade in visible_facades(recorded.translated(*repair)):
            osm_id = str(features[facade.feature_index]["properties"].get("osm_id", ""))
            if not osm_id or facade.distance > max_distance_m:
                continue
            ends = np.array([facade.start, facade.end]) + np.array(repair)
            east, north = forward(*to_geographic.transform(ends[:, 0], ends[:, 1], direction="INVERSE"))
            walls[osm_id].append(LineString(zip(east, north)))
    return dict(walls)


def _seen_samples(footprint: Any, walls: list[LineString]) -> list[Any]:
    """Points every ``SAMPLE_M`` along the footprint's outline that lie on a visible wall: walls seen twice count once."""
    outline = footprint.boundary
    samples = []
    for line in getattr(outline, "geoms", [outline]):
        count = max(1, round(line.length / SAMPLE_M))
        samples.extend(line.interpolate((index + 0.5) / count, normalized=True) for index in range(count))
    if not samples or not walls:
        return []
    near = STRtree(walls).query(samples, predicate="dwithin", distance=SEEN_M)[0]
    return [samples[index] for index in np.unique(near)]


def street_floors(footprint: Any, walls: list[LineString], parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Storeys on the photographed walls: the median of the nearest parts' storeys, weighted by frontage length.

    ``parts`` hold ``floors`` and ``geometry``. The median is a storey count some part really has; the
    whole breakdown is kept. Returns ``floors`` ``None`` with a ``reason`` when too little wall can be read.
    """
    result: dict[str, Any] = {"floors": None, "spread": None, "frontage_m": 0.0, "by_floors": {}, "reason": None}
    if not parts:
        return {**result, "reason": "the cadastre gives no storeys for its parts"}
    samples = _seen_samples(footprint, walls)
    if not samples:
        return {**result, "reason": "no wall in line of sight of a panorama"}
    coordinates = shapely_points([(sample.x, sample.y) for sample in samples])
    nearest = STRtree([part["geometry"] for part in parts]).query_nearest(coordinates, max_distance=MAX_OFFSET_M, all_matches=False)[1]
    floors = np.sort(np.array([parts[index]["floors"] for index in nearest], dtype=int))
    frontage = len(floors) * SAMPLE_M
    result["frontage_m"] = round(frontage, 1)
    result["by_floors"] = {str(value): round(int(count) * SAMPLE_M, 1) for value, count in zip(*np.unique(floors, return_counts=True))}
    if frontage < MIN_FRONTAGE_M:
        return {**result, "reason": f"under {MIN_FRONTAGE_M:g} m of photographed wall lies on a cadastral part"}
    median = int(floors[(len(floors) - 1) // 2])
    deviation = np.sort(np.abs(floors - median))
    return {**result, "floors": median, "spread": int(deviation[(len(deviation) - 1) // 2])}
