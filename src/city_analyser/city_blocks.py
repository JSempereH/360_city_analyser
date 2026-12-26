"""City blocks: groups of neighboring buildings, for resampling and splits that respect the street layout.

Adjacent buildings look alike and share panoramas, so they are not independent
samples. The rule: OSM buildings whose footprints are at most ``MAX_GAP_M``
apart belong to one block, directly or through others, and the block is named
after its lowest OSM id. Roofs and canopies over a street do not join blocks.
All the footprints of the snapshot count, not only the analyzed ones, so a
building nobody photographed still joins its neighbors.

The gap allows for party walls drawn with a small space and for passages. It is
narrower than a street, although an alley under 3 m merges two blocks, which
only makes the groups larger. A block cut by the edge of the snapshot may be split.
"""

from __future__ import annotations

from typing import Any

from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform
from shapely.strtree import STRtree

from .pose_search import is_overhead

MAX_GAP_M = 3.0


def _order(osm_id: str) -> tuple[int, str]:
    number = osm_id.split("/")[1] if "/" in osm_id else ""
    return (int(number) if number.isdigit() else 0, osm_id)


def city_blocks(features: list[dict[str, Any]], max_gap_m: float = MAX_GAP_M) -> dict[str, str]:
    """``{building: block id}`` for every footprint in ``features``; overhead structures are blocks of their own."""
    if not features:
        return {}
    ids = [str(feature["properties"]["osm_id"]) for feature in features]
    first = shape(features[0]["geometry"]).centroid
    local = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={first.y:.8f} +lon_0={first.x:.8f} +datum=WGS84 +units=m", always_xy=True)
    footprints = [transform(local.transform, shape(feature["geometry"])).buffer(0) for feature in features]
    joins = [not is_overhead(feature["properties"]) for feature in features]
    parent = list(range(len(ids)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for one, other in zip(*STRtree(footprints).query(footprints, predicate="dwithin", distance=max_gap_m)):
        if one < other and joins[one] and joins[other]:
            parent[root(int(one))] = root(int(other))
    lowest: dict[int, str] = {}
    for index, osm_id in enumerate(ids):
        lowest[root(index)] = min(lowest.get(root(index), osm_id), osm_id, key=_order)
    return {osm_id: f"block/{lowest[root(index)]}" for index, osm_id in enumerate(ids)}
