"""Join a satellite height product (GlobalBuildingAtlas LoD1) to the dataset's footprints and combine it with street heights.

GlobalBuildingAtlas merges attached buildings and its polygons differ from OSM's, so heights are transferred by
overlap area instead of one-to-one matching.

Its heights are CC BY-NC 4.0: values derived from them are for non-commercial use. No command uses this module yet.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from shapely.strtree import STRtree

MIN_COVERED = 0.3
# Sources farther apart than this many joint sigmas are not averaged silently: the building is marked for review.
MAX_DISAGREEMENT_SIGMAS = 3.0


def transfer_heights(footprints: Mapping[str, Any], polygons: Sequence[Any], heights: Sequence[float]) -> dict[str, tuple[float, float]]:
    """``{building: (height, share of the footprint covered)}``, both inputs in one projected CRS."""
    tree = STRtree(list(polygons))
    result = {}
    for building, footprint in footprints.items():
        area = total = 0.0
        for index in tree.query(footprint):
            value = float(heights[int(index)])
            overlap = footprint.intersection(polygons[int(index)]).area
            if overlap > 0 and math.isfinite(value) and value > 0:
                area, total = area + overlap, total + overlap * value
        if footprint.area > 0 and area / footprint.area >= MIN_COVERED:
            result[building] = (total / area, min(area / footprint.area, 1.0))
    return result


def combine(satellite: tuple[float, float] | None, street: tuple[float, float] | None) -> dict[str, Any] | None:
    """Inverse-variance mean of two ``(height, sigma)`` pairs. The sigmas must come from local reference data."""
    known = [item for item in (satellite, street) if item is not None]
    if not known:
        return None
    if len(known) == 1:
        return {"height_m": known[0][0], "sigma_m": known[0][1], "sources": 1, "review": False}
    weights = [1 / sigma**2 for _, sigma in known]
    value = sum(weight * height for weight, (height, _) in zip(weights, known)) / sum(weights)
    apart = abs(known[0][0] - known[1][0]) / math.hypot(known[0][1], known[1][1])
    return {"height_m": value, "sigma_m": math.sqrt(1 / sum(weights)) * max(1.0, apart), "sources": 2, "review": apart > MAX_DISAGREEMENT_SIGMAS}
