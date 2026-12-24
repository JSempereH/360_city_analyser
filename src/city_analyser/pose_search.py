"""Camera pose refinement: the GPS position and heading that best explain the observed buildings.

Candidate poses (POSE_SEARCH_OFFSETS_M by POSE_SEARCH_HEADING_OFFSETS_DEG) are
scored by the IoU of the projected walls with the observed building mask at
1/8 resolution; a GPS fix inside a footprint is first moved to open space.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np

from . import facade_geometry
from .osm_footprints import facade_bottom_height, facade_render_height
from .panorama_geometry import level_elevations, level_matrix
from .wall_rendering import CAMERA_HEIGHT_M, leveled, render_scene_owners

POSE_SEARCH_OFFSETS_M = (-4.0, 0.0, 4.0)
POSE_SEARCH_HEADING_OFFSETS_DEG = (-6.0, 0.0, 6.0)
POSE_SEARCH_MAX_FACADE_DISTANCE_M = 45.0
POSE_MINIMUM_IOU_GAIN = 0.03
POSE_MINIMUM_IOU = 0.08
POSE_MINIMUM_RUNNER_UP_MARGIN = 0.01
# Candidates farther than this from the best pose count as rival hypotheses.
POSE_DISTINCT_POSITION_M = 4.5
POSE_DISTINCT_HEADING_DEG = 6.5
# Ground-line consistency in the pose score (_ground_spread): score = IoU - weight * spread. 0 keeps the IoU-only search.
POSE_GROUND_WEIGHT = 0.0
POSE_GROUND_MIN_COLUMNS = 8
POSE_GROUND_MIN_DEPRESSION_DEGREES = 3.0
# Spread charged to a candidate pose that sees too few facade bases to measure it.
POSE_GROUND_MISSING_SPREAD = 1.0
# GPS inside a footprint is moved to open street space this far from walls.
GPS_REPAIR_CLEARANCE_M = 1.0
GPS_REPAIR_MAXIMUM_SHIFT_M = 12.0
# Structures a street camera can legitimately stand under.
OVERHEAD_BUILDING_TYPES = frozenset({"roof", "canopy", "carport", "bridge"})


def _shift_camera_position(latitude: float, longitude: float, east: float, north: float) -> tuple[float, float]:
    pyproj = importlib.import_module("pyproj")
    distance = math.hypot(east, north)
    if distance == 0:
        return latitude, longitude
    bearing = math.degrees(math.atan2(east, north))
    shifted_longitude, shifted_latitude, _ = pyproj.Geod(ellps="WGS84").fwd(longitude, latitude, bearing, distance)
    return float(shifted_latitude), float(shifted_longitude)


def is_overhead(properties: dict[str, Any]) -> bool:
    building = str(properties.get("building", properties.get("building:part", ""))).strip().lower()
    return building in OVERHEAD_BUILDING_TYPES or facade_bottom_height(properties) > CAMERA_HEIGHT_M


def _ground_depressions(buildings: Any, camera_up: tuple[float, float, float] | None, step: int) -> Any:
    """Depression (radians below the true horizon) of the lowest building pixel in every ``step``-th column, NaN where
    a column has no building base clearly below the horizon. It depends only on the image, not on the pose."""
    height, width = buildings.shape
    columns = np.arange(0, width, step)
    sampled = buildings[:, columns]
    bases = height - 1 - sampled[::-1].argmax(axis=0)
    elevation = level_elevations(bases, columns, width, height, level_matrix(camera_up))
    visible = sampled.any(axis=0) & (elevation < -math.radians(POSE_GROUND_MIN_DEPRESSION_DEGREES))
    return np.where(visible, -elevation, np.nan)


def _ground_spread(wall_distance: Any, depression: Any) -> float | None:
    """Median absolute deviation of ``log(d tan b)`` over columns: 0 when one camera height explains every facade base."""
    usable = np.isfinite(wall_distance) & np.isfinite(depression)
    if usable.sum() < POSE_GROUND_MIN_COLUMNS:
        return None
    heights = np.log(wall_distance[usable] * np.tan(depression[usable]))
    return float(np.median(np.abs(heights - np.median(heights))))


def _wall_extents(scene: Any, facades: list[Any]) -> tuple[Any, Any]:
    """Top and bottom of each facade's wall relative to the camera, as ``render_scene_owners`` draws them."""
    extents = scene.invariants.setdefault("wall_extents", {})
    for facade in facades:
        if facade.feature_index not in extents:
            properties = scene.features[facade.feature_index].get("properties", {})
            extents[facade.feature_index] = (facade_render_height(properties) - CAMERA_HEIGHT_M, facade_bottom_height(properties) - CAMERA_HEIGHT_M)
    return (np.array([extents[facade.feature_index][0] for facade in facades], dtype=np.float64),
            np.array([extents[facade.feature_index][1] for facade in facades], dtype=np.float64))


def _pose_fit(
    observed_buildings: Any, scene: Any, facades: list[Any], heading_degrees: float, camera_up: tuple[float, float, float] | None = None,
    depression: Any = None,
) -> tuple[float, float | None]:
    """Silhouette IoU of the projected walls with the observed buildings, and the ground-line spread when ``depression`` is given."""
    height, width = observed_buildings.shape
    if depression is None:
        # Only the union of the walls is compared, so no depth test is needed (facade_silhouette).
        tops, bottoms = _wall_extents(scene, facades)
        projected = leveled((facade_geometry.facade_silhouette(facades, heading_degrees, width, height, tops, bottoms),), camera_up)[0]
        spread = None
    else:
        owners, depth, _, _ = render_scene_owners(scene, facades, heading_degrees, width, height)
        owners, depth = leveled((owners, depth), camera_up)
        spread = _ground_spread(depth.min(axis=0), depression)
        projected = owners != 0
    union = int((observed_buildings | projected).sum())
    return (int((observed_buildings & projected).sum()) / union if union else 0.0), spread


def refine_camera_pose(
    buildings: Any, features: list[dict[str, Any]], camera_latitude: float, camera_longitude: float, heading_degrees: float,
    camera_up: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Refine a noisy recorded position and heading only when facade evidence clearly agrees."""
    full_scene = facade_geometry.build_scene(features, camera_latitude, camera_longitude)
    blocking = np.array([not is_overhead(feature.get("properties", {})) for feature in features], dtype=bool)
    repair = facade_geometry.free_space_offset(full_scene, blocking, GPS_REPAIR_CLEARANCE_M, GPS_REPAIR_MAXIMUM_SHIFT_M)
    base_east, base_north = repair if repair is not None else (0.0, 0.0)
    gps_repair_m = round(math.hypot(base_east, base_north), 2)
    wall_distances = facade_geometry.nearest_wall_distances(full_scene.translated(base_east, base_north))
    probe_features = [feature for feature, distance in zip(features, wall_distances) if distance <= POSE_SEARCH_MAX_FACADE_DISTANCE_M]
    base_latitude, base_longitude = _shift_camera_position(camera_latitude, camera_longitude, base_east, base_north)
    if not probe_features:
        return {
            "latitude": base_latitude, "longitude": base_longitude, "heading_degrees": heading_degrees,
            "facade_iou": 0.0, "facade_iou_gain": 0.0, "runner_up_iou": 0.0, "gps_repair_m": gps_repair_m,
            "accepted": False, "reason": "no_nearby_facades",
        }
    # A low-resolution, binary facade IoU is sufficient for a small local search
    # and avoids turning semantic segmentation into an expensive pose optimizer.
    # Wall visibility depends only on position, so it is solved once per offset
    # in the fixed local frame and reused for every heading. A camera recorded
    # inside a footprint searches around its repaired street position instead.
    observed = buildings[::8, ::8]
    probe_scene = facade_geometry.build_scene(probe_features, camera_latitude, camera_longitude)
    base_scene = probe_scene.translated(base_east, base_north)
    # The ground-line term (POSE_GROUND_WEIGHT) penalizes poses that put the walls at distances no single camera
    # height can reconcile with where the facades meet the street. It is skipped when the recorded pose has too few
    # visible facade bases to judge.
    depression = _ground_depressions(buildings, camera_up, 8) if POSE_GROUND_WEIGHT > 0 else None
    original_iou, original_spread = _pose_fit(observed, base_scene, facade_geometry.visible_facades(base_scene), heading_degrees, camera_up, depression)
    use_ground = original_spread is not None

    def combined(iou: float, spread: float | None) -> float:
        if not use_ground:
            return iou
        return iou - POSE_GROUND_WEIGHT * (spread if spread is not None else POSE_GROUND_MISSING_SPREAD)

    original_score = combined(original_iou, original_spread)
    candidates = []
    for east in POSE_SEARCH_OFFSETS_M:
        for north in POSE_SEARCH_OFFSETS_M:
            candidate_latitude, candidate_longitude = _shift_camera_position(camera_latitude, camera_longitude, base_east + east, base_north + north)
            shifted_scene = probe_scene.translated(base_east + east, base_north + north)
            shifted_facades = facade_geometry.visible_facades(shifted_scene)
            for heading_offset in POSE_SEARCH_HEADING_OFFSETS_DEG:
                candidate_heading = heading_degrees + heading_offset
                iou, spread = _pose_fit(observed, shifted_scene, shifted_facades, candidate_heading, camera_up, depression)
                candidates.append((
                    combined(iou, spread), -abs(east) - abs(north), -abs(heading_offset), candidate_latitude, candidate_longitude, candidate_heading,
                    east, north, heading_offset, iou, spread,
                ))
    candidates.sort(key=lambda candidate: candidate[:9], reverse=True)
    best_score, _, _, best_latitude, best_longitude, best_heading, best_east, best_north, best_offset, best_iou, best_spread = candidates[0]
    # Ambiguity means a clearly *different* pose fits almost as well; the
    # best pose's grid neighbors always score similarly on a smooth optimum.
    runner_up = max(
        (
            candidate[0] for candidate in candidates[1:]
            if math.hypot(candidate[6] - best_east, candidate[7] - best_north) > POSE_DISTINCT_POSITION_M
            or abs(candidate[8] - best_offset) > POSE_DISTINCT_HEADING_DEG
        ),
        default=original_score,
    )
    gain = best_score - original_score
    accepted = bool(
        best_iou >= POSE_MINIMUM_IOU
        and gain >= POSE_MINIMUM_IOU_GAIN
        and best_score - runner_up >= POSE_MINIMUM_RUNNER_UP_MARGIN
    )
    if not accepted:
        best_latitude, best_longitude, best_heading = base_latitude, base_longitude, heading_degrees
    if best_iou < POSE_MINIMUM_IOU:
        reason = "low_absolute_fit"
    elif gain < POSE_MINIMUM_IOU_GAIN:
        reason = "insufficient_gain"
    elif best_score - runner_up < POSE_MINIMUM_RUNNER_UP_MARGIN:
        reason = "ambiguous_best_pose"
    else:
        reason = "accepted"
    return {
        "latitude": best_latitude,
        "longitude": best_longitude,
        "heading_degrees": best_heading % 360.0,
        "facade_iou": round(original_iou, 4),
        "facade_iou_gain": round(gain if accepted else 0.0, 4),
        "best_facade_iou": round(best_iou, 4),
        "runner_up_iou": round(runner_up, 4),
        **({"ground_spread": round(original_spread, 4), "best_ground_spread": round(best_spread, 4) if best_spread is not None else None,
            "ground_weight": POSE_GROUND_WEIGHT} if use_ground and original_spread is not None else {}),
        "gps_repair_m": gps_repair_m,
        "accepted": accepted,
        "reason": reason,
    }
