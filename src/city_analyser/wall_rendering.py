"""OSM walls drawn into a panorama: owner and depth buffers, and the leveling of tilted cameras.

``facade_geometry`` decides which walls a camera sees; this module rasterizes
them nearest-first at a panorama's resolution and heading, and resamples the
result into a tilted camera's frame (``camera_up``).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import numpy as np

from . import facade_geometry
from .osm_footprints import facade_bottom_height, facade_render_height
from .panorama_geometry import level_matrix

CAMERA_HEIGHT_M = 1.7
# Tilts smaller than this are left as they are: the projection moves by under a pixel row per few meters.
LEVEL_MIN_TILT_DEGREES = 0.5


def render_scene_owners(
    scene: Any, facades: list[Any], heading_degrees: float, width: int, height: int,
) -> tuple[Any, Any, list[dict[str, Any]], dict[str, int]]:
    """Rasterize visible walls nearest-first into an owner/depth buffer."""
    depth_buffer = np.full((height, width), np.inf, dtype=np.float32)
    owners = np.zeros((height, width), dtype=np.uint16)
    candidate_features: list[dict[str, Any]] = []
    ordinals: dict[str, int] = {}
    facade_counts: dict[str, int] = {}
    for facade in facades:
        feature = scene.features[facade.feature_index]
        osm_id = str(feature["properties"]["osm_id"])
        if osm_id not in ordinals:
            ordinals[osm_id] = len(candidate_features) + 1
            candidate_features.append(feature)
            facade_counts[osm_id] = 0
        facade_counts[osm_id] += 1
    for facade in sorted(facades, key=lambda item: item.distance):
        feature = scene.features[facade.feature_index]
        properties = feature.get("properties", {})
        facade_geometry.render_facade(
            depth_buffer, owners, ordinals[str(properties["osm_id"])], facade, heading_degrees,
            facade_render_height(properties) - CAMERA_HEIGHT_M, facade_bottom_height(properties) - CAMERA_HEIGHT_M,
        )
    return owners, depth_buffer, candidate_features, facade_counts


def camera_up_vector(value: object) -> tuple[float, float, float] | None:
    """A manifest's ``camera_up`` (world up in the panorama frame: x right, y up, z forward) as a unit vector, or None."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) for item in value):
        return None
    length = math.hypot(*value)
    return tuple(float(item) / length for item in value) if length > 1e-9 else None  # type: ignore[return-value]


# Rows of the full-resolution level lookup computed per block: the arctangent and arcsine dominate, they are
# elementwise and release the GIL, so blocks run on threads with the exact same result and a bounded peak memory.
LEVEL_LOOKUP_BLOCK_ROWS = 128
# Threads for those blocks; association worker processes set it to 1 (see set_association_threads).
_level_lookup_threads = min(4, os.cpu_count() or 1)


def set_association_threads(threads: int) -> None:
    """Threads one association may use; worker processes already run one association per core."""
    global _level_lookup_threads
    _level_lookup_threads = max(1, threads)


@lru_cache(maxsize=4)
def _level_lookup(camera_up: tuple[float, float, float], width: int, height: int) -> Any | None:
    """For each pixel of a tilted panorama, the flat index (``row * width + column``) of the pixel of a level
    rendering that shows the same direction.

    The rotation is the viewer's ``levelMatrix``: the smallest one taking (0, 1, 0)
    to ``camera_up``, which maps a level direction to the panorama's own frame, so
    a panorama direction ``d`` is ``L^T d`` once leveled. None when the camera is
    level enough, or so tilted that it has no horizon to restore.
    """
    y = camera_up[1]
    if y < 0.5 or math.degrees(math.acos(min(1.0, y))) < LEVEL_MIN_TILT_DEGREES:
        return None
    level = level_matrix(camera_up)
    azimuth = ((np.arange(width) + 0.5) / width - 0.5) * 2 * math.pi
    elevation = (0.5 - (np.arange(height) + 0.5) / height) * math.pi
    lookup = np.empty((height, width), dtype=np.int64)

    def block(start: int) -> None:
        stop = min(height, start + LEVEL_LOOKUP_BLOCK_ROWS)
        rows_elevation = elevation[start:stop]
        cosine = np.cos(rows_elevation)[:, None]
        raw = np.stack(np.broadcast_arrays(
            np.sin(azimuth)[None, :] * cosine, np.sin(rows_elevation)[:, None], np.cos(azimuth)[None, :] * cosine,
        ), axis=-1)
        leveled = raw @ level  # row vectors: d^T L = (L^T d)^T
        columns = np.floor((np.arctan2(leveled[..., 0], leveled[..., 2]) / (2 * math.pi) + 0.5) * width).astype(np.int64) % width
        rows = np.clip(np.floor((0.5 - np.arcsin(np.clip(leveled[..., 1], -1, 1)) / math.pi) * height).astype(np.int64), 0, height - 1)
        lookup[start:stop] = rows * width + columns

    starts = range(0, height, LEVEL_LOOKUP_BLOCK_ROWS)
    if _level_lookup_threads > 1 and height > LEVEL_LOOKUP_BLOCK_ROWS:
        with ThreadPoolExecutor(max_workers=_level_lookup_threads, thread_name_prefix="level-lookup") as pool:
            list(pool.map(block, starts))
    else:
        for start in starts:
            block(start)
    return lookup


def leveled(buffers: tuple[Any, ...], camera_up: tuple[float, float, float] | None) -> tuple[Any, ...]:
    """Buffers rendered for a level camera, resampled to a tilted panorama's own frame."""
    if camera_up is None:
        return buffers
    height, width = buffers[0].shape
    lookup = _level_lookup(camera_up, width, height)
    return buffers if lookup is None else tuple(buffer.take(lookup) for buffer in buffers)


def render_facade_owners(
    features: list[dict[str, Any]], camera_latitude: float, camera_longitude: float, heading_degrees: float, width: int, height: int,
    camera_up: tuple[float, float, float] | None = None,
) -> tuple[Any, Any, list[dict[str, Any]], dict[str, int]]:
    """Render all clear OSM walls into a pixel-accurate owner/depth buffer, in the frame of a camera tilted by ``camera_up``."""
    scene = facade_geometry.build_scene(features, camera_latitude, camera_longitude)
    owners, depth_buffer, candidates, facade_counts = render_scene_owners(scene, facade_geometry.visible_facades(scene), heading_degrees, width, height)
    owners, depth_buffer = leveled((owners, depth_buffer), camera_up)
    return owners, depth_buffer, candidates, facade_counts
