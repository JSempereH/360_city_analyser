"""Vectorized OSM facade geometry in a camera-centered metric frame.

Every footprint is projected once into an azimuthal-equidistant frame around the
recorded camera. Visibility, shared-wall rejection and z-buffer rasterization
then operate on NumPy edge arrays, and pose candidates are simple translations
of that frame instead of fresh geographic projections.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import shapely
import shapely.ops

# Tolerances inherited from the scalar implementation; they are part of the
# analysis contract because they decide which walls are considered visible.
MINIMUM_FACING_DISTANCE_M = 0.5
FACING_SAMPLE_DISTANCE_M = 0.2
SHARED_WALL_TOLERANCE_M = 0.25
VISIBILITY_SAMPLE_SPACING_M = 1.5
MAXIMUM_VISIBILITY_SAMPLES = 64
RAY_FRACTION_EPSILON = 1e-5
PARALLEL_EPSILON = 1e-9
MINIMUM_RENDER_DISTANCE_M = 0.25
MINIMUM_RENDER_EDGE_M = 0.1
# Upper bound on (samples x edges) booleans evaluated at once.
OCCLUSION_CHUNK_ELEMENTS = 4_000_000
# Open space must reach this far to count as street rather than a courtyard.
STREET_CONNECTIVITY_RADIUS_M = 40.0
# Most (point, footprint edge) pairs one block of the vectorized point-in-polygon test holds (about 50 MB of temporaries).
POINT_IN_POLYGON_PAIRS = 1_000_000


def geometry_polygons(feature: dict[str, Any]) -> list[list[list[list[float]]]]:
    """Return validated, closed lon/lat rings grouped by polygon."""
    geometry = feature.get("geometry")
    if not isinstance(geometry, dict):
        return []
    coordinates = geometry.get("coordinates")
    if geometry.get("type") == "Polygon":
        candidates = [coordinates]
    elif geometry.get("type") == "MultiPolygon":
        candidates = coordinates
    else:
        return []
    if not isinstance(candidates, list):
        return []
    polygons = []
    for polygon in candidates:
        if not isinstance(polygon, list) or not polygon:
            continue
        rings = []
        for ring in polygon:
            if not isinstance(ring, list) or len(ring) < 4:
                continue
            normalized = []
            for point in ring:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    normalized = []
                    break
                try:
                    longitude, latitude = float(point[0]), float(point[1])
                except (TypeError, ValueError):
                    normalized = []
                    break
                if not math.isfinite(longitude) or not math.isfinite(latitude):
                    normalized = []
                    break
                normalized.append([longitude, latitude])
            if normalized:
                if normalized[0] != normalized[-1]:
                    normalized.append(normalized[0])
                rings.append(normalized)
        if rings:
            polygons.append(rings)
    return polygons


@lru_cache(maxsize=128)
def local_transformer(camera_latitude: float, camera_longitude: float) -> Any:
    pyproj = importlib.import_module("pyproj")
    local = pyproj.CRS.from_proj4(
        f"+proj=aeqd +lat_0={camera_latitude:.10f} +lon_0={camera_longitude:.10f} +datum=WGS84 +units=m +no_defs"
    )
    return pyproj.Transformer.from_crs("EPSG:4326", local, always_xy=True)


def project_points(camera_latitude: float, camera_longitude: float, points: np.ndarray) -> np.ndarray:
    """Project an (N, 2) lon/lat array to local east/north meters in one call."""
    if not len(points):
        return np.zeros((0, 2), dtype=np.float64)
    east, north = local_transformer(camera_latitude, camera_longitude).transform(points[:, 0], points[:, 1])
    return np.column_stack((np.asarray(east, dtype=np.float64), np.asarray(north, dtype=np.float64)))


@dataclass(frozen=True)
class FootprintScene:
    """OSM rings and wall edges expressed relative to the camera at (0, 0)."""

    features: tuple[dict[str, Any], ...]
    # Closed rings per polygon; ``polygon_feature[p]`` owns ``polygons[p]``.
    polygons: tuple[tuple[np.ndarray, ...], ...]
    polygon_feature: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    edge_feature: np.ndarray
    edge_polygon: np.ndarray
    # Translation-invariant results (shared-wall flags), computed once and kept by every translated copy.
    invariants: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def translated(self, east: float, north: float) -> FootprintScene:
        """Re-center the frame on a camera displaced by (east, north) meters."""
        offset = np.array([east, north], dtype=np.float64)
        return FootprintScene(
            self.features,
            tuple(tuple(ring - offset for ring in polygon) for polygon in self.polygons),
            self.polygon_feature,
            self.starts - offset,
            self.ends - offset,
            self.edge_feature,
            self.edge_polygon,
            self.invariants,
        )


def build_scene(features: list[dict[str, Any]], camera_latitude: float, camera_longitude: float) -> FootprintScene:
    raw_polygons: list[tuple[int, list[list[list[float]]]]] = [
        (feature_index, polygon)
        for feature_index, feature in enumerate(features)
        for polygon in geometry_polygons(feature)
    ]
    ring_lengths = [len(ring) for _, polygon in raw_polygons for ring in polygon]
    flat = np.array([point for _, polygon in raw_polygons for ring in polygon for point in ring], dtype=np.float64).reshape(-1, 2)
    projected = project_points(camera_latitude, camera_longitude, flat)
    rings = np.split(projected, np.cumsum(ring_lengths)[:-1]) if ring_lengths else []
    polygons, polygon_feature = [], []
    starts, ends, edge_feature, edge_polygon = [], [], [], []
    ring_cursor = 0
    for polygon_index, (feature_index, polygon) in enumerate(raw_polygons):
        local_rings = tuple(rings[ring_cursor:ring_cursor + len(polygon)])
        ring_cursor += len(polygon)
        polygons.append(local_rings)
        polygon_feature.append(feature_index)
        for ring in local_rings:
            starts.append(ring[:-1])
            ends.append(ring[1:])
            edge_feature.append(np.full(len(ring) - 1, feature_index, dtype=np.int32))
            edge_polygon.append(np.full(len(ring) - 1, polygon_index, dtype=np.int32))
    empty_points = np.zeros((0, 2), dtype=np.float64)
    empty_index = np.zeros(0, dtype=np.int32)
    return FootprintScene(
        tuple(features),
        tuple(polygons),
        np.asarray(polygon_feature, dtype=np.int32),
        np.concatenate(starts) if starts else empty_points,
        np.concatenate(ends) if ends else empty_points,
        np.concatenate(edge_feature) if edge_feature else empty_index,
        np.concatenate(edge_polygon) if edge_polygon else empty_index,
    )


def _points_in_ring(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd crossing test of many points against one closed ring."""
    first, second = ring[:-1], ring[1:]
    point_east, point_north = points[:, :1], points[:, 1:]
    straddles = (first[:, 1] > point_north) != (second[:, 1] > point_north)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing_east = (second[:, 0] - first[:, 0]) * (point_north - first[:, 1]) / (second[:, 1] - first[:, 1]) + first[:, 0]
    return np.count_nonzero(straddles & (point_east < crossing_east), axis=1) % 2 == 1


def points_in_polygon(points: np.ndarray, polygon: tuple[np.ndarray, ...]) -> np.ndarray:
    inside = _points_in_ring(points, polygon[0])
    for hole in polygon[1:]:
        inside &= ~_points_in_ring(points, hole)
    return inside


def facing_edges(scene: FootprintScene) -> np.ndarray:
    """Keep exterior walls whose outside faces the camera, including concave outlines."""
    midpoints = (scene.starts + scene.ends) / 2
    distances = np.hypot(midpoints[:, 0], midpoints[:, 1])
    lengths = np.hypot(*(scene.ends - scene.starts).T)
    facing = np.zeros(len(scene.starts), dtype=bool)
    candidates = distances >= MINIMUM_FACING_DISTANCE_M
    if not candidates.any():
        return facing
    safe_distances = np.where(candidates, distances, 1.0)
    offsets = np.minimum(np.minimum(FACING_SAMPLE_DISTANCE_M, distances / 4), lengths / 4)
    toward_camera = -midpoints / safe_distances[:, None]
    exterior = midpoints + toward_camera * offsets[:, None]
    interior = midpoints - toward_camera * offsets[:, None]
    selected = np.flatnonzero(candidates)
    inside = _points_in_own_polygons(scene, np.concatenate((exterior[selected], interior[selected])), np.tile(scene.edge_polygon[selected], 2))
    facing[selected] = ~inside[:len(selected)] & inside[len(selected):]
    return facing


def _points_in_own_polygons(scene: FootprintScene, points: np.ndarray, point_polygon: np.ndarray) -> np.ndarray:
    """``points_in_polygon(points[i], scene.polygons[point_polygon[i]])`` for every point in one pass.

    Each point is paired only with the edges of its own polygon's rings; the crossing arithmetic is
    ``_points_in_ring``'s element by element, so the answers are the same.
    """
    inside = np.zeros(len(points), dtype=bool)
    pair_counts = np.zeros(len(scene.polygons), dtype=np.int64)
    for polygon_index in np.unique(point_polygon):
        pair_counts[polygon_index] = sum(max(len(ring) - 1, 0) for ring in scene.polygons[polygon_index])
    # Bounded blocks of points keep the (point, edge) arrays small next to one huge footprint.
    ends = np.cumsum(pair_counts[point_polygon])
    start = 0
    while start < len(points):
        stop = max(start + 1, int(np.searchsorted(ends, (ends[start - 1] if start else 0) + POINT_IN_POLYGON_PAIRS, side="right")))
        inside[start:stop] = _points_in_own_polygons_block(scene, points[start:stop], point_polygon[start:stop])
        start = stop
    return inside


def _points_in_own_polygons_block(scene: FootprintScene, points: np.ndarray, point_polygon: np.ndarray) -> np.ndarray:
    rings = [(polygon_index, ring_index, ring) for polygon_index in np.unique(point_polygon) for ring_index, ring in enumerate(scene.polygons[polygon_index]) if len(ring) > 1]
    inside = np.zeros(len(points), dtype=bool)
    if not rings:
        return inside
    first = np.concatenate([ring[:-1] for _, _, ring in rings])
    second = np.concatenate([ring[1:] for _, _, ring in rings])
    ring_edges = np.array([len(ring) - 1 for _, _, ring in rings], dtype=np.int64)
    ring_start = np.cumsum(ring_edges) - ring_edges
    ring_polygon = np.array([polygon_index for polygon_index, _, _ in rings], dtype=np.int64)
    ring_hole = np.array([ring_index > 0 for _, ring_index, _ in rings], dtype=bool)
    ring_outer = ~ring_hole
    # Segments: one per (point, ring of the point's polygon), ordered by point; pairs: one per (segment, ring edge).
    polygon_rings_start = np.searchsorted(ring_polygon, point_polygon, side="left")
    polygon_rings_count = np.searchsorted(ring_polygon, point_polygon, side="right") - polygon_rings_start
    segment_point = np.repeat(np.arange(len(points)), polygon_rings_count)
    segment_ring = np.repeat(polygon_rings_start, polygon_rings_count) + (
        np.arange(len(segment_point)) - np.repeat(np.cumsum(polygon_rings_count) - polygon_rings_count, polygon_rings_count)
    )
    segment_edges = ring_edges[segment_ring]
    pair_segment = np.repeat(np.arange(len(segment_point)), segment_edges)
    pair_edge = np.repeat(ring_start[segment_ring], segment_edges) + (np.arange(len(pair_segment)) - np.repeat(np.cumsum(segment_edges) - segment_edges, segment_edges))
    pair_point = segment_point[pair_segment]
    point_east, point_north = points[pair_point, 0], points[pair_point, 1]
    edge_first, edge_second = first[pair_edge], second[pair_edge]
    straddles = (edge_first[:, 1] > point_north) != (edge_second[:, 1] > point_north)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing_east = (edge_second[:, 0] - edge_first[:, 0]) * (point_north - edge_first[:, 1]) / (edge_second[:, 1] - edge_first[:, 1]) + edge_first[:, 0]
    crossings = np.bincount(pair_segment, weights=straddles & (point_east < crossing_east), minlength=len(segment_point))
    odd = crossings.astype(np.int64) % 2 == 1
    inside[segment_point[odd & ring_outer[segment_ring]]] = True
    inside[segment_point[odd & ring_hole[segment_ring]]] = False
    return inside


def shared_wall_edges(scene: FootprintScene) -> np.ndarray:
    """Whether another footprint's wall covers nearly all of each wall line (a party wall).

    Candidate pairs come from an STR tree of the edges, so the cost grows with the
    number of nearby edge pairs instead of the square of the edge count. The flags do not
    depend on where the camera is, so they are cached on the scene and its translations.
    """
    cached = scene.invariants.get("shared")
    if cached is not None:
        return cached
    count = len(scene.starts)
    shared = np.zeros(count, dtype=bool)
    if count:
        lines = shapely.linestrings(np.stack((scene.starts, scene.ends), axis=1))
        tree = shapely.STRtree(lines)
        # Any wall that passes the test lies within the tolerance of this wall, so dwithin finds every candidate.
        target, other = tree.query(lines, predicate="dwithin", distance=SHARED_WALL_TOLERANCE_M * (1 + 1e-6) + 1e-9)
        keep = scene.edge_feature[target] != scene.edge_feature[other]
        target, other = target[keep], other[keep]
        start = scene.starts[target]
        direction = scene.ends[target] - start
        length = np.hypot(direction[:, 0], direction[:, 1])
        valid = length >= MINIMUM_FACING_DISTANCE_M
        safe = np.where(valid, length, 1.0)
        first = scene.starts[other] - start
        second = scene.ends[other] - start
        first_offset = np.abs(first[:, 0] * direction[:, 1] - first[:, 1] * direction[:, 0]) / safe
        second_offset = np.abs(second[:, 0] * direction[:, 1] - second[:, 1] * direction[:, 0]) / safe
        collinear = np.maximum(first_offset, second_offset) <= SHARED_WALL_TOLERANCE_M
        first_projection = np.einsum("ij,ij->i", first, direction) / safe
        second_projection = np.einsum("ij,ij->i", second, direction) / safe
        overlap = np.maximum(
            0.0,
            np.minimum(length, np.maximum(first_projection, second_projection))
            - np.maximum(0.0, np.minimum(first_projection, second_projection)),
        )
        hit = valid & collinear & (overlap >= length - SHARED_WALL_TOLERANCE_M)
        shared[np.unique(target[hit])] = True
    scene.invariants["shared"] = shared
    return shared


def _clear_lines_of_sight(scene: FootprintScene, targets: np.ndarray) -> np.ndarray:
    """Whether the segment camera->target crosses no footprint edge before the target."""
    clear = np.ones(len(targets), dtype=bool)
    if not len(targets) or not len(scene.starts):
        return clear
    all_edges = scene.ends - scene.starts
    # An edge farther from the camera than a target cannot cross the sight line to it (the line lies inside the
    # disk of that radius), so targets are processed nearest first against the edges that are close enough.
    squared = np.einsum("ij,ij->i", all_edges, all_edges)
    fraction = np.where(squared > 0, np.clip(-np.einsum("ij,ij->i", scene.starts, all_edges) / np.where(squared > 0, squared, 1), 0, 1), 0)
    edge_distance = np.hypot(*(scene.starts + all_edges * fraction[:, None]).T)
    edge_order = np.argsort(edge_distance)
    sorted_edge_distance = edge_distance[edge_order]
    target_distance = np.hypot(targets[:, 0], targets[:, 1])
    target_order = np.argsort(target_distance)
    offset = 0
    while offset < len(targets):
        # Edges a block of targets must test, bounded by the block's farthest target.
        reach = int(np.searchsorted(sorted_edge_distance, target_distance[target_order[min(offset + 255, len(targets) - 1)]], side="right"))
        if reach == 0:
            offset += 256
            continue
        chunk = max(1, min(256, OCCLUSION_CHUNK_ELEMENTS // reach))
        indices = target_order[offset:offset + chunk]
        nearby = edge_order[:reach]
        starts, edges = scene.starts[nearby], all_edges[nearby]
        anchor_cross_edge = starts[:, 0] * edges[:, 1] - starts[:, 1] * edges[:, 0]
        target = targets[indices]
        target_east, target_north = target[:, :1], target[:, 1:]
        denominator = target_east * edges[:, 1] - target_north * edges[:, 0]
        valid = np.abs(denominator) >= PARALLEL_EPSILON
        with np.errstate(divide="ignore", invalid="ignore"):
            ray_fraction = anchor_cross_edge / denominator
            edge_fraction = (starts[:, 0] * target_north - starts[:, 1] * target_east) / denominator
        blocked = (
            valid
            & (ray_fraction > RAY_FRACTION_EPSILON) & (ray_fraction < 1 - RAY_FRACTION_EPSILON)
            & (edge_fraction >= 0) & (edge_fraction <= 1)
        )
        clear[indices] = ~blocked.any(axis=1)
        offset += chunk
    return clear


@dataclass(frozen=True)
class VisibleFacade:
    feature_index: int
    start: np.ndarray
    end: np.ndarray
    distance: float


def visible_facades(scene: FootprintScene) -> list[VisibleFacade]:
    """Every exterior, unshared wall interval with an unobstructed sight line."""
    candidates = list(np.flatnonzero(facing_edges(scene) & ~shared_wall_edges(scene)))
    if not candidates:
        return []
    starts, ends = scene.starts[candidates], scene.ends[candidates]
    lengths = np.hypot(*(ends - starts).T)
    counts = np.clip(np.ceil(lengths / VISIBILITY_SAMPLE_SPACING_M).astype(np.int64), 1, MAXIMUM_VISIBILITY_SAMPLES)
    owners = np.repeat(np.arange(len(candidates)), counts)
    local_index = np.arange(len(owners)) - np.repeat(np.cumsum(counts) - counts, counts)
    fractions = (local_index + 0.5) / counts[owners]
    samples = starts[owners] + (ends - starts)[owners] * fractions[:, None]
    clear = _clear_lines_of_sight(scene, samples)
    # Collapse runs of clear samples into visible wall intervals: a run opens at a clear sample whose predecessor on
    # the same wall is blocked (or absent) and closes after one whose successor is. Runs come out in wall order.
    last = local_index == counts[owners] - 1
    opens = np.flatnonzero(clear & ((local_index == 0) | ~np.concatenate(([False], clear[:-1]))))
    closes = np.flatnonzero(clear & (last | ~np.concatenate((clear[1:], [False]))))
    run_owner = owners[opens]
    totals = counts[run_owner]
    run_starts, directions = starts[run_owner], (ends - starts)[run_owner]
    firsts = run_starts + directions * (local_index[opens] / totals)[:, None]
    seconds = run_starts + directions * ((local_index[closes] + 1) / totals)[:, None]
    midpoints = (firsts + seconds) / 2
    distances = np.hypot(midpoints[:, 0], midpoints[:, 1])
    features = scene.edge_feature[np.asarray(candidates)[run_owner]]
    return [
        VisibleFacade(int(feature), first, second, float(distance))
        for feature, first, second, distance in zip(features, firsts, seconds, distances)
    ]


def nearest_wall_distances(scene: FootprintScene) -> np.ndarray:
    """Distance from the camera to each feature's closest wall (inf when none)."""
    distances = np.full(len(scene.features), np.inf)
    if not len(scene.starts):
        return distances
    edges = scene.ends - scene.starts
    squared = np.einsum("ij,ij->i", edges, edges)
    nonzero = squared > 0
    fractions = np.zeros(len(edges))
    fractions[nonzero] = np.clip(-np.einsum("ij,ij->i", scene.starts[nonzero], edges[nonzero]) / squared[nonzero], 0, 1)
    nearest = scene.starts + edges * fractions[:, None]
    edge_distances = np.where(nonzero, np.hypot(nearest[:, 0], nearest[:, 1]), np.inf)
    np.minimum.at(distances, scene.edge_feature, edge_distances)
    return distances


def _wrap_radians(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def render_facade(
    depth_buffer: np.ndarray, owner_buffer: np.ndarray, owner: int, facade: VisibleFacade,
    heading_degrees: float, wall_top_m: float, wall_bottom_m: float,
) -> None:
    """Rasterize one vertical wall with an exact per-column ray/segment depth.

    The horizontal distance changes across an oblique facade. Storing the
    intersection distance per panorama column avoids the ordering errors of
    one mean distance per projected trapezoid. ``wall_*_m`` are relative to
    the camera height.
    """
    height, width = depth_buffer.shape
    (first_east, first_north), (second_east, second_north) = facade.start, facade.end
    edge_east, edge_north = second_east - first_east, second_north - first_north
    if math.hypot(edge_east, edge_north) < MINIMUM_RENDER_EDGE_M:
        return
    heading = math.radians(heading_degrees)
    first_angle = _wrap_radians(math.atan2(first_east, first_north) - heading)
    second_angle = first_angle + _wrap_radians(math.atan2(second_east, second_north) - heading - first_angle)
    if abs(second_angle - first_angle) >= math.pi:
        return
    first_column = (first_angle / (2 * math.pi) + 0.5) * width
    second_column = first_column + (second_angle - first_angle) / (2 * math.pi) * width
    start_column = math.floor(min(first_column, second_column))
    end_column = math.ceil(max(first_column, second_column))
    if end_column - start_column >= width:
        return
    columns = np.arange(start_column, end_column + 1, dtype=np.int32)
    relative_angles = ((columns + 0.5) / width - 0.5) * 2 * math.pi
    ray_east = np.sin(heading + relative_angles)
    ray_north = np.cos(heading + relative_angles)
    denominator = ray_east * edge_north - ray_north * edge_east
    valid = np.abs(denominator) > PARALLEL_EPSILON
    distances = np.full(columns.shape, np.inf, dtype=np.float32)
    fractions = np.full(columns.shape, -1.0, dtype=np.float32)
    distances[valid] = (first_east * edge_north - first_north * edge_east) / denominator[valid]
    fractions[valid] = (first_east * ray_north[valid] - first_north * ray_east[valid]) / denominator[valid]
    valid &= (distances > MINIMUM_RENDER_DISTANCE_M) & (fractions >= -1e-5) & (fractions <= 1.00001)
    if not valid.any():
        return
    columns, distances = columns[valid] % width, distances[valid]
    column_distances = distances.astype(np.float64)
    tops = np.maximum(0, np.ceil((0.5 - np.arctan2(wall_top_m, column_distances) / math.pi) * height)).astype(np.int64)
    bottoms = np.minimum(height - 1, np.floor((0.5 - np.arctan2(wall_bottom_m, column_distances) / math.pi) * height)).astype(np.int64)
    drawn = bottoms >= tops
    if not drawn.any():
        return
    columns, distances, tops, bottoms = columns[drawn], distances[drawn], tops[drawn], bottoms[drawn]
    first_row, last_row = int(tops.min()), int(bottoms.max())
    rows = np.arange(first_row, last_row + 1)[:, None]
    # Columns are unique modulo the width, so this gather/scatter is safe.
    window = np.ix_(np.arange(first_row, last_row + 1), columns)
    current = depth_buffer[window]
    closer = (rows >= tops) & (rows <= bottoms) & (distances < current)
    if not closer.any():
        return
    depth_buffer[window] = np.where(closer, distances, current)
    owner_buffer[window] = np.where(closer, owner, owner_buffer[window])


def facade_silhouette(
    facades: list[VisibleFacade], heading_degrees: float, width: int, height: int, wall_tops_m: np.ndarray, wall_bottoms_m: np.ndarray,
) -> np.ndarray:
    """The pixels ``render_facade`` would draw for any of ``facades``, as one boolean image, without a depth test.

    Which wall is nearest does not matter where only the union is wanted (the pose search's silhouette IoU), so
    every wall's column spans are computed at once and merged with a per-column difference array. The arithmetic
    is ``render_facade``'s, operation by operation (float32 rounding of the depths included), so the result is
    exactly ``owner_buffer != 0`` after rendering the same walls. ``wall_*_m[i]`` belong to ``facades[i]``.
    """
    heading = math.radians(heading_degrees)
    starts, counts, first_east, first_north, edge_east, edge_north, numerators, tops_m, bottoms_m = ([] for _ in range(9))
    for index, facade in enumerate(facades):
        (east, north), (second_east, second_north) = facade.start, facade.end
        along_east, along_north = second_east - east, second_north - north
        if math.hypot(along_east, along_north) < MINIMUM_RENDER_EDGE_M:
            continue
        first_angle = _wrap_radians(math.atan2(east, north) - heading)
        second_angle = first_angle + _wrap_radians(math.atan2(second_east, second_north) - heading - first_angle)
        if abs(second_angle - first_angle) >= math.pi:
            continue
        first_column = (first_angle / (2 * math.pi) + 0.5) * width
        second_column = first_column + (second_angle - first_angle) / (2 * math.pi) * width
        start_column = math.floor(min(first_column, second_column))
        end_column = math.ceil(max(first_column, second_column))
        if end_column - start_column >= width:
            continue
        starts.append(start_column)
        counts.append(end_column - start_column + 1)
        first_east.append(east)
        first_north.append(north)
        edge_east.append(along_east)
        edge_north.append(along_north)
        numerators.append(east * along_north - north * along_east)
        tops_m.append(wall_tops_m[index])
        bottoms_m.append(wall_bottoms_m[index])
    silhouette = np.zeros((height, width), dtype=bool)
    if not counts:
        return silhouette
    count = np.asarray(counts, dtype=np.int64)
    owner = np.repeat(np.arange(len(count)), count)
    columns = (np.repeat(np.asarray(starts, dtype=np.int64), count) + np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)).astype(np.int32)

    def per_column(values: list[float]) -> np.ndarray:
        return np.asarray(values, dtype=np.float64)[owner]

    first_east_c, first_north_c, edge_east_c, edge_north_c = map(per_column, (first_east, first_north, edge_east, edge_north))
    relative_angles = ((columns + 0.5) / width - 0.5) * 2 * math.pi
    ray_east = np.sin(heading + relative_angles)
    ray_north = np.cos(heading + relative_angles)
    denominator = ray_east * edge_north_c - ray_north * edge_east_c
    valid = np.abs(denominator) > PARALLEL_EPSILON
    distances = np.full(columns.shape, np.inf, dtype=np.float32)
    fractions = np.full(columns.shape, -1.0, dtype=np.float32)
    distances[valid] = per_column(numerators)[valid] / denominator[valid]
    fractions[valid] = (first_east_c[valid] * ray_north[valid] - first_north_c[valid] * ray_east[valid]) / denominator[valid]
    valid &= (distances > MINIMUM_RENDER_DISTANCE_M) & (fractions >= -1e-5) & (fractions <= 1.00001)
    columns, column_distances = columns[valid] % width, distances[valid].astype(np.float64)
    tops = np.maximum(0, np.ceil((0.5 - np.arctan2(per_column(tops_m)[valid], column_distances) / math.pi) * height)).astype(np.int64)
    bottoms = np.minimum(height - 1, np.floor((0.5 - np.arctan2(per_column(bottoms_m)[valid], column_distances) / math.pi) * height)).astype(np.int64)
    drawn = bottoms >= tops
    columns, tops, bottoms = columns[drawn], tops[drawn], bottoms[drawn]
    # +1 where a span starts, -1 below where it ends; a pixel is drawn when the running sum down its column is positive.
    changes = np.bincount(tops * width + columns, minlength=(height + 1) * width) - np.bincount((bottoms + 1) * width + columns, minlength=(height + 1) * width)
    silhouette[:] = np.cumsum(changes.reshape(height + 1, width), axis=0)[:height] > 0
    return silhouette


def free_space_offset(
    scene: FootprintScene, blocking_features: np.ndarray, clearance_m: float, maximum_shift_m: float,
) -> tuple[float, float] | None:
    """Smallest (east, north) move that puts the camera in open space.

    Street-level GPS in urban canyons often lands a few meters inside a
    footprint, from where no wall faces the camera. Returns ``(0, 0)`` when
    the camera is already clear, the nearest point at least ``clearance_m``
    from every blocking footprint otherwise, and ``None`` when no such point
    exists within ``maximum_shift_m``.
    """
    # Every vertex of a footprint's repaired (buffer(0)) and then buffered outline lies within ``clearance_m`` of the
    # footprint's own bounding box, so when the camera is outside all of those boxes it is already clear. Most cameras
    # stand in a street, and this skips the union of the whole neighborhood for them.
    reach = clearance_m * (1 + 1e-6) + 1e-9
    if not any(
        blocking_features[feature_index] and len(rings)
        and (np.vstack(rings).min(axis=0) <= reach).all() and (np.vstack(rings).max(axis=0) >= -reach).all()
        for feature_index, rings in zip(scene.polygon_feature, scene.polygons)
    ):
        return 0.0, 0.0
    polygons = [
        shapely.Polygon(rings[0], rings[1:]).buffer(0)
        for feature_index, rings in zip(scene.polygon_feature, scene.polygons)
        if blocking_features[feature_index]
    ]
    if not polygons:
        return 0.0, 0.0
    obstacles = shapely.unary_union(polygons).buffer(clearance_m)
    camera = shapely.Point(0.0, 0.0)
    if not obstacles.contains(camera):
        return 0.0, 0.0
    # Courtyards and light wells are open space too, but enclosed by the block.
    # Keep only open space that reaches the edge of a wider disk, i.e. streets.
    neighborhood = camera.buffer(STREET_CONNECTIVITY_RADIUS_M)
    open_space = neighborhood.difference(obstacles)
    components = getattr(open_space, "geoms", [open_space])
    streets = [component for component in components if not component.is_empty and component.intersects(neighborhood.exterior)]
    free = shapely.unary_union(streets).intersection(camera.buffer(maximum_shift_m)) if streets else None
    if free is None or free.is_empty:
        return None
    nearest = shapely.ops.nearest_points(free, camera)[0]
    return float(nearest.x), float(nearest.y)
