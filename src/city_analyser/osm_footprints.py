"""OpenStreetMap building footprints: parsing, heights, download and the per-cell disk cache.

Footprints come from Overpass (or, when every Overpass server is busy, the OSM
map API) in cells of OSM_CELL_DEGREES, cached under ``data/.osm-cache``;
``nearby_buildings`` applies the reviewed footprint corrections on top.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import shapely.geometry
import shapely.ops
import shapely.validation

from .analysis_cache import atomic_write_bytes
from .facade_geometry import build_scene, nearest_wall_distances
from .footprint_corrections import apply_corrections
from .geo import EARTH_RADIUS_M

DEFAULT_BUILDING_HEIGHT_M = 10.0
STOREY_HEIGHT_M = 3.2
UNKNOWN_FACADE_RENDER_HEIGHT_M = 32.0
OSM_QUERY_RADIUS_M = 140.0
# About 110 m; every camera in a cell reuses one enlarged footprint query.
OSM_CELL_DEGREES = 0.001
OSM_CACHE_VERSION = 2
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)


def _parse_osm_number(value: object) -> tuple[float, str] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return (number, "") if math.isfinite(number) else None
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*([+]?(?:\d+(?:[.,]\d+)?|[.,]\d+))\s*([a-zA-Z']*)\s*", value)
    if not match:
        return None
    return float(match.group(1).replace(",", ".")), match.group(2).lower()


def parse_height(value: object) -> float | None:
    parsed = _parse_osm_number(value)
    if parsed is None:
        return None
    height, unit = parsed
    if unit in {"ft", "foot", "feet", "'"}:
        height *= 0.3048
    elif unit not in {"", "m", "meter", "meters", "metre", "metres"}:
        return None
    return height if 0 <= height <= 500 else None


def _parse_levels(value: object) -> float | None:
    parsed = _parse_osm_number(value)
    if parsed is None or parsed[1]:
        return None
    levels = parsed[0]
    return levels if 0 < levels <= 150 else None


def building_height_source(properties: dict[str, Any]) -> str:
    explicit = parse_height(properties.get("height"))
    if explicit is not None:
        return "height"
    levels = _parse_levels(properties.get("building:levels"))
    if levels is not None:
        return "levels"
    return "default"


def building_height(properties: dict[str, Any]) -> float:
    explicit = parse_height(properties.get("height"))
    if explicit is not None:
        return explicit
    levels = _parse_levels(properties.get("building:levels"))
    return max(3.0, levels * STOREY_HEIGHT_M) if levels is not None else DEFAULT_BUILDING_HEIGHT_M


def facade_render_height(properties: dict[str, Any]) -> float:
    """Avoid cutting observed upper stories when OSM omits a building height."""
    return building_height(properties) if building_height_source(properties) != "default" else UNKNOWN_FACADE_RENDER_HEIGHT_M


def facade_bottom_height(properties: dict[str, Any]) -> float:
    explicit = parse_height(properties.get("min_height"))
    if explicit is not None:
        return explicit
    levels = _parse_levels(properties.get("building:min_level"))
    return levels * 3.2 if levels is not None else 0.0


def _is_building(tags: dict[str, Any]) -> bool:
    building = str(tags.get("building", "")).strip().lower()
    building_part = str(tags.get("building:part", "")).strip().lower()
    return building not in {"", "no"} or building_part not in {"", "no"}


def _coordinate_path(value: object) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    path = []
    for point in value:
        if (
            not isinstance(point, dict)
            or not isinstance(point.get("lon"), (int, float)) or isinstance(point.get("lon"), bool)
            or not isinstance(point.get("lat"), (int, float)) or isinstance(point.get("lat"), bool)
        ):
            return None
        longitude, latitude = float(point["lon"]), float(point["lat"])
        if not math.isfinite(longitude) or not math.isfinite(latitude):
            return None
        path.append([longitude, latitude])
    return path


def _polygonize_member_paths(paths: list[list[list[float]]]) -> list[Any]:
    if not paths:
        return []
    lines = [shapely.geometry.LineString(path) for path in paths if len(path) >= 2]
    return list(shapely.ops.polygonize(shapely.ops.unary_union(lines))) if lines else []


def _relation_geometry(element: dict[str, Any]) -> dict[str, Any] | None:
    members = element.get("members")
    if not isinstance(members, list):
        return None
    outer_paths, inner_paths = [], []
    for member in members:
        if not isinstance(member, dict) or member.get("type") != "way":
            continue
        path = _coordinate_path(member.get("geometry"))
        if path is None:
            continue
        role = str(member.get("role", "")).lower()
        (inner_paths if role == "inner" else outer_paths).append(path)
    outers = _polygonize_member_paths(outer_paths)
    inners = _polygonize_member_paths(inner_paths)
    if not outers:
        return None
    polygons = []
    for outer in outers:
        holes = [list(inner.exterior.coords) for inner in inners if outer.covers(inner.representative_point())]
        candidate = shapely.geometry.Polygon(outer.exterior.coords, holes)
        if not candidate.is_valid:
            candidate = shapely.validation.make_valid(candidate)
        if candidate.geom_type == "Polygon":
            polygons.append(candidate)
        elif candidate.geom_type == "MultiPolygon":
            polygons.extend(candidate.geoms)
    if not polygons:
        return None
    mapped = shapely.geometry.mapping(polygons[0] if len(polygons) == 1 else shapely.geometry.MultiPolygon(polygons))
    return cast(dict[str, Any], json.loads(json.dumps(mapped)))


def _osm_metadata(element: dict[str, Any]) -> dict[str, Any]:
    """Element version, timestamp and changeset; user names are deliberately not kept."""
    metadata: dict[str, Any] = {}
    for key, name, parse in (("version", "osm_version", int), ("timestamp", "osm_timestamp", str), ("changeset", "osm_changeset", int)):
        value = element.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            metadata[name] = parse(value)
        except (TypeError, ValueError):
            continue
    return metadata


def _feature_from_osm(element: dict[str, Any]) -> dict[str, Any] | None:
    tags = cast(dict[str, Any], element.get("tags")) if isinstance(element.get("tags"), dict) else {}
    if not _is_building(tags):
        return None
    osm_type = str(element.get("type", "way"))
    osm_id = element.get("id")
    if not isinstance(osm_id, int):
        return None
    if osm_type == "relation":
        feature_geometry = _relation_geometry(element)
    else:
        ring = _coordinate_path(element.get("geometry"))
        if ring is None or len(ring) < 3:
            return None
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        feature_geometry = {"type": "Polygon", "coordinates": [ring]}
    if feature_geometry is None:
        return None
    properties = {**tags, "osm_id": f"{osm_type}/{osm_id}", "osm_type": osm_type, "footprint_source": "osm", **_osm_metadata(element)}
    return {"type": "Feature", "properties": properties, "geometry": feature_geometry}


def _features_from_osm_elements(elements: Iterable[object]) -> tuple[dict[str, Any], ...]:
    candidates = [element for element in elements if isinstance(element, dict)]
    features = []
    relation_member_ids = set()
    relations = sorted((element for element in candidates if element.get("type") == "relation"), key=lambda item: int(item.get("id", 0)))
    for relation in relations:
        feature = _feature_from_osm(relation)
        if feature is None:
            continue
        features.append(feature)
        members = relation.get("members")
        if not isinstance(members, list):
            continue
        try:
            boundary = shapely.geometry.shape(feature["geometry"]).boundary
        except (TypeError, ValueError):
            boundary = None
        if boundary is not None:
            for member in members:
                if (
                    not isinstance(member, dict) or member.get("type") != "way" or not isinstance(member.get("ref"), int)
                    or str(member.get("role", "")).lower() == "inner"
                ):
                    continue
                path = _coordinate_path(member.get("geometry"))
                if path is not None and boundary.buffer(1e-12).covers(shapely.geometry.LineString(path)):
                    relation_member_ids.add(int(member["ref"]))
    ways = sorted((element for element in candidates if element.get("type") == "way"), key=lambda item: int(item.get("id", 0)))
    for element in ways:
        if element.get("type") == "way" and element.get("id") in relation_member_ids:
            continue
        feature = _feature_from_osm(element)
        if feature is not None:
            features.append(feature)
    return tuple(features)


def _download_buildings_from_osm_api(latitude: float, longitude: float, radius_m: float) -> tuple[dict[str, Any], ...]:
    """Use the main OSM map API for a small fallback bbox when Overpass is busy."""
    latitude_delta = radius_m / EARTH_RADIUS_M * 180 / math.pi
    longitude_delta = latitude_delta / max(math.cos(math.radians(latitude)), 0.1)
    bbox = f"{longitude - longitude_delta},{latitude - latitude_delta},{longitude + longitude_delta},{latitude + latitude_delta}"
    request = Request(
        f"https://api.openstreetmap.org/api/0.6/map?{urlencode({'bbox': bbox})}",
        headers={"User-Agent": "local-panorama-building-viewer/1.0"},
    )
    with urlopen(request, timeout=30) as response:  # noqa: S310 - fixed HTTPS endpoint
        root = ElementTree.fromstring(response.read())
    nodes = {
        node.attrib["id"]: [float(node.attrib["lon"]), float(node.attrib["lat"])]
        for node in root.findall("node")
        if "id" in node.attrib and "lon" in node.attrib and "lat" in node.attrib
    }
    ways: dict[int, dict[str, Any]] = {}
    for way in root.findall("way"):
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag") if "k" in tag.attrib and "v" in tag.attrib}
        ring = [nodes[reference.attrib["ref"]] for reference in way.findall("nd") if reference.attrib.get("ref") in nodes]
        if len(ring) < 2 or "id" not in way.attrib:
            continue
        way_id = int(way.attrib["id"])
        ways[way_id] = {
            "type": "way", "id": way_id, "tags": tags, "geometry": [{"lon": point[0], "lat": point[1]} for point in ring],
            **{key: way.attrib[key] for key in ("version", "timestamp", "changeset") if key in way.attrib},
        }
    elements: list[dict[str, Any]] = list(ways.values())
    for relation in root.findall("relation"):
        if "id" not in relation.attrib:
            continue
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in relation.findall("tag") if "k" in tag.attrib and "v" in tag.attrib}
        members = []
        for member in relation.findall("member"):
            try:
                reference = int(member.attrib["ref"])
            except (KeyError, ValueError):
                continue
            source = ways.get(reference)
            if member.attrib.get("type") == "way" and source is not None:
                members.append({"type": "way", "ref": reference, "role": member.attrib.get("role", ""), "geometry": source["geometry"]})
        elements.append({
            "type": "relation", "id": int(relation.attrib["id"]), "tags": tags, "members": members,
            **{key: relation.attrib[key] for key in ("version", "timestamp", "changeset") if key in relation.attrib},
        })
    return _features_from_osm_elements(elements)


def _download_buildings(latitude: float, longitude: float, radius_m: float, date: str | None = None) -> tuple[dict[str, Any], ...]:
    """Buildings around a point from Overpass; ``date`` (ISO 8601, UTC) asks for OSM as it was then (an attic query)."""
    features, errors = _query_buildings(f"around:{radius_m:.0f},{latitude},{longitude}", date)
    if features is not None:
        return features
    if date:
        # The OSM map API serves only the current data: falling back would silently change the date.
        raise RuntimeError("No Overpass server answered the dated query. " + " | ".join(errors))
    try:
        return _download_buildings_from_osm_api(latitude, longitude, radius_m + 10)
    except (OSError, ElementTree.ParseError) as error:
        errors.append(f"OSM map API: {error}")
    raise RuntimeError("No OpenStreetMap building service responded. " + " | ".join(errors))


def _query_buildings(area: str, date: str | None) -> tuple[tuple[dict[str, Any], ...] | None, list[str]]:
    """Buildings in an Overpass area filter from the first server that answers, or ``None`` and each server's error."""
    attic = f'[date:"{date}"]' if date else ""
    # Attic queries rebuild history and take much longer than current ones.
    server_timeout, read_timeout = (120, 150) if date else (25, 20)
    query = (
        f"[out:json][timeout:{server_timeout}]{attic};("
        f'way["building"]({area});'
        f'relation["building"]["type"="multipolygon"]({area});'
        f'way["building:part"]({area});'
        f'relation["building:part"]["type"="multipolygon"]({area});'
        ");"
        # meta adds each element's version, timestamp and changeset.
        "out meta geom;"
    )
    errors = []
    payload = None
    for endpoint in OVERPASS_ENDPOINTS:
        request = Request(
            f"{endpoint}?{urlencode({'data': query})}",
            headers={"User-Agent": "local-panorama-building-viewer/1.0"},
        )
        try:
            with urlopen(request, timeout=read_timeout) as response:  # noqa: S310 - fixed HTTPS endpoint
                candidate = json.loads(response.read().decode("utf-8"))
            # An answer cut by the server's own time limit is valid JSON with a remark: part of the buildings is missing.
            if isinstance(candidate, dict) and "error" not in str(candidate.get("remark", "")):
                payload = candidate
                break
            errors.append(f"{endpoint}: {(candidate.get('remark') if isinstance(candidate, dict) else None) or 'invalid response'}")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{endpoint}: {error}")
    return (None if payload is None else _features_from_osm_elements(payload.get("elements", []))), errors


def _osm_cache_directory() -> Path | None:
    configured = os.environ.get("BUILDING_ANALYSIS_OSM_CACHE_DIR", "").strip()
    if configured.lower() in {"off", "none", "0"}:
        return None
    return Path(configured) if configured else Path("data") / ".osm-cache"


def _osm_cache_max_age_seconds() -> float:
    configured = os.environ.get("BUILDING_ANALYSIS_OSM_CACHE_DAYS", "30").strip()
    try:
        days = float(configured)
    except ValueError as error:
        raise RuntimeError("BUILDING_ANALYSIS_OSM_CACHE_DAYS must be a number of days.") from error
    return max(0.0, days) * 86_400


def osm_cell(latitude: float, longitude: float) -> tuple[int, int]:
    """The OSM_CELL_DEGREES cell whose cached footprints serve a camera at this position."""
    return math.floor(round(latitude, 4) / OSM_CELL_DEGREES), math.floor(round(longitude, 4) / OSM_CELL_DEGREES)


def osm_cell_path(latitude_cell: int, longitude_cell: int) -> Path | None:
    directory = _osm_cache_directory()
    return directory / f"{latitude_cell}_{longitude_cell}.json" if directory is not None else None


def read_osm_cell(latitude_cell: int, longitude_cell: int) -> dict[str, Any] | None:
    """The cached snapshot of one cell (``features``, ``fetched_at``, optional ``date`` and ``frozen``), or None."""
    path = osm_cell_path(latitude_cell, longitude_cell)
    if path is None:
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(cached, dict) and cached.get("version") == OSM_CACHE_VERSION and isinstance(cached.get("features"), list):
        return cached
    return None


def fetch_osm_cell(latitude_cell: int, longitude_cell: int, date: str | None = None, frozen: bool = False) -> tuple[dict[str, Any], ...]:
    """Download one cell (as of ``date`` when given) and store it, keeping the snapshot it replaces under ``replaced/``.

    A replaced snapshot is never deleted: an analysis may have been computed against it.
    """
    center_latitude = (latitude_cell + 0.5) * OSM_CELL_DEGREES
    center_longitude = (longitude_cell + 0.5) * OSM_CELL_DEGREES
    half_diagonal_m = math.hypot(1.0, math.cos(math.radians(center_latitude))) * OSM_CELL_DEGREES / 2 * math.pi / 180 * EARTH_RADIUS_M
    features = _download_buildings(round(center_latitude, 6), round(center_longitude, 6), OSM_QUERY_RADIUS_M + half_diagonal_m, date)
    _store_osm_cell(latitude_cell, longitude_cell, features, date, frozen)
    return features


def fetch_osm_cells(cells: Iterable[tuple[int, int]], date: str) -> int:
    """Store many cells as OSM was on ``date``, frozen, from one query for the area around them; how many buildings it holds.

    Each cell keeps the buildings within the radius ``fetch_osm_cell`` asks for, so an analysis reads the same footprints either way.
    """
    cells = sorted(set(cells))
    if not cells:
        return 0
    middle = (cells[0][0] + cells[-1][0] + 1) / 2 * OSM_CELL_DEGREES
    meters = math.pi / 180 * EARTH_RADIUS_M
    scale = math.cos(math.radians(middle))
    radius = OSM_QUERY_RADIUS_M + math.hypot(1.0, scale) * OSM_CELL_DEGREES / 2 * meters
    south, north = min(cell[0] for cell in cells) * OSM_CELL_DEGREES, (max(cell[0] for cell in cells) + 1) * OSM_CELL_DEGREES
    west, east = min(cell[1] for cell in cells) * OSM_CELL_DEGREES, (max(cell[1] for cell in cells) + 1) * OSM_CELL_DEGREES
    reach_lat, reach_lon = 1.1 * radius / meters, 1.1 * radius / meters / scale
    features, errors = _query_buildings(f"{south - reach_lat:.6f},{west - reach_lon:.6f},{north + reach_lat:.6f},{east + reach_lon:.6f}", date)
    if features is None:
        raise RuntimeError("No Overpass server answered the dated query. " + " | ".join(errors))

    def plane(longitudes: Any, latitudes: Any) -> tuple[Any, Any]:
        return longitudes * meters * scale, latitudes * meters

    shapes = [shapely.ops.transform(plane, shapely.geometry.shape(feature["geometry"])) for feature in features]
    tree = shapely.STRtree(shapes)
    for cell in cells:
        center = shapely.geometry.Point(*plane((cell[1] + 0.5) * OSM_CELL_DEGREES, (cell[0] + 0.5) * OSM_CELL_DEGREES))
        near = sorted(int(index) for index in tree.query(center, predicate="dwithin", distance=radius))
        _store_osm_cell(*cell, tuple(features[index] for index in near), date, True)
    cell_buildings.cache_clear()
    return len(features)


def _store_osm_cell(latitude_cell: int, longitude_cell: int, features: tuple[dict[str, Any], ...], date: str | None, frozen: bool) -> None:
    path = osm_cell_path(latitude_cell, longitude_cell)
    if path is not None:
        try:
            if path.is_file():
                previous = path.read_bytes()
                stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(path.stat().st_mtime))
                atomic_write_bytes(path.parent / "replaced" / f"{path.stem}.{stamp}.json", previous)
            atomic_write_bytes(path, json.dumps({
                "version": OSM_CACHE_VERSION,
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **({"date": date} if date else {}),
                **({"frozen": True} if frozen else {}),
                "center": [(longitude_cell + 0.5) * OSM_CELL_DEGREES, (latitude_cell + 0.5) * OSM_CELL_DEGREES],
                "features": list(features),
            }).encode("utf-8"))
        except OSError:
            pass


@lru_cache(maxsize=64)
def cell_buildings(latitude_cell: int, longitude_cell: int) -> tuple[dict[str, Any], ...]:
    """Buildings for one OSM_CELL_DEGREES cell, shared by every camera inside it.

    A disk snapshot keeps nearby panoramas and viewer restarts off the public
    Overpass servers, and pins the footprints a run was computed against. A
    snapshot marked ``frozen`` (``city-analyser-osm freeze``) is never refetched,
    whatever its age; others are refetched after BUILDING_ANALYSIS_OSM_CACHE_DAYS.
    """
    cached = read_osm_cell(latitude_cell, longitude_cell)
    path = osm_cell_path(latitude_cell, longitude_cell)
    if cached is not None and path is not None:
        if cached.get("frozen") or time.time() - path.stat().st_mtime <= _osm_cache_max_age_seconds():
            return tuple(cached["features"])
    try:
        return fetch_osm_cell(latitude_cell, longitude_cell)
    except RuntimeError:
        # Without a network an expired snapshot is still the best answer (and the one the analyses used).
        if cached is not None:
            return tuple(cached["features"])
        raise


# Every tag that says how high a building starts or ends.
HEIGHT_TAGS = ("height", "building:height", "building:levels", "min_height", "building:min_level", "building:min_height", "roof:levels", "roof:height")


def heights_hidden() -> bool:
    """Whether BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS keeps OSM heights and storeys out of the analysis.

    With it, a height or a storey count measured on the photos owes nothing to the tags it may be compared with.
    """
    return os.environ.get("BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS", "").strip().lower() in {"1", "true", "yes"}


def without_heights(features: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copies whose height is unknown; the shared cache is not modified."""
    return [{**feature, "properties": {key: value for key, value in feature["properties"].items() if key not in HEIGHT_TAGS}} for feature in features]


def nearby_buildings(latitude: float, longitude: float, *, tags: bool = False) -> list[dict[str, Any]]:
    """Footprints used for analysis: OSM elements with accepted, current corrections applied.

    Without heights when they are hidden from the analysis; ``tags`` keeps them, to read or show what OSM says.
    """
    features = apply_corrections(osm_buildings(latitude, longitude))
    return without_heights(features) if heights_hidden() and not tags else features


def osm_buildings(latitude: float, longitude: float) -> list[dict[str, Any]]:
    """Return cacheable GeoJSON features exactly as OSM serves them, with identifiers and tags.

    Features are those with a wall within OSM_QUERY_RADIUS_M of the rounded
    camera position, matching an Overpass ``around`` query at that point.
    """
    return buildings_in_reach(cell_buildings(*osm_cell(latitude, longitude)), latitude, longitude)


def buildings_in_reach(features: Iterable[dict[str, Any]], latitude: float, longitude: float) -> list[dict[str, Any]]:
    """The buildings of a cell with a wall within OSM_QUERY_RADIUS_M of the rounded camera position."""
    listed = list(features)
    distances = nearest_wall_distances(build_scene(listed, round(latitude, 4), round(longitude, 4)))
    return [feature for feature, distance in zip(listed, distances) if distance <= OSM_QUERY_RADIUS_M]
