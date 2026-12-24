"""What every source of panoramas has in common.

A source searches an area, says which file to download and writes the manifest record. The images it
returns share one shape, the one Mapillary's API uses, so selection, download and analysis do not
depend on where a panorama came from: ``id``, ``is_pano``, ``captured_at`` (ms), ``geometry`` (GPS as
uploaded), ``computed_geometry`` (the platform's own estimate, if it makes one),
``computed_compass_angle`` (heading of the image center), ``sequence``, ``width``, ``height`` and
``creator``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

from .geo import distance_meters

SOURCE_NAMES = ("mapillary", "panoramax")

# Where the position and the heading a record uses come from.
PLATFORM_COMPUTED = "platform_computed"      # the platform's own reconstruction
ORIGINAL_GPS = "original_gps"                # as uploaded
RECORDED = "recorded"                        # written in the photo's EXIF, by a compass or from the GPS track
PLATFORM_ESTIMATED = "platform_estimated"    # the platform's guess: the camera is assumed to face the way it moves
SEQUENCE_ESTIMATED = "estimated_from_sequence"  # the same guess, made here on request

# A photo uploaded to two platforms keeps its GPS, but its clock may be read in another time zone or corrected.
DUPLICATE_DISTANCE_M = 0.3
DUPLICATE_CLOCK_S = 1.0
DUPLICATE_MIN_MATCHES = 3
DUPLICATE_MAX_OFFSET_S = 15 * 3600
# Neighbors a heading can be derived from: closer is GPS noise, farther is another street.
HEADING_NEIGHBOR_M = (2.0, 30.0)


@dataclass(frozen=True)
class SearchResult:
    images: list[dict[str, Any]]
    truncated: bool = False  # the source holds more than it returned


class ImageSource(Protocol):
    name: str
    provider: str
    fields: tuple[str, ...]  # recorded in the manifest's query

    def search(self, bbox: tuple[float, float, float, float], max_pages: int | None, after_ms: int = 0, before_ms: int = 0) -> SearchResult: ...

    def download_url(self, image: dict[str, Any], size: str) -> tuple[str, str] | None: ...

    def record(self, image: dict[str, Any], local_file: str | None, local_metadata: dict[str, Any] | None = None) -> dict[str, Any]: ...


def sequence_of(image: dict[str, Any]) -> str | None:
    value = image.get("sequence")
    if isinstance(value, dict):
        value = value.get("id")
    return str(value) if isinstance(value, (str, int)) and not isinstance(value, bool) else None


def _original_point(image: dict[str, Any]) -> tuple[float, float] | None:
    coordinates = (image.get("geometry") or {}).get("coordinates")
    return (float(coordinates[0]), float(coordinates[1])) if isinstance(coordinates, (list, tuple)) and len(coordinates) >= 2 else None


def _platform(image: dict[str, Any]) -> tuple[Any, Any]:
    return image.get("_source"), image.get("_instance")


def drop_duplicates(images: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """``images`` without the photos another platform already contributed, and how many were dropped; the first one listed stays.

    The clocks of two uploads can disagree by any constant (7273 s for 510 photos in Paris), so a pair
    counts when both platforms give the same GPS at the same moment, or when at least
    ``DUPLICATE_MIN_MATCHES`` photos of the two sequences share their GPS with one constant offset.
    """
    if len({_platform(image) for image in images}) < 2:
        return images, 0
    cell_deg = DUPLICATE_DISTANCE_M / 111_320
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    pairs: dict[tuple[Any, ...], list[tuple[float, int, int]]] = defaultdict(list)
    for index, image in enumerate(images):
        point, captured = _original_point(image), image.get("captured_at")
        if point is None or not isinstance(captured, (int, float)):
            continue
        lon_deg = cell_deg / max(math.cos(math.radians(min(abs(point[1]), 89.0))), 0.01)
        column, row = math.floor(point[0] / lon_deg), math.floor(point[1] / cell_deg)
        # Longitude cells change width with latitude, by far less than one cell over the extra column searched here.
        for near in ((column + dx, row + dy) for dx in (-2, -1, 0, 1, 2) for dy in (-1, 0, 1)):
            for other in cells.get(near, ()):
                earlier = images[other]
                if _platform(earlier) == _platform(image):
                    continue
                offset = (captured - earlier["captured_at"]) / 1000
                if abs(offset) <= DUPLICATE_MAX_OFFSET_S and distance_meters(point, _original_point(earlier)) <= DUPLICATE_DISTANCE_M:
                    pairs[(_platform(earlier), sequence_of(earlier), _platform(image), sequence_of(image))].append((offset, other, index))
        cells[(column, row)].append(index)
    dropped: set[int] = set()
    for matches in pairs.values():
        for offset, _, index in matches:
            agreeing = {later for value, _, later in matches if abs(value - offset) <= DUPLICATE_CLOCK_S}
            if abs(offset) <= DUPLICATE_CLOCK_S or len(agreeing) >= DUPLICATE_MIN_MATCHES:
                dropped.add(index)
    return [image for index, image in enumerate(images) if index not in dropped], len(dropped)


def estimate_headings(images: list[dict[str, Any]]) -> int:
    """Give panoramas without a heading the direction of travel, marked as an estimate; how many got one.

    It assumes the camera faces the way it moves, which the images themselves do not confirm.
    """
    sequences: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        if sequence_of(image) is not None and _original_point(image) is not None and isinstance(image.get("captured_at"), (int, float)):
            sequences[(*_platform(image), sequence_of(image))].append(image)
    estimated = 0
    for items in sequences.values():
        items.sort(key=lambda image: (image["captured_at"], str(image["id"])))
        for index, image in enumerate(items):
            if image.get("computed_compass_angle") is not None:
                continue
            for start, end in ((index, index + 1), (index - 1, index)):
                if start < 0 or end >= len(items):
                    continue
                a, b = _original_point(items[start]), _original_point(items[end])
                if HEADING_NEIGHBOR_M[0] <= distance_meters(a, b) <= HEADING_NEIGHBOR_M[1]:
                    east = (b[0] - a[0]) * math.cos(math.radians(a[1]))
                    image["computed_compass_angle"] = math.degrees(math.atan2(east, b[1] - a[1])) % 360.0
                    image["_heading_source"] = SEQUENCE_ESTIMATED
                    estimated += 1
                    break
    return estimated


def source_name(record: dict[str, Any]) -> str:
    """The platform of a manifest record; the ones written before there was a choice are Mapillary's."""
    return str(record.get("source") or "mapillary")


def source_label(record: dict[str, Any]) -> str:
    return {"mapillary": "Mapillary", "panoramax": "Panoramax"}.get(source_name(record), source_name(record))


def license_label(record: dict[str, Any]) -> str:
    return "CC BY-SA 4.0" if source_name(record) == "mapillary" else str(record.get("license") or "license not stated")


def imagery_credit(records: list[dict[str, Any]]) -> str:
    """One line crediting every platform and license in ``records``, e.g. ``Mapillary contributors, CC BY-SA 4.0``."""
    credits = sorted({
        f"{source_label(record)} contributors{f' ({record["instance"]})' if record.get('instance') else ''}, {license_label(record)}" for record in records
    })
    return "; ".join(credits) or "no imagery"


def attribution_text(records: list[dict[str, Any]]) -> str:
    """``ATTRIBUTION.md``: the terms of each platform, then author, link and license of every image."""
    names = {source_name(record) for record in records}
    lines = ["# Attribution", ""]
    if "mapillary" in names or not names:
        lines += ["Mapillary images are licensed CC BY-SA 4.0. Keep this file with the images and review Mapillary's current terms before redistributing a dataset.", ""]
    if "panoramax" in names:
        lines += ["Panoramax images keep the license their author chose, given with each image. Keep this file with the images, and never undo the blurring of faces and plates.", ""]
    for record in records:
        author = record["creator"].get("username") or record["creator"].get("id") or "unknown contributor"
        if record.get("instance"):
            author += f" on {source_label(record)} ({record['instance']})"
        lines.append(f"- Image {record['id']} by {author}: {record['source_page']} ({license_label(record)})")
    return "\n".join(lines) + "\n"


def resolution_warning(records: list[dict[str, Any]]) -> str | None:
    """A warning when files hold fewer pixels than the photo that was taken, or None."""
    smaller = [record for record in records if record.get("width") and record.get("original_width") and record["width"] < record["original_width"]]
    if not smaller:
        return None
    sizes = sorted({(record["width"], record["original_width"]) for record in smaller})
    detail = ", ".join(f"{width} of {original} px" for width, original in sizes[:4])
    return f"{len(smaller)} of {len(records)} panoramas were downloaded below their original resolution ({detail}); windows and storeys are harder to read."
