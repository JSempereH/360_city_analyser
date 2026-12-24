"""Panoramax panoramas, searched through its STAC API (https://api.panoramax.xyz, a federation of instances).

Angles, checked against real photos (docs/image-sources.md): ``view:azimuth`` is the heading of the
image center, clockwise from north; ``pers:pitch`` is positive when that center looks up and
``pers:roll`` when the right side is down. The position is the uploaded GPS: Panoramax does not correct it.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from fractions import Fraction
from typing import Any
from urllib.parse import urlsplit

from .image_sources import (
    ORIGINAL_GPS,
    PLATFORM_ESTIMATED,
    RECORDED,
    SearchResult,
)
from .mapillary_street_download import (
    EQUIRECTANGULAR_RATIO_TOLERANCE,
    normalize_compass_heading,
    request_json,
    status,
)

API_URL = "https://api.panoramax.xyz/api"
# The API cuts a search at its limit without a next page, so a full answer means: split the area.
SEARCH_LIMIT = 10_000
MAX_SPLITS = 6
# How far the platform's rounded azimuth may be from the EXIF compass and still be that compass.
HEADING_ROUNDING_DEG = 1.0
SIZES = {"auto": ("hd", "sd"), "original": ("hd", "sd"), "2048": ("sd",)}


def camera_up(pitch_deg: object, roll_deg: object) -> list[float] | None:
    """World up in the panorama's own frame (x right, y up, z toward the image center), or None when the tilt is unknown.

    A pitch and roll of exactly zero is what cameras write when they did not measure any: some of those
    photos lean 15 degrees. It is taken as unknown.
    """
    angles = [float(value) for value in (pitch_deg, roll_deg) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)]
    if len(angles) != 2 or angles == [0.0, 0.0]:
        return None
    pitch, roll = (math.radians(value) for value in angles)
    return [round(value, 6) for value in (-math.sin(roll) * math.cos(pitch), math.cos(roll) * math.cos(pitch), math.sin(pitch))]


def _exif_heading(exif: dict[str, Any]) -> float | None:
    try:
        return float(Fraction(str(exif["Exif.GPSInfo.GPSImgDirection"]))) % 360.0
    except (KeyError, ValueError, ZeroDivisionError):
        return None


def _heading(properties: dict[str, Any], exif: dict[str, Any]) -> tuple[float | None, float | None, str | None]:
    """``(heading, EXIF compass, where the heading comes from)``.

    An instance fills a missing heading with the direction of travel and does not say so; the EXIF does.
    """
    recorded = _exif_heading(exif)
    try:
        heading = normalize_compass_heading(properties.get("view:azimuth"))
    except ValueError:
        heading = None
    if heading is None:
        return recorded, recorded, RECORDED if recorded is not None else None
    same = recorded is not None and abs((heading - recorded + 180.0) % 360.0 - 180.0) <= HEADING_ROUNDING_DEG
    return heading, recorded, RECORDED if same else PLATFORM_ESTIMATED


def image_from_item(item: dict[str, Any]) -> dict[str, Any] | None:
    """A STAC item in the shape shared by every source, or None unless it is a full 360 by 180 degree panorama."""
    properties = item.get("properties") or {}
    lens = properties.get("pers:interior_orientation") or {}
    if lens.get("field_of_view") != 360 or not item.get("id"):
        return None
    size = lens.get("sensor_array_dimensions")
    width, height = size if isinstance(size, list) and len(size) == 2 and all(size) else (None, None)
    if width and not math.isclose(width / height, 2.0, rel_tol=EQUIRECTANGULAR_RATIO_TOLERANCE):
        return None
    links = {link.get("rel"): link for link in item.get("links") or () if isinstance(link, dict)}
    try:
        captured = int(datetime.fromisoformat(properties["datetime"]).timestamp() * 1000)
    except (KeyError, TypeError, ValueError):
        captured = None
    heading, recorded, heading_source = _heading(properties, properties.get("exif") or {})
    producers = [str(provider["name"]) for provider in item.get("providers") or () if isinstance(provider, dict) and provider.get("name")]
    account = next((provider for provider in item.get("providers") or () if isinstance(provider, dict) and provider.get("id")), {})
    instance = links.get("via") or {}
    return {
        # Analysis files are named <id>-ids.png and so on, so the id used here has no hyphens.
        "id": str(item["id"]).replace("-", ""), "_source_id": str(item["id"]), "is_pano": True, "captured_at": captured,
        "geometry": item.get("geometry"), "computed_geometry": None,
        "computed_compass_angle": heading, "compass_angle": recorded, "_heading_source": heading_source,
        "sequence": item.get("collection"), "width": width, "height": height,
        "creator": {"id": account.get("id"), "username": ", ".join(dict.fromkeys(producers)) or properties.get("geovisio:producer")},
        "_source": "panoramax", "_instance": instance.get("instance_name"), "_instance_url": instance.get("href"),
        "_license": properties.get("license"), "_license_url": (links.get("license") or {}).get("href"),
        "_pitch": properties.get("pers:pitch"), "_roll": properties.get("pers:roll"),
        "_accuracy_m": properties.get("quality:horizontal_accuracy"),
        "_assets": {name: asset["href"] for name, asset in (item.get("assets") or {}).items() if isinstance(asset, dict) and asset.get("href")},
    }


def _instant(milliseconds: int) -> str:
    return datetime.fromtimestamp(milliseconds / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if milliseconds else ".."


class PanoramaxSource:
    name = "panoramax"
    provider = "Panoramax STAC API"
    fields = ("hd", "sd")

    def __init__(self, api_url: str = API_URL):
        self.api_url = api_url.rstrip("/")
        self.filters = True

    def _ask(self, params: dict[str, str]) -> dict[str, Any]:
        url = f"{self.api_url}/search"
        try:
            return request_json(url, {name: value for name, value in params.items() if self.filters or name != "filter"}, service="Panoramax")
        except RuntimeError as error:
            if self.filters and "HTTP 400" in str(error):
                self.filters = False  # single instances do not filter by field of view; image_from_item does it here
                return self._ask(params)
            if self.api_url == API_URL:
                raise RuntimeError(f"{error}. The federation may be down: search one instance instead, "
                                   "e.g. --panoramax-url https://panoramax.openstreetmap.fr/api or https://panoramax.ign.fr/api") from error
            raise

    def search(self, bbox: tuple[float, float, float, float], max_pages: int | None = None, after_ms: int = 0, before_ms: int = 0) -> SearchResult:
        status("Querying Panoramax...")
        params = {"limit": str(SEARCH_LIMIT), "filter": "field_of_view=360"}
        if after_ms or before_ms:
            params["datetime"] = f"{_instant(after_ms)}/{_instant(before_ms)}"
        origin = urlsplit(self.api_url)
        found: dict[str, dict[str, Any]] = {}
        truncated = False
        pending = [(bbox, 0)]
        while pending:
            (west, south, east, north), depth = pending.pop()
            payload = self._ask({**params, "bbox": f"{west:.7f},{south:.7f},{east:.7f},{north:.7f}"})
            items = payload.get("features")
            if not isinstance(items, list):
                raise RuntimeError("Panoramax API response did not contain a list of pictures")
            for item in items:
                image = image_from_item(item) if isinstance(item, dict) else None
                if image is not None:
                    if image["_instance"] is None:  # asked an instance directly: only the federation names it
                        image["_instance"], image["_instance_url"] = origin.hostname, f"{origin.scheme}://{origin.netloc}"
                    found[image["id"]] = image
            if len(items) >= SEARCH_LIMIT:
                if depth == MAX_SPLITS:
                    truncated = True
                    continue
                middle_lon, middle_lat = (west + east) / 2, (south + north) / 2
                pending += [(box, depth + 1) for box in (
                    (west, south, middle_lon, middle_lat), (middle_lon, south, east, middle_lat),
                    (west, middle_lat, middle_lon, north), (middle_lon, middle_lat, east, north),
                )]
        status(f"  Received {len(found)} panoramas.")
        return SearchResult(list(found.values()), truncated)

    def download_url(self, image: dict[str, Any], size: str) -> tuple[str, str] | None:
        if size not in SIZES:
            raise ValueError("Panoramax offers the original resolution and 2048 px")
        return next(((name, image["_assets"][name]) for name in SIZES[size] if image["_assets"].get(name)), None)

    def page(self, image: dict[str, Any]) -> str:
        """The photo on the instance that hosts it, for people."""
        home = image.get("_instance_url") or self.api_url.removesuffix("/api")
        return f"{home.rstrip('/')}/?focus=pic&pic={image['_source_id']}"

    def record(self, image: dict[str, Any], local_file: str | None, local_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        metadata = local_metadata or {}
        return {
            "id": image["id"], "source_image_id": image["_source_id"],
            "source": self.name, "instance": image.get("_instance"), "instance_url": image.get("_instance_url"),
            "source_page": self.page(image),
            "local_file": local_file,
            "captured_at_ms": image["captured_at"],
            "computed_compass_angle_deg": image["computed_compass_angle"], "raw_compass_angle_deg": image["compass_angle"],
            "heading_source": image.get("_heading_source"),
            "pitch_deg": image.get("_pitch"), "roll_deg": image.get("_roll"),
            "camera_up": camera_up(image.get("_pitch"), image.get("_roll")),
            "sequence_id": image.get("sequence"), "is_pano": True,
            "selected_geometry": image["_selected_geometry"], "geometry": image["geometry"], "computed_geometry": None,
            "position_source": ORIGINAL_GPS, "horizontal_accuracy_m": image.get("_accuracy_m"),
            "width": metadata.get("width", image["width"]), "height": metadata.get("height", image["height"]),
            "original_width": image["width"], "original_height": image["height"],
            "sha256": metadata.get("sha256"),
            "download_image_field": image.get("_download_image_field"),
            "creator": image["creator"],
            "license": image.get("_license"), "license_url": image.get("_license_url"),
        }
