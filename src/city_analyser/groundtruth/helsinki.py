"""Reference values from the City of Helsinki's building register for a dataset's buildings.

The city publishes every building's footprint with its storeys, completion date,
use and main facade material. This module reads the area around the panoramas
once (cached with its date), and matches the footprints one to one with the
dataset's OSM footprints, like the cadastre.

What the register says about itself (metadata report of 2016-05-19):

- storeys are those wholly or partly above ground that can hold rooms of the
  building's main use, so a cellar does not count;
- storeys and dates are "partly reliable", materials "to be checked";
- buildings completed before 1981 may have errors and gaps. Those records carry
  ``note`` ``before_1981`` and are reported apart, never dropped silently.

The facade code "other" names no material, so it gives no value.

Data: City of Helsinki, Buildings in Helsinki, CC BY 4.0.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from shapely.geometry import shape
from shapely.ops import unary_union

from ..analysis_cache import atomic_write_bytes
from .matching import (
    MIN_IOU,
    match,
    panorama_points,
    projected_area,
    projected_footprints,
    unmatched,
)

REFERENCE_VERSION = 1
WFS_URL = "https://kartta.hel.fi/ws/geoserver/avoindata/wfs"
LAYER = "avoindata:Rakennukset_alue_rekisteritiedot"
EPSG = 3879
PAGE = 2000
ATTRIBUTION = "City of Helsinki, Buildings in Helsinki, CC BY 4.0"
# Rough box of the municipality: a dataset elsewhere is refused before any request.
AREA = (24.75, 59.90, 25.30, 60.32)
RELIABLE_FROM = 1981
NOTE_OLD = "before_1981"

MATERIALS = {"1": "concrete", "2": "brick", "3": "metal", "4": "stone", "5": "wood", "6": "glass"}
_USES = {
    "house": ("011", "012", "013", "021", "022"), "apartments": ("032", "039"), "retail": ("111", "112", "119"),
    "hotel": ("121", "123", "124", "129"), "office": ("151",), "garage": ("163",), "religious": ("341", "342", "349"),
    "education": ("511", "521", "531", "541", "549"), "industrial": ("691", "692", "699", "711", "712", "719"),
    "public": ("211", "213", "214", "215", "219", "221", "222", "223", "229", "231", "239", "241", "311", "312", "322", "323", "324",
               "331", "351", "352", "353", "354", "359", "369", "721"),
}
USE_TO_TYPE = {code: name for name, codes in _USES.items() for code in codes}
# The 2018 classification, read only when the older use code is missing.
CLASS_TO_TYPE = {"0120": "apartments", "0121": "apartments", "0400": "office"}
_YEAR = re.compile(r"^(\d{4})-")


def _get(url: str) -> dict[str, Any]:
    with urlopen(Request(url, headers={"User-Agent": "360-city-analyser/1.0"}), timeout=120) as response:  # noqa: S310 - fixed public endpoint
        return json.load(response)


def fetch(bounds: tuple[float, float, float, float], cache_dir: Path) -> dict[str, Any]:
    """Register features in ``bounds`` (EPSG:3879) with the day they were read; downloaded once per area."""
    box = ",".join(str(round(value)) for value in bounds)
    path = cache_dir / f"helsinki-{hashlib.sha256(box.encode()).hexdigest()[:16]}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    features: list[dict[str, Any]] = []
    while True:
        page = _get(f"{WFS_URL}?" + urlencode({
            "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": LAYER, "outputFormat": "application/json",
            "srsName": f"EPSG:{EPSG}", "bbox": f"{box},EPSG:{EPSG}", "sortBy": "tietopalvelu_id", "count": PAGE, "startIndex": len(features),
        }))
        features += page["features"]
        if len(page["features"]) < PAGE:
            break
    expected = page.get("numberMatched")
    if isinstance(expected, int) and expected != len(features):
        raise ValueError(f"the Helsinki register announced {expected} buildings and sent {len(features)}; try again")
    snapshot = {"url": WFS_URL, "layer": LAYER, "bbox": box, "retrieved_at": f"{datetime.now(UTC):%Y-%m-%d}", "features": features}
    atomic_write_bytes(path, json.dumps(snapshot, ensure_ascii=False).encode("utf-8"))
    return snapshot


def reference_values(properties: dict[str, Any]) -> dict[str, Any]:
    """The register's fields as this project's attributes; what it does not say is ``None``."""
    storeys, date = properties.get("i_kerrlkm"), _YEAR.match(str(properties.get("c_valmpvm") or ""))
    year = int(date.group(1)) if date and int(date.group(1)) >= 1000 else None
    use, new_class = properties.get("c_kayttark"), properties.get("c_rakennusluokka")
    return {
        "floors": int(storeys) if storeys and storeys >= 1 else None, "construction_year": year,
        "building_type": USE_TO_TYPE.get(str(use)) if use else CLASS_TO_TYPE.get(str(new_class)),
        "surface_material": MATERIALS.get(str(properties.get("c_julkisivu"))),
        "use": use, "use_class_2018": new_class, "facade_code": properties.get("c_julkisivu"),
        # An unknown year cannot show that the record is recent enough.
        "note": None if year is not None and year >= RELIABLE_FROM else NOTE_OLD if year is not None else "year_unknown",
    }


def read_buildings(features: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Standing buildings with one register entry, by permanent building number; footprints of one entry are joined.

    A footprint shared by several entries keeps its shape but no values: they cannot be told apart.
    """
    shapes: dict[str, list[Any]] = {}
    values: dict[str, dict[str, Any]] = {}
    for feature in features:
        properties = feature["properties"]
        if not properties.get("ratu") or properties.get("tila_koodi") != 2 or not feature.get("geometry"):
            continue
        key = str(int(properties["ratu"]))
        shapes.setdefault(key, []).append(shape(feature["geometry"]).buffer(0))
        values[key] = reference_values({} if properties.get("ratu_vastaavuus_koodi") == 3 else properties)
    return {key: {"geometry": unary_union(parts), **values[key]} for key, parts in shapes.items()}


def build_reference(data_root: Path, dataset_id: str, cache_dir: Path, *, min_iou: float = MIN_IOU, log: Callable[[str], None] = print,
                    footprints: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Match and write the reference. ``footprints`` are the OSM geometries to match before any analysis names them."""
    dataset_dir = data_root / dataset_id
    points = panorama_points(data_root, dataset_id)
    west, south, east, north = AREA
    if not all(west <= longitude <= east and south <= latitude <= north for longitude, latitude in points):
        raise ValueError(f"{dataset_id} has panoramas outside Helsinki: its register covers the city only")
    forward, bounds = projected_area(points, EPSG)
    log("Reading the Helsinki building register (cached after the first time)...")
    snapshot = fetch(bounds, cache_dir)
    register = read_buildings(snapshot["features"])
    osm = projected_footprints(dataset_dir, forward, footprints)
    pairs = match(osm, register, min_iou)
    buildings = {osm_id: {"reference": key, "iou": iou, **{name: value for name, value in register[key].items() if name != "geometry"}}
                 for osm_id, key, iou in pairs}
    result = {
        "schema_version": REFERENCE_VERSION, "source": "helsinki", "dataset": dataset_id, "url": WFS_URL, "layer": LAYER,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "released_at": snapshot["retrieved_at"], "attribution": ATTRIBUTION,
        "match": {"min_iou": min_iou, "osm_footprints": len(osm), "register_buildings_in_area": len(register), "matched": len(buildings)},
        "buildings": buildings, "unmatched": unmatched(osm, register, pairs),
    }
    atomic_write_bytes(dataset_dir / "groundtruth" / "helsinki.json", (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return result
