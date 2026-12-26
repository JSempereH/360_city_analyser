"""Attribute taxonomy (OpenFACADES classes plus the GEM v3 structural system) and OSM tag parsing."""

from __future__ import annotations

import re
from typing import Any

from ..osm_footprints import parse_height

TAXONOMY_VERSION = "openfacades-v1+gem-v3"
BUILDING_TYPES = ("apartments", "house", "retail", "office", "hotel", "industrial", "religious", "education", "public", "garage")
SURFACE_MATERIALS = ("brick", "wood", "concrete", "metal", "stone", "glass", "plaster")
# Structure in the GEM Building Taxonomy v3 (Brzev et al., GEM Technical Report 2013-02, and its v3
# updates): the material of the lateral load-resisting system and the type of that system, by their
# GEM codes. The unknown codes (MAT99, L99) and "other" (MATO, LO) are not classes: they are abstentions.
# Facade material above is what covers the structure, not the structure.
GEM_TAXONOMY_VERSION = "gem-building-taxonomy-v3"
GEM_MATERIALS = {
    "CR": "reinforced concrete", "CU": "unreinforced concrete", "C99": "concrete, reinforcement unknown",
    "SRC": "composite steel and concrete", "S": "steel", "ME": "metal other than steel",
    "MUR": "unreinforced masonry", "MCF": "confined masonry", "MR": "reinforced masonry", "M99": "masonry, reinforcement unknown",
    "EU": "earth, unreinforced", "ER": "earth, reinforced", "E99": "earth, reinforcement unknown", "W": "wood",
}
GEM_LLRS = {
    "LFM": "moment frame", "LFINF": "infilled frame", "LFBR": "braced frame", "LPB": "post and beam", "LWAL": "wall",
    "LDUAL": "dual frame-wall system", "LFLS": "flat slab, plate or waffle slab", "LFLSINF": "infilled flat slab, plate or waffle slab",
    "LH": "hybrid lateral load-resisting system", "LN": "no lateral load-resisting system",
}
CATEGORICAL_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "building_type": BUILDING_TYPES, "surface_material": SURFACE_MATERIALS,
    "gem_material": tuple(GEM_MATERIALS), "gem_llrs": tuple(GEM_LLRS),
}


def gem_taxonomy_string(material: str | None, llrs: str | None, floors: float | None) -> str:
    """GEM v3 string of the attributes known here, e.g. ``CR/LFINF/HEX:5``; unknown parts use the GEM unknown codes."""
    height = f"HEX:{int(round(floors))}" if floors is not None and floors >= 1 else "H99"
    return f"{material or 'MAT99'}/{llrs or 'L99'}/{height}"


NUMERIC_ATTRIBUTES = ("floors", "height_m", "construction_year")
ALL_ATTRIBUTES = (*CATEGORICAL_ATTRIBUTES, *NUMERIC_ATTRIBUTES)

# OSM ``building=*`` values that name a class unambiguously. ``yes`` and
# ``residential`` are deliberately absent: they do not say apartments or house.
_TYPE_BY_OSM_VALUE = {
    "apartments": "apartments", "dormitory": "apartments",
    "house": "house", "detached": "house", "semidetached_house": "house", "terrace": "house", "bungalow": "house",
    "retail": "retail", "supermarket": "retail", "kiosk": "retail",
    "office": "office", "commercial": "office",
    "hotel": "hotel",
    "industrial": "industrial", "warehouse": "industrial", "factory": "industrial",
    "church": "religious", "chapel": "religious", "cathedral": "religious", "mosque": "religious", "temple": "religious",
    "synagogue": "religious", "religious": "religious", "monastery": "religious",
    "school": "education", "university": "education", "college": "education", "kindergarten": "education",
    "public": "public", "civic": "public", "government": "public", "hospital": "public", "train_station": "public", "fire_station": "public",
    "garage": "garage", "garages": "garage", "parking": "garage", "carport": "garage",
}
_MATERIAL_BY_OSM_VALUE = {
    "brick": "brick", "wood": "wood", "timber_framing": "wood", "concrete": "concrete", "reinforced_concrete": "concrete",
    "metal": "metal", "steel": "metal", "stone": "stone", "glass": "glass", "plaster": "plaster", "stucco": "plaster",
}
_YEAR = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)")


def type_from_osm(value: Any) -> str | None:
    return _TYPE_BY_OSM_VALUE.get(str(value).strip().lower()) if value is not None else None


def material_from_osm(value: Any) -> str | None:
    return _MATERIAL_BY_OSM_VALUE.get(str(value).strip().lower()) if value is not None else None


def floors_from_osm(value: Any) -> float | None:
    try:
        floors = float(str(value).replace(",", ".").strip())
    except ValueError:
        return None
    return floors if floors >= 0 and floors == floors else None


def height_from_osm(value: Any) -> float | None:
    """Meters from the explicit ``height`` tag ("12", "12 m", "40 ft"). ``building:levels`` is never turned into a height."""
    height = parse_height(value)
    return height if height else None


def year_from_osm(value: Any) -> int | None:
    """First plausible four-digit year of ``start_date`` ("1905", "1905-03-01", "~1900", "1900s")."""
    match = _YEAR.search(str(value)) if value is not None else None
    return int(match.group(1)) if match else None
