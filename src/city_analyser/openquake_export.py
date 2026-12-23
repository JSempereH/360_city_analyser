"""OpenQuake exposure model (NRML 0.5 with a CSV of assets) from the building table and its attributes.

One building becomes one or more assets at its footprint centroid. Its GEM v3
taxonomy string (``CR/LFINF/HEX:5``) joins the material and the lateral
load-resisting system with the storey count. With ``taxonomy="distribution"``
a building whose structure is uncertain is split into one asset per likely
taxonomy, and each asset's ``number`` is that taxonomy's share of the building,
so the uncertainty reaches the risk calculation instead of being dropped at the
top answer. A provider that records joint shares of (material, system) is used as
it is; the others give one distribution per attribute, combined as if independent.
Shares are what the attributes provider recorded (vote shares of a vision-language
model are not calibrated probabilities); the score kind is written with every
asset. Abstentions become the GEM unknown codes (``MAT99``, ``L99``, ``H99``).

A replacement cost per square meter, when given, prices each asset as footprint
area x storeys x cost x share. Buildings whose storeys are unknown are then left
out and counted, rather than priced with an invented height.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from shapely.geometry import shape

from .attributes.taxonomy import GEM_LLRS, GEM_MATERIALS, gem_taxonomy_string

NRML_NAMESPACE = "http://openquake.org/xmlns/nrml/0.5"
ASSETS_FILE = "exposure_assets.csv"
MODEL_FILE = "exposure_model.xml"
TAXONOMY_MODES = ("top", "distribution")
# Taxonomies below this share of a building are dropped (and the rest renormalized), at most this many kept.
DEFAULT_MIN_SHARE = 0.1
DEFAULT_MAX_ASSETS = 4
TAG_NAMES = ("osm_id", "association", "taxonomy_score_kind")
ASSET_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def _distribution(prediction: Any, unknown: str) -> tuple[dict[str, float], str]:
    """Normalized scores of a categorical prediction, or the unknown code when it abstained or is absent."""
    if not isinstance(prediction, dict) or prediction.get("abstained"):
        return {unknown: 1.0}, "abstained"
    scores = {code: float(score) for code, score in (prediction.get("scores") or {}).items() if isinstance(score, (int, float)) and score > 0}
    total = sum(scores.values())
    if not total:
        return {unknown: 1.0}, "abstained"
    return {code: score / total for code, score in scores.items()}, str(prediction.get("score_kind") or "unknown")


def _joint_shares(payload: dict[str, Any] | None) -> dict[tuple[str, str], float]:
    """The provider's joint (material, system) shares, normalized; empty when it recorded none.

    Structures outside the library (``other``) keep their mass under the unknown codes.
    """
    shares: dict[tuple[str, str], float] = {}
    for item in ((payload or {}).get("run") or {}).get("joint") or []:
        if item["share"] > 0:
            known = item["material"] in GEM_MATERIALS and item["llrs"] in GEM_LLRS
            pair = (item["material"], item["llrs"]) if known else ("MAT99", "L99")
            shares[pair] = shares.get(pair, 0.0) + float(item["share"])
    total = sum(shares.values())
    return {pair: share / total for pair, share in shares.items()} if total else {}


def taxonomy_shares(
    payload: dict[str, Any] | None, mode: str = "distribution", min_share: float = DEFAULT_MIN_SHARE, max_assets: int = DEFAULT_MAX_ASSETS,
) -> list[tuple[str, float, str]]:
    """``(GEM taxonomy, share of the building, score kind)``, most likely first; the shares sum to one."""
    if mode not in TAXONOMY_MODES:
        raise ValueError(f"taxonomy mode must be one of {', '.join(TAXONOMY_MODES)}")
    predictions = (payload or {}).get("predictions") or {}
    materials, material_kind = _distribution(predictions.get("gem_material"), "MAT99")
    systems, system_kind = _distribution(predictions.get("gem_llrs"), "L99")
    floors_prediction: dict[str, Any] = predictions.get("floors") if isinstance(predictions.get("floors"), dict) else {}
    floors = floors_prediction.get("value") if not floors_prediction.get("abstained") else None
    floors = float(floors) if isinstance(floors, (int, float)) and not isinstance(floors, bool) else None
    joint = _joint_shares(payload)
    if joint:
        material_kind = system_kind = str((predictions.get("gem_material") or {}).get("score_kind") or "unknown")
    else:
        joint = {(material, system): material_share * system_share
                 for material, material_share in materials.items() for system, system_share in systems.items()}
    kinds = sorted({kind for kind in (material_kind, system_kind) if kind != "abstained"}) or ["abstained"]
    kind = "+".join(kinds)
    combined = sorted(
        ((gem_taxonomy_string(None if material == "MAT99" else material, None if system == "L99" else system, floors), share)
         for (material, system), share in joint.items()),
        key=lambda item: (-item[1], item[0]),
    )
    kept = combined[:1] if mode == "top" else [item for item in combined if item[1] >= min_share][:max_assets] or combined[:1]
    total = sum(share for _, share in kept)
    return [(taxonomy, share / total, kind) for taxonomy, share in kept]


def footprint_area_m2(geometry: Any) -> float | None:
    """Geodesic area of a GeoJSON footprint in square meters (WGS84), or None when it cannot be measured."""
    try:
        from pyproj import Geod

        area = abs(Geod(ellps="WGS84").geometry_area_perimeter(shape(geometry))[0])
    except Exception:  # noqa: BLE001 - a malformed footprint must not stop the export
        return None
    return area if area > 0 else None


def asset_id(building_id: str, index: int, count: int) -> str:
    """OpenQuake asset IDs are plain identifiers: ``way/123/part-2`` becomes ``way_123_part-2``."""
    base = ASSET_ID_UNSAFE.sub("_", building_id)
    return base if count == 1 else f"{base}-t{index + 1}"


def exposure_files(
    rows: list[dict[str, Any]], dataset_id: str, provider: str, *, mode: str = "distribution", min_share: float = DEFAULT_MIN_SHARE,
    max_assets: int = DEFAULT_MAX_ASSETS, replacement_cost_per_m2: float | None = None, currency: str = "EUR",
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """The NRML model and the asset CSV for the building table ``rows`` (with ``_payload`` and ``_geometry``), and a summary."""
    if replacement_cost_per_m2 is not None and replacement_cost_per_m2 <= 0:
        raise ValueError("the replacement cost per square meter must be positive")
    priced = replacement_cost_per_m2 is not None
    columns = ["id", "lon", "lat", "taxonomy", "number", *(["structural"] if priced else []), *TAG_NAMES]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    summary: dict[str, Any] = {"buildings": 0, "assets": 0, "split_buildings": 0, "without_location": 0, "without_storeys_or_area": 0, "unknown_structure": 0}
    sources = {str(source) for row in rows if (source := ((row.get("_payload") or {}).get("run") or {}).get("attribution"))}
    for row in rows:
        longitude, latitude = row.get("centroid_lon"), row.get("centroid_lat")
        if longitude is None or latitude is None:
            summary["without_location"] += 1
            continue
        shares = taxonomy_shares(row.get("_payload"), mode, min_share, max_assets)
        cost = None
        if priced:
            floors = row.get("floors")
            area = footprint_area_m2(row.get("_geometry"))
            if not isinstance(floors, (int, float)) or floors < 1 or area is None:
                summary["without_storeys_or_area"] += 1
                continue
            cost = area * round(floors) * replacement_cost_per_m2
        summary["buildings"] += 1
        summary["split_buildings"] += len(shares) > 1
        summary["unknown_structure"] += shares[0][0].startswith("MAT99/L99")
        for index, (taxonomy, share, kind) in enumerate(shares):
            writer.writerow({
                "id": asset_id(row["building_id"], index, len(shares)), "lon": longitude, "lat": latitude, "taxonomy": taxonomy,
                "number": round(share, 6), **({"structural": round(cost * share, 2)} if cost is not None else {}),
                "osm_id": row["building_id"], "association": row.get("association_status") or "", "taxonomy_score_kind": kind,
            })
            summary["assets"] += 1
    description = (
        f"Buildings of {dataset_id} seen in street-level panoramas; footprints and identifiers from OpenStreetMap; "
        f"structure from the {provider} attributes ({'one asset per likely taxonomy' if mode == 'distribution' else 'most likely taxonomy'}). "
        "Shares are uncalibrated unless the score kind says probability."
        + "".join(f" Contains {source}." for source in sorted(sources))
    )
    cost_types = (
        f'    <conversions>\n      <costTypes>\n        <costType name="structural" type="aggregated" unit={quoteattr(currency)}/>\n'
        "      </costTypes>\n    </conversions>\n"
    ) if priced else ""
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<nrml xmlns="{NRML_NAMESPACE}" xmlns:gml="http://www.opengis.net/gml">\n'
        f'  <exposureModel id={quoteattr(ASSET_ID_UNSAFE.sub("_", dataset_id))} category="buildings" taxonomySource="GEM taxonomy v3">\n'
        f"    <description>{escape(description)}</description>\n"
        f"{cost_types}"
        f"    <tagNames>{' '.join(TAG_NAMES)}</tagNames>\n"
        f"    <assets>{ASSETS_FILE}</assets>\n"
        "  </exposureModel>\n"
        "</nrml>\n"
    )
    summary.update({"taxonomy_mode": mode, "min_share": min_share, "max_assets": max_assets, "replacement_cost_per_m2": replacement_cost_per_m2,
                    "currency": currency if priced else None})
    return {MODEL_FILE: model.encode("utf-8"), ASSETS_FILE: output.getvalue().encode("utf-8")}, summary
