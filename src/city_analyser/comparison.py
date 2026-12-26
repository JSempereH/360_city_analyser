"""city-analyser-compare: what each source says about every building, pair by pair, and why two sources differ.

One row per building, attribute and pair of sources. Each value carries its
``lineage`` (``osm``, ``cadastre``, ``register``, ``image`` or ``human``) and what
it may be ``derived_from``: Spanish OSM storeys and uses are often an import of
the cadastre, so their agreement is not validation. Two values are
``independent`` only when neither lineage nor origin overlaps.

Storeys keep their definitions apart. ``osm_levels`` leaves out the roof levels
that ``osm_levels_plus_roof`` adds; ``cadastre_max`` is the tallest part and
``cadastre_street`` the parts on the photographed walls; ``register_storeys`` is
Helsinki's single count of storeys above ground. Image estimates are scored first
against ``cadastre_street`` or ``register_storeys`` (``PRIMARY_REFERENCE``); that was
fixed before any result was seen.

Everything is read from disk: no network, no model. Nothing here feeds a prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from .analysis_cache import atomic_write_bytes, canonical_json_sha256, file_sha256
from .attributes.card import review_provenance
from .attributes.prior import osm_prior
from .attributes.regional import SPAIN, region_at
from .attributes.review import REVIEW_PROVIDER
from .attributes.taxonomy import BUILDING_TYPES, SURFACE_MATERIALS, floors_from_osm
from .building_analysis import ANALYSIS_VERSION
from .building_inspection.reporting import building_parts
from .building_table import (
    DEFAULT_MIN_OBSERVED_FRACTION,
    _csv_bytes,
    _write_parquet,
    build_rows,
    collect_buildings,
    current_analyses,
)
from .city_blocks import MAX_GAP_M, city_blocks
from .datasets import dataset_manifest
from .experiments.runner import NO_EVIDENCE, code_revision
from .groundtruth import catastro, helsinki
from .image_sources import imagery_credit
from .osm_snapshot import snapshot_features

COMPARISON_VERSION = 1
NUMERIC = ("floors", "height_m", "construction_year")
CATEGORICAL = {"building_type": BUILDING_TYPES, "surface_material": SURFACE_MATERIALS}
ATTRIBUTES = (*NUMERIC, *CATEGORICAL)
# (largest difference that still matches, largest that is close)
TOLERANCES = {"floors": (0.0, 1.0), "height_m": (1.5, 3.0), "construction_year": (5.0, 10.0)}
STATUSES = ("match", "close", "mismatch", "missing", "abstained", "not_comparable")
REASONS = ("same_lineage", "date_gap", "footprint_mismatch", "roof_levels", "setback_attic", "occluded", "low_quality_view")
PRIMARY_REFERENCE = {"floors": ("cadastre_street", "register_storeys")}
# Official registers, by the file that holds them. A dataset lies in one country, so it has at most one.
REGISTERS = {"catastro": catastro.ATTRIBUTION, "helsinki": helsinki.ATTRIBUTION}
REGISTER_LINEAGES = ("cadastre", "register")
# Classes the cadastre can express. A church it files under public services does not contradict "religious".
CADASTRE_TYPES = ("apartments", "house", "industrial", "office", "retail", "public")
HELSINKI_TYPES = tuple(sorted(set(helsinki.USE_TO_TYPE.values())))
HELSINKI_MATERIALS = tuple(helsinki.MATERIALS.values())
# A building is called occluded when its best view shows less than half of its projected facade.
OCCLUDED_COVERAGE = 0.5
# The same record under another definition: when it fits the other source better, the definition explains the difference.
ALTERNATIVES = {
    "osm_levels": ("osm_levels_plus_roof", "roof_levels"), "osm_levels_plus_roof": ("osm_levels", "roof_levels"),
    "cadastre_max": ("cadastre_street", "setback_attic"), "cadastre_street": ("cadastre_max", "setback_attic"),
}
COLUMNS = (
    "osm_id", "block_id", "attribute",
    "source_a", "value_a", "spread_a", "lineage_a", "derived_from_a", "source_b", "value_b", "spread_b", "lineage_b", "derived_from_b",
    "independent", "difference", "status", "reason", "date_a", "date_b", "iou", "reference_note", "best_image_id",
)
# The pose search draws walls as high as OSM says, so a measured height may repeat OSM's (and, in Spain, the cadastre's).
GEOMETRY_PROVIDER = "image-geometry"


@dataclass(frozen=True)
class Value:
    source: str
    lineage: str
    value: float | str | None = None
    spread: float | None = None
    derived_from: tuple[str, ...] = ()
    date: str | None = None
    abstained: bool = False
    # Panoramas an image value rests on; empty when no view could be used.
    images: tuple[str, ...] = ()
    classes: tuple[str, ...] | None = None
    # A register's own warning about the record, e.g. ``before_1981``.
    note: str | None = None

    @property
    def origins(self) -> set[str]:
        return {self.lineage, *(origin.rstrip("?") for origin in self.derived_from)}


@dataclass
class Building:
    osm_id: str
    block_id: str | None
    geometry: dict[str, Any]
    best_image_id: str | None
    views: dict[str, dict[str, Any]]
    # {attribute: {source: value}}
    values: dict[str, dict[str, Value]] = field(default_factory=dict)
    iou: float | None = None
    # "matched", why the register's footprint does not correspond, or None without a register.
    reference_match: str | None = None
    built: tuple[int, ...] = ()

    def add(self, attribute: str, value: Value) -> None:
        self.values.setdefault(attribute, {})[value.source] = value


def _day(milliseconds: Any) -> str | None:
    if not isinstance(milliseconds, (int, float)) or isinstance(milliseconds, bool) or milliseconds <= 0:
        return None
    return f"{datetime.fromtimestamp(milliseconds / 1000, UTC):%Y-%m-%d}"


def _storey_origin(tags: Mapping[str, Any], spain: bool) -> tuple[str, ...]:
    """What the OSM storeys come from: a tag that names the source decides, otherwise Spain means the cadastre, uncertain."""
    named = next((str(tags[key]).lower() for key in ("source:building:levels", "building:levels:source", "source:levels") if tags.get(key)), None)
    if named is not None:
        return ("cadastre",) if "catastro" in named or "cadast" in named else ()
    return ("cadastre?",) if spain else ()


def osm_values(tags: Mapping[str, Any], spain: bool) -> dict[str, list[Value]]:
    """What the OSM tags say. ``building=yes`` and a missing tag are missing values, never guesses."""
    date = str(tags.get("osm_timestamp") or "")[:10] or None
    predictions = osm_prior("", tags).to_dict()["predictions"]
    # The import also fills building=* from the cadastral use.
    origins = {"building_type": ("cadastre?",) if spain else ()}
    out: dict[str, list[Value]] = {}
    for attribute in ("height_m", "construction_year", *CATEGORICAL):
        value, _ = _stated(predictions[attribute])
        if value is not None:
            out[attribute] = [Value("osm", "osm", value, derived_from=origins.get(attribute, ()), date=date, classes=CATEGORICAL.get(attribute))]
    levels, roof = floors_from_osm(tags.get("building:levels")), floors_from_osm(tags.get("roof:levels"))
    if levels:
        origin = _storey_origin(tags, spain)
        out["floors"] = [Value("osm_levels", "osm", levels, derived_from=origin, date=date)]
        if roof is not None:
            out["floors"].append(Value("osm_levels_plus_roof", "osm", levels + roof, derived_from=origin, date=date))
    return out


def cadastre_values(record: Mapping[str, Any], date: str | None) -> dict[str, list[Value]]:
    # Files made before the storeys were told apart only have the maximum, under "floors".
    highest, street = record.get("cadastre_max", record.get("floors")), record.get("cadastre_street")
    out: dict[str, list[Value]] = {"floors": []}
    if street is not None:
        spread = (record.get("street") or {}).get("spread")
        out["floors"].append(Value("cadastre_street", "cadastre", float(street), spread, date=date))
    if highest is not None:
        out["floors"].append(Value("cadastre_max", "cadastre", float(highest), date=date))
    if record.get("construction_year") is not None:
        out["construction_year"] = [Value("cadastre", "cadastre", float(record["construction_year"]), date=date)]
    if record.get("building_type") is not None:
        out["building_type"] = [Value("cadastre", "cadastre", record["building_type"], date=date, classes=CADASTRE_TYPES)]
    return out


def helsinki_values(record: Mapping[str, Any], date: str | None) -> dict[str, list[Value]]:
    classes = {"building_type": HELSINKI_TYPES, "surface_material": HELSINKI_MATERIALS}
    out: dict[str, list[Value]] = {}
    for attribute, source in (("floors", "register_storeys"), ("construction_year", "register"), ("building_type", "register"), ("surface_material", "register")):
        value = record.get(attribute)
        if value is not None:
            out[attribute] = [Value(source, "register", float(value) if attribute in NUMERIC else value, date=date, classes=classes.get(attribute), note=record.get("note"))]
    return out


def _stated(prediction: Mapping[str, Any]) -> tuple[float | str | None, float | None]:
    """(value, spread) of a stored prediction, ``None`` when it abstained."""
    if prediction.get("abstained"):
        return None, None
    if prediction.get("type") == "numeric":
        return prediction.get("value"), prediction.get("spread")
    scores = prediction.get("scores") or {}
    return (max(sorted(scores), key=lambda name: scores[name]) if scores else None), None


def provider_values(payload: Mapping[str, Any], views: Mapping[str, Mapping[str, Any]], best_image_id: str | None, spain: bool) -> dict[str, list[Value]]:
    """Values and abstentions of one attribute file: a vision-language model, the geometric measurement or blind labels."""
    provider = str(payload.get("provider"))
    images = tuple(str(view["image_id"]) for view in payload.get("evidence") or [] if view.get("image_id"))
    human = provider == REVIEW_PROVIDER
    provenance = review_provenance(dict(payload)) if human else {}
    # The first view used is the best one. A label is about the same photos.
    dated = views.get(images[0] if images else best_image_id or "") or {}
    # A measurement made with the OSM heights hidden owes them nothing; an older file does not say, so it may.
    free = (payload.get("run") or {}).get("osm_heights") == "hidden"
    origins = (("osm?", "cadastre?") if spain else ("osm?",)) if provider == GEOMETRY_PROVIDER and not free else ()
    out: dict[str, list[Value]] = {}
    for attribute, prediction in (payload.get("predictions") or {}).items():
        if attribute not in ATTRIBUTES or (human and not provenance[attribute].get("evaluation")):
            continue
        value, spread = _stated(prediction)
        out[attribute] = [Value(provider, "human" if human else "image", value, spread, origins, _day(dated.get("captured_at_ms")), value is None, images,
                                CATEGORICAL.get(attribute))]
    return out


def view_problem(images: Iterable[str], views: Mapping[str, Mapping[str, Any]]) -> str:
    """``low_quality_view`` when no view used is clean, ``occluded`` when the best clean one shows too little of the facade, else empty."""
    clean = [view for image in images if (view := views.get(image)) and view["mask_ok"] and not view["quality_flags"]]
    if not clean:
        return "low_quality_view"
    best = max(clean, key=lambda view: view["score"])
    return "occluded" if best["projection_coverage"] < OCCLUDED_COVERAGE else ""


def _year(date: str | None) -> int | None:
    return int(date[:4]) if date and date[:4].isdigit() else None


def date_gap(date_a: str | None, date_b: str | None, built: Iterable[int]) -> bool:
    """Whether a known construction or alteration falls between two dates. Years only, so a tie counts as a gap."""
    first, second = _year(date_a), _year(date_b)
    return first is not None and second is not None and any(min(first, second) <= year <= max(first, second) for year in built)


def _explained(a: Value, b: Value, building: Building, attribute: str, difference: float | None) -> str:
    """The definition or the view that accounts for a difference, if any."""
    if attribute == "floors" and difference is not None:
        known = building.values.get("floors", {})
        for value, other in ((a, b), (b, a)):
            name, reason = ALTERNATIVES.get(value.source, ("", ""))
            alternative = known.get(name)
            if alternative and alternative.value is not None and abs(float(alternative.value) - float(other.value or 0)) < abs(difference):
                return reason
    for value in (a, b):
        if value.lineage == "image" and (problem := view_problem(value.images, building.views)):
            return problem
    return ""


def compare(a: Value | None, b: Value | None, building: Building, attribute: str, tolerances: Mapping[str, tuple[float, float]] = TOLERANCES) -> dict[str, Any]:
    """``status``, ``reason`` and ``difference`` (a - b) of two values of one building."""
    result: dict[str, Any] = {"difference": None, "status": "missing", "reason": ""}
    for value in (a, b):
        if value is not None and value.abstained:
            return {**result, "status": "abstained", "reason": view_problem(value.images, building.views) if value.lineage == "image" else ""}
    if a is None or b is None:
        return result
    numeric = attribute in NUMERIC
    if numeric:
        result["difference"] = round(float(a.value or 0) - float(b.value or 0), 3)
    if date_gap(a.date, b.date, building.built):
        return {**result, "status": "not_comparable", "reason": "date_gap"}
    if numeric:
        match, close = tolerances[attribute]
        gap = abs(result["difference"])
        status = "match" if gap <= match else "close" if gap <= close else "mismatch"
        equal = gap == 0
    else:
        # A class the other source has no name for says nothing about agreement.
        if (a.classes and b.value not in a.classes) or (b.classes and a.value not in b.classes):
            return {**result, "status": "not_comparable"}
        equal = a.value == b.value
        status = "match" if equal else "mismatch"
    if equal:
        reason = "same_lineage" if a.origins & b.origins else ""
    else:
        reason = _explained(a, b, building, attribute, result["difference"]) if status != "match" else ""
    return {**result, "status": status, "reason": reason}


def _source_rank(value_source: tuple[str, str]) -> tuple[int, str]:
    """Estimates before references, so ``difference`` is the estimate's error: models, geometry, labels, OSM, registers."""
    source, lineage = value_source
    order = {"image": 1 if source == GEOMETRY_PROVIDER else 0, "human": 2, "osm": 3, "cadastre": 4, "register": 4}
    return order[lineage], source


def comparison_rows(buildings: list[Building], tolerances: Mapping[str, tuple[float, float]] = TOLERANCES) -> list[dict[str, Any]]:
    """One row per building, attribute and pair of sources present in the dataset, when either says something or abstains.

    Two readings of one record (``osm_levels`` and ``osm_levels_plus_roof``) are not a pair.
    """
    rows = []
    for attribute in ATTRIBUTES:
        sources = sorted({(value.source, value.lineage) for building in buildings for value in building.values.get(attribute, {}).values()}, key=_source_rank)
        if any(lineage == "cadastre" for _, lineage in sources) and attribute == "floors":
            # Always present, so a cadastre file without them shows as missing values and not as silence.
            sources = sorted({*sources, ("cadastre_street", "cadastre"), ("cadastre_max", "cadastre")}, key=_source_rank)
        for building in buildings:
            known = building.values.get(attribute, {})
            for (name_a, lineage_a), (name_b, lineage_b) in combinations(sources, 2):
                a, b = known.get(name_a), known.get(name_b)
                if (a is None and b is None) or (lineage_a == lineage_b and lineage_a in ("osm", "cadastre")):
                    continue
                result = compare(a, b, building, attribute, tolerances)
                registered = lineage_a in REGISTER_LINEAGES or lineage_b in REGISTER_LINEAGES
                if registered and building.reference_match in ("one_to_many", "many_to_one", "low_overlap"):
                    result = {"difference": None, "status": "not_comparable", "reason": "footprint_mismatch"}
                one, other = a or Value(name_a, lineage_a), b or Value(name_b, lineage_b)
                rows.append({
                    "osm_id": building.osm_id, "block_id": building.block_id, "attribute": attribute,
                    **{f"{key}_{side}": item for side, value in (("a", one), ("b", other)) for key, item in (
                        ("source", value.source), ("value", value.value), ("spread", value.spread), ("lineage", value.lineage),
                        ("derived_from", "+".join(value.derived_from) or None), ("date", value.date))},
                    # Unknown when a side says nothing: there is no value whose origin could be read.
                    "independent": None if a is None or b is None else not one.origins & other.origins, **result,
                    "iou": building.iou if registered else None, "reference_note": one.note or other.note, "best_image_id": building.best_image_id,
                })
    return rows


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _provider_files(dataset_dir: Path, building_id: str) -> list[tuple[Path, dict[str, Any]]]:
    """Attribute files made from the images (models, measurement, blind labels), not the OSM prior or regional statistics."""
    directory = dataset_dir / "attributes" / Path(*building_parts(building_id))
    found = []
    for path in sorted(directory.glob("attributes-*.json")):
        payload = _read_json(path)
        provider = str((payload or {}).get("provider"))
        if payload and (provider.startswith("vlm:") or provider in (GEOMETRY_PROVIDER, REVIEW_PROVIDER)) and (payload.get("building") or {}).get("id") == building_id:
            found.append((path, payload))
    return found


def collect(
    data_root: Path, dataset_id: str, *, verify: bool = False, runs: Mapping[str, Path] | None = None, only: Iterable[str] | None = None,
) -> tuple[list[Building], dict[str, Any]]:
    """Every analyzed building with all its sources' values, and what was read (with hashes).

    ``runs`` are the folders of an experiment's runs: with them, those answers are compared under the run's name
    instead of the dataset's own attribute files. ``only`` keeps some buildings.
    """
    dataset_dir = (data_root / dataset_id).resolve()
    images = [image for image in dataset_manifest(data_root, dataset_id)["images"] if isinstance(image, dict) and image.get("local_file")]
    analyses, panoramas = current_analyses(data_root, dataset_id, images, verify)
    if not analyses:
        raise ValueError(NO_EVIDENCE.replace("under [analysis] in the experiment file ", "in the environment "))
    features, missing_cells = snapshot_features(images)
    blocks = city_blocks(list(features.values()))
    present = [name for name in REGISTERS if (dataset_dir / "groundtruth" / f"{name}.json").is_file()]
    if len(present) > 1:
        raise ValueError(f"{dataset_id} has more than one register ({', '.join(present)}): keep the one of its country in {dataset_dir / 'groundtruth'}")
    register = present[0] if present else None
    register_path = dataset_dir / "groundtruth" / f"{register}.json"
    reference = (_read_json(register_path) if register else None) or {}
    if register and not reference:
        raise ValueError(f"{register_path} is not readable JSON; run city-analyser-groundtruth {register} {dataset_id} again")
    matched, unmatched = reference.get("buildings") or {}, reference.get("unmatched") or {}
    register_date = reference.get("released_at") or str(reference.get("created_at") or "")[:10] or None
    register_values = helsinki_values if register == "helsinki" else cadastre_values
    read: dict[str, str] = {}
    buildings, version_differs = [], []
    wanted = None if only is None else set(only)
    for row in build_rows(collect_buildings(analyses, DEFAULT_MIN_OBSERVED_FRACTION)):
        osm_id = row["building_id"]
        if wanted is not None and osm_id not in wanted:
            continue
        feature, record = features.get(osm_id), matched.get(osm_id)
        tags = feature["properties"] if feature else {}
        if feature and tags.get("osm_version") != row["osm_version"]:
            version_differs.append(osm_id)
        spain = region_at(row["centroid_lon"], row["centroid_lat"]) is SPAIN
        building = Building(osm_id, blocks.get(osm_id), row["_geometry"], row["best_image_id"], {view["image_id"]: view for view in row["_views"]})
        groups = [osm_values(tags, spain)]
        if record:
            building.reference_match, building.iou = "matched", record.get("iou")
            groups.append(register_values(record, register_date))
        elif register:
            why = unmatched.get(osm_id) or {}
            building.reference_match = why.get("kind", "unmatched")
            building.iou = why["candidates"][0]["iou"] if why.get("candidates") else None
        answers = [(None, path, payload) for path, payload in _provider_files(dataset_dir, osm_id) if runs is None or payload["provider"] == REVIEW_PROVIDER]
        answers += [(run, path, payload) for run, folder in (runs or {}).items() for path, payload in _provider_files(folder, osm_id)]
        for run, path, payload in answers:
            read[f"{run or 'dataset'}/{osm_id}/{path.name}"] = file_sha256(path)
            found = provider_values(payload, building.views, building.best_image_id, spain)
            groups.append(found if run is None else {attribute: [replace(value, source=run) for value in values] for attribute, values in found.items()})
        for group in groups:
            for attribute, values in group.items():
                for value in values:
                    building.add(attribute, value)
        osm_year = building.values.get("construction_year", {}).get("osm")
        years = [(record or {}).get("construction_year"), (record or {}).get("last_construction_year"), osm_year.value if osm_year else None]
        building.built = tuple(sorted({int(year) for year in years if year}))
        buildings.append(building)
    inputs = {
        "analyses_sha256": canonical_json_sha256(sorted([str(image["id"]), digest] for image, _, digest in analyses)),
        "footprints_sha256": canonical_json_sha256(list(features.values())),
        "register_sha256": file_sha256(register_path) if register else None, "attributes_sha256": canonical_json_sha256(read), "attribute_files": len(read),
    }
    details = {
        "panoramas": {"in_manifest": len(images), **panoramas}, "inputs": inputs, "missing_osm_cells": missing_cells,
        "osm_version_differs_from_analysis": sorted(version_differs), "imagery_credit": imagery_credit(images),
        "register": {"source": register, "date": register_date, "attribution": REGISTERS[register],
                     "footprints": dict(sorted(Counter(str(building.reference_match) for building in buildings).items())),
                     "outdated": register == "catastro" and not any("cadastre_street" in record for record in matched.values())} if register else None,
    }
    return buildings, details


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per attribute and pair: how many buildings were compared, how they agree, and how the rest divides."""
    pairs: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        pairs.setdefault((row["attribute"], row["source_a"], row["source_b"]), []).append(row)
    out = []
    for (attribute, source_a, source_b), group in pairs.items():
        compared = [row for row in group if row["status"] in ("match", "close", "mismatch")]
        errors = [row["difference"] for row in compared if row["difference"] is not None]
        documented = [row for row in compared if row["reference_note"] is None]
        known = {row["independent"] for row in group} - {None}
        out.append({
            "attribute": attribute, "source_a": source_a, "source_b": source_b, "independent": all(known) if known else None,
            "primary": group[0]["lineage_a"] == "image" and source_b in PRIMARY_REFERENCE.get(attribute, ()),
            "rows": len(group), "compared": len(compared), "blocks": len({row["block_id"] for row in compared}),
            "statuses": {status: count for status in STATUSES if (count := sum(row["status"] == status for row in group))},
            "reasons": {reason: count for reason in REASONS if (count := sum(row["reason"] == reason for row in group))},
            "equal": sum(row["value_a"] == row["value_b"] for row in compared),
            "equal_rate": round(sum(row["value_a"] == row["value_b"] for row in compared) / len(compared), 4) if compared else None,
            # Without the records their own register warns about.
            "compared_without_note": len(documented), "equal_without_note": sum(row["value_a"] == row["value_b"] for row in documented),
            "mean_difference": round(math.fsum(errors) / len(errors), 3) if errors else None,
            "mean_absolute_difference": round(math.fsum(map(abs, errors)) / len(errors), 3) if errors else None,
        })
    return out


def _geojson(buildings: list[Building], rows: list[dict[str, Any]]) -> dict[str, Any]:
    disagreements: dict[str, list[str]] = {}
    for row in rows:
        if row["status"] == "mismatch" and row["independent"]:
            disagreements.setdefault(row["osm_id"], []).append(f"{row['attribute']}: {row['source_a']} / {row['source_b']}")
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature", "id": building.osm_id, "geometry": building.geometry,
        "properties": {
            "osm_id": building.osm_id, "block_id": building.block_id, "best_image_id": building.best_image_id,
            "reference_match": building.reference_match, "iou": building.iou,
            **{f"{attribute}:{source}": value.value for attribute, known in sorted(building.values.items()) for source, value in sorted(known.items())},
            "independent_mismatches": disagreements.get(building.osm_id, []),
        },
    } for building in buildings]}


def compare_dataset(
    data_root: Path, dataset_id: str, *, tolerances: Mapping[str, tuple[float, float]] | None = None, output_dir: Path | None = None, verify: bool = False,
    runs: Mapping[str, Path] | None = None, only: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Write ``comparison.csv``, ``comparison.geojson``, ``comparison.parquet`` (with pyarrow) and ``comparison-summary.json``."""
    limits = {**TOLERANCES, **(tolerances or {})}
    buildings, details = collect(data_root, dataset_id, verify=verify, runs=runs, only=only)
    rows = comparison_rows(buildings, limits)
    output = output_dir or (data_root / dataset_id).resolve() / "exports"
    atomic_write_bytes(output / "comparison.csv", _csv_bytes(COLUMNS, rows))
    atomic_write_bytes(output / "comparison.geojson", (json.dumps(_geojson(buildings, rows), separators=(",", ":")) + "\n").encode("utf-8"))
    files = ["comparison.csv", "comparison.geojson"]
    footprints = {building.osm_id: building.geometry for building in buildings}
    # One column cannot hold numbers and class names: values are text in Parquet, as in CSV.
    typed = [{**row, **{key: None if row[key] is None else str(row[key]) for key in ("value_a", "value_b")}, "_geometry": footprints[row["osm_id"]]} for row in rows]
    if _write_parquet(output / "comparison.parquet", typed, COLUMNS):
        files.append("comparison.parquet")
    else:
        (output / "comparison.parquet").unlink(missing_ok=True)  # an older one would not match the new table
    summary = {
        "comparison_version": COMPARISON_VERSION, "dataset": dataset_id, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "analysis_version": ANALYSIS_VERSION, "code_revision": code_revision(),
        "settings": {"tolerances": {key: list(value) for key, value in limits.items()}, "block_gap_m": MAX_GAP_M, "occluded_coverage": OCCLUDED_COVERAGE,
                     "primary_reference": PRIMARY_REFERENCE},
        "buildings": len(buildings), "blocks": len({building.block_id for building in buildings}), "rows": len(rows), **details,
        "pairs": summarize(rows), "files": files,
        "attribution": f"Footprints and tags: OpenStreetMap contributors, ODbL 1.0. Imagery: {details['imagery_credit']}." + (f" {details['register']['attribution']}." if details["register"] else ""),
    }
    atomic_write_bytes(output / "comparison-summary.json", (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return {**summary, "output": str(output)}


def dataset_agreement(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    """Per building of the last comparison: whether independent sources ``agree``, ``differ`` or cannot be compared (``single``).

    ``differs`` says where, largest gap first; ``weight`` orders the review queue. Empty without a comparison.
    """
    path = dataset_dir / "exports" / "comparison.csv"
    if not path.is_file():
        return {}
    found: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            entry = found.setdefault(row["osm_id"], {"status": "single", "image": row["best_image_id"] or None, "differs": [], "compared": 0, "weight": 0.0})
            if row["independent"] != "True" or row["status"] not in ("match", "close", "mismatch"):
                continue
            entry["compared"] += 1
            if row["status"] == "mismatch":
                # How many times over the limit a number is; a class is either the same or not.
                gap = abs(float(row["difference"])) / TOLERANCES[row["attribute"]][1] if row["difference"] else 1.0
                entry["differs"].append((gap, f"{row['attribute'].replace('_', ' ')}: {row['source_a']} {row['value_a']}, {row['source_b']} {row['value_b']}"))
    for entry in found.values():
        gaps = sorted(entry["differs"], key=lambda item: (-item[0], item[1]))
        entry["weight"] = round(max((gap for gap, _ in gaps), default=0.0), 3)
        entry["differs"] = [text for _, text in gaps]
        entry["status"] = "differ" if gaps else "agree" if entry["compared"] else "single"
    return found


def _tolerance(text: str) -> tuple[str, tuple[float, float]]:
    name, _, limits = text.partition("=")
    try:
        match, close = (float(value) for value in limits.split(","))
    except ValueError:
        match, close = math.nan, math.nan
    if name not in TOLERANCES or not 0 <= match <= close < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r}: write NAME=MATCH,CLOSE with MATCH <= CLOSE and NAME one of {', '.join(TOLERANCES)}")
    return name, (match, close)


def _print(result: dict[str, Any], dataset_id: str) -> None:
    print(f"{result['buildings']} buildings in {result['blocks']} blocks, {result['rows']} comparisons -> {result['output']} ({', '.join(result['files'])}, comparison-summary.json)")
    if result["missing_osm_cells"]:
        print(f"No cached OSM footprints for {len(result['missing_osm_cells'])} cells: tags and blocks there are missing.")
    if result["osm_version_differs_from_analysis"]:
        print(f"{len(result['osm_version_differs_from_analysis'])} buildings have another OSM version now than when they were analyzed.")
    register = result["register"]
    if register is None:
        print(f"No official register: city-analyser-groundtruth catastro {dataset_id} adds it in Spain, helsinki {dataset_id} in Helsinki.")
    else:
        print(f"Footprints in the register ({register['source']}): " + ", ".join(f"{kind} {count}" for kind, count in register["footprints"].items()))
        if register["outdated"]:
            print(f"catastro.json is from an earlier version, without the storeys on the street: rebuild it with city-analyser-groundtruth catastro {dataset_id}")
    for pair in result["pairs"]:
        marks = [mark for mark, on in (("primary", pair["primary"]), ("not independent", pair["independent"] is False)) if on]
        text = f"  {pair['attribute']:18s} {pair['source_a']} / {pair['source_b']}: compared {pair['compared']}"
        if pair["compared"]:
            text += f", equal {pair['equal']} ({pair['equal_rate']:.0%})"
        if pair["compared_without_note"] != pair["compared"]:
            text += f" [{pair['equal_without_note']} of {pair['compared_without_note']} without a register warning]"
        if pair["mean_difference"] is not None:
            text += f", mean difference {pair['mean_difference']:+g}"
        print(text + "; " + ", ".join(f"{status} {count}" for status, count in pair["statuses"].items()) + (f" [{', '.join(marks)}]" if marks else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare what OSM, the official register, the images and blind labels say about every building. Reads files only: no network, no model.")
    parser.add_argument("dataset", help="dataset directory name under --data-root")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=None, help="directory (default: <dataset>/exports)")
    parser.add_argument("--tolerance", type=_tolerance, action="append", default=[], metavar="NAME=MATCH,CLOSE",
                        help="largest differences that count as match and as close, e.g. floors=0,1 (repeatable; defaults: "
                             + ", ".join(f"{name}={match:g},{close:g}" for name, (match, close) in TOLERANCES.items()) + ")")
    parser.add_argument("--verify", action="store_true", help="validate every analysis from its files instead of trusting the run ledger")
    args = parser.parse_args()
    try:
        result = compare_dataset(args.data_root, args.dataset, tolerances=dict(args.tolerance), output_dir=args.output, verify=args.verify)
    except ValueError as error:
        parser.error(str(error))
    _print(result, args.dataset)


if __name__ == "__main__":
    main()
