"""Reference values to measure attribute providers against: the Spanish cadastre, the French BDNB, the Helsinki building register, an engineer-labeled evaluation set and OSM tags.

Each source measures different attributes and is never mixed with another in
one score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..attributes.card import review_provenance
from ..attributes.taxonomy import ALL_ATTRIBUTES
from . import bdnb, catastro, helsinki
from .matching import MIN_IOU

SOURCES = ("catastro", "bdnb", "helsinki", "evaluation_set", "osm_tags")
# What each source can tell; anything else from it is ignored.
SOURCE_ATTRIBUTES = {
    "catastro": ("floors", "construction_year", "building_type"),
    "bdnb": ("gem_material", "gem_llrs", "floors", "construction_year", "building_type"),
    "helsinki": ("floors", "construction_year", "building_type", "surface_material"),
    "evaluation_set": ALL_ATTRIBUTES,
    "osm_tags": ("floors", "height_m", "construction_year", "building_type", "surface_material"),
}


def _value(prediction: dict[str, Any]) -> Any:
    if prediction.get("abstained"):
        return None
    if prediction.get("type") == "numeric":
        return prediction.get("value")
    scores = prediction.get("scores") or {}
    return max(scores, key=lambda name: scores[name]) if scores else None


def _attribute_files(dataset_dir: Path, file_name: str) -> list[dict[str, Any]]:
    payloads = []
    for path in sorted((dataset_dir / "attributes").rglob(file_name)):
        try:
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return payloads


def load_truth(dataset_dir: Path, source: str) -> dict[str, dict[str, Any]]:
    """``{building: {attribute: value}}`` from one source; values a source cannot tell are left out."""
    if source not in SOURCE_ATTRIBUTES:
        raise ValueError(f"unknown reference source {source!r} (one of {', '.join(SOURCES)})")
    attributes = SOURCE_ATTRIBUTES[source]
    truth: dict[str, dict[str, Any]] = {}
    if source in ("catastro", "helsinki"):
        path = dataset_dir / "groundtruth" / f"{source}.json"
        if path.is_file():
            for building, record in json.loads(path.read_text(encoding="utf-8"))["buildings"].items():
                values = {name: record.get(name) for name in attributes if record.get(name) is not None}
                if values and record.get("use"):
                    values["use"] = record["use"]  # context for grouping, not scored
                if values and record.get("note"):
                    values["note"] = record["note"]  # the register's own warning, also for grouping
                truth[building] = values
    elif source == "bdnb":
        path = dataset_dir / "groundtruth" / "bdnb.json"
        if path.is_file():
            for building, record in json.loads(path.read_text(encoding="utf-8"))["buildings"].items():
                values = {name: record.get(name) for name in attributes if record.get(name) is not None}
                if values:
                    # Context for grouping, not scored.
                    values.update({key: record[key] for key in ("use", "material_agreement", "wall_family") if record.get(key)})
                truth[building] = values
    elif source == "evaluation_set":
        for payload in _attribute_files(dataset_dir, "attributes-human-review.json"):
            # Attribute by attribute: a partial correction keeps earlier labels, and a label keeps earlier corrections.
            provenance = review_provenance(payload)
            truth[payload["building"]["id"]] = {
                name: value for name, prediction in payload["predictions"].items()
                if name in attributes and provenance[name].get("evaluation") and (value := _value(prediction)) is not None
            }
    elif source == "osm_tags":
        for payload in _attribute_files(dataset_dir, "attributes-osm-tag-prior.json"):
            truth[payload["building"]["id"]] = {
                name: value for name, prediction in payload["predictions"].items()
                if name in attributes and (value := _value(prediction)) is not None
            }
    return {building: values for building, values in truth.items() if values}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reference values for a dataset's buildings, to score attribute providers against.")
    commands = parser.add_subparsers(dest="command", required=True)
    catastro_command = commands.add_parser("catastro", help="match the dataset's OSM footprints to the Spanish cadastre (storeys, year, use)")
    catastro_command.add_argument("dataset")
    catastro_command.add_argument("--data-root", type=Path, default=Path("data"))
    catastro_command.add_argument("--cache-dir", type=Path, default=None, help="where downloaded cadastral files are kept (default: <data-root>/.groundtruth-cache)")
    catastro_command.add_argument("--min-iou", type=float, default=MIN_IOU, help="footprint overlap a match needs (default: %(default)s)")
    bdnb_command = commands.add_parser("bdnb", help="match the dataset's OSM footprints to the French BDNB (wall material as GEM codes, storeys, year, use)")
    bdnb_command.add_argument("dataset")
    bdnb_command.add_argument("--data-root", type=Path, default=Path("data"))
    bdnb_command.add_argument("--cache-dir", type=Path, default=None, help="where the department's BDNB GeoPackage is kept (default: <data-root>/.groundtruth-cache)")
    bdnb_command.add_argument("--department", help="French department code, e.g. 75 (default: looked up from the panoramas)")
    bdnb_command.add_argument("--millesime", default=bdnb.MILLESIME, help="BDNB release (default: %(default)s)")
    bdnb_command.add_argument("--min-iou", type=float, default=MIN_IOU, help="footprint overlap a match needs (default: %(default)s)")
    helsinki_command = commands.add_parser("helsinki", help="match the dataset's OSM footprints to Helsinki's building register (storeys, year, use, facade material)")
    helsinki_command.add_argument("dataset")
    helsinki_command.add_argument("--data-root", type=Path, default=Path("data"))
    helsinki_command.add_argument("--cache-dir", type=Path, default=None, help="where the register's area is kept (default: <data-root>/.groundtruth-cache)")
    helsinki_command.add_argument("--min-iou", type=float, default=MIN_IOU, help="footprint overlap a match needs (default: %(default)s)")
    summary = commands.add_parser("summary", help="how many buildings each source covers, per attribute")
    summary.add_argument("dataset")
    summary.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.command == "catastro":
        try:
            result = catastro.build_reference(args.data_root, args.dataset, args.cache_dir or args.data_root / ".groundtruth-cache", min_iou=args.min_iou)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        found = result["match"]
        print(f"{found['matched']} of {found['osm_footprints']} footprints matched to the cadastre ({found['cadastral_buildings_in_area']} cadastral buildings in the area); "
              f"{sum(record['cadastre_street'] is not None for record in result['buildings'].values())} with storeys on the photographed walls "
              f"-> {args.data_root / args.dataset / 'groundtruth' / 'catastro.json'}")
        return
    if args.command == "bdnb":
        try:
            result = bdnb.build_reference(args.data_root, args.dataset, args.cache_dir or args.data_root / ".groundtruth-cache",
                                department=args.department, millesime=args.millesime, min_iou=args.min_iou)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        found = result["match"]
        agreement = ", ".join(f"{name} {count}" for name, count in result["material_agreement"].items())
        print(f"{found['matched']} of {found['osm_footprints']} footprints matched to the BDNB ({found['bdnb_buildings_in_area']} BDNB buildings in the area); "
              f"wall material: {agreement} -> {args.data_root / args.dataset / 'groundtruth' / 'bdnb.json'}")
        return
    if args.command == "helsinki":
        try:
            result = helsinki.build_reference(args.data_root, args.dataset, args.cache_dir or args.data_root / ".groundtruth-cache", min_iou=args.min_iou)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        found = result["match"]
        print(f"{found['matched']} of {found['osm_footprints']} footprints matched to the register ({found['register_buildings_in_area']} registered buildings in the area); "
              f"{sum(record['note'] is not None for record in result['buildings'].values())} completed before {helsinki.RELIABLE_FROM} or without a year, where the register may be wrong "
              f"-> {args.data_root / args.dataset / 'groundtruth' / 'helsinki.json'}")
        return
    dataset_dir = args.data_root / args.dataset
    for source in SOURCES:
        truth = load_truth(dataset_dir, source)
        counts = {name: sum(name in values for values in truth.values()) for name in ALL_ATTRIBUTES}
        print(f"{source:15s} {len(truth):4d} buildings  " + "  ".join(f"{name} {count}" for name, count in counts.items() if count))


if __name__ == "__main__":
    main()
