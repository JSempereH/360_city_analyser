"""Compare two datasets of one area downloaded from different platforms.

    uv run python -m evaluation.compare_sources paris-mapillary paris-panoramax --truth bdnb --output comparison.md

Photos uploaded to both platforms are paired by their original GPS, so resolution, position, heading and
tilt are compared on the same picture. Pose fit and storeys need both datasets analyzed (and
``city-analyser-attributes <dataset> --provider geometry``); whatever is missing is reported as missing.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from typing import Any

from city_analyser.attributes.cli import read_attributes
from city_analyser.attributes.geometry import PROVIDER as GEOMETRY_PROVIDER
from city_analyser.datasets import dataset_manifest
from city_analyser.experiments.metrics import numeric_scores
from city_analyser.geo import distance_meters
from city_analyser.groundtruth import load_truth
from city_analyser.image_sources import imagery_credit



def _key(record: dict[str, Any]) -> tuple[float, float]:
    longitude, latitude = record["geometry"]["coordinates"][:2]
    return round(longitude, 6), round(latitude, 6)


def pairs(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """The same photo in both lists; places where a list has two photos are left out as ambiguous."""
    def unique(records: list[dict[str, Any]]) -> dict[tuple[float, float], dict[str, Any] | None]:
        found: dict[tuple[float, float], dict[str, Any] | None] = {}
        for record in records:
            found[_key(record)] = None if _key(record) in found else record
        return found

    left, right = unique(first), unique(second)
    return [(record, right[key]) for key, record in left.items() if record is not None and right.get(key) is not None]


def _turn(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def _tilt(first: Iterable[float], second: Iterable[float]) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(first, second))))))


def _spread(values: list[float]) -> dict[str, float] | None:
    ordered = sorted(values)
    return {"n": len(ordered), "median": round(median(ordered), 2), "p90": round(ordered[int(0.9 * (len(ordered) - 1))], 2)} if ordered else None


def paired_differences(matched: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, dict[str, float] | None]:
    point = lambda record: tuple(record["selected_geometry"]["coordinates"][:2])  # noqa: E731
    headed = [(a, b) for a, b in matched if a.get("computed_compass_angle_deg") is not None and b.get("computed_compass_angle_deg") is not None]
    return {
        "position used (m)": _spread([distance_meters(point(a), point(b)) for a, b in matched]),
        "heading used (deg)": _spread([_turn(a["computed_compass_angle_deg"], b["computed_compass_angle_deg"]) for a, b in headed]),
        "camera tilt (deg)": _spread([_tilt(a["camera_up"], b["camera_up"]) for a, b in matched if a.get("camera_up") and b.get("camera_up")]),
    }


def _analysis(dataset_dir: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    path = dataset_dir / "analysis" / f"{record['id']}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def describe(data_root: Path, dataset: str, records: list[dict[str, Any]], truth_source: str | None) -> dict[str, Any]:
    dataset_dir = data_root / dataset
    sizes = [(dataset_dir / record["local_file"]).stat().st_size for record in records if record.get("local_file")]
    analyses = [analysis for record in records if (analysis := _analysis(dataset_dir, record)) is not None]
    poses = [analysis["refined_pose"] for analysis in analyses if isinstance(analysis.get("refined_pose"), dict)]
    fits = [pose["facade_iou"] for pose in poses if pose.get("facade_iou") is not None]
    buildings = {str(link["osm_id"]) for analysis in analyses for link in analysis.get("building_ids", {}).values()}
    result: dict[str, Any] = {
        "imagery": imagery_credit(records), "panoramas": len(records),
        "width": sorted({record.get("width") for record in records if record.get("width")}),
        "below_original": sum(bool(record.get("original_width") and record.get("width") and record["width"] < record["original_width"]) for record in records),
        "median_mb": round(median(sizes) / 1e6, 2) if sizes else None,
        "heading_sources": sorted({str(record.get("heading_source")) for record in records}),
        "position_sources": sorted({str(record.get("position_source")) for record in records}),
        "analyzed": len(analyses), "facade_iou": round(median(fits), 3) if fits else None,
        "poses_refined": sum(bool(pose.get("accepted")) for pose in poses), "buildings": buildings, "storeys": {},
    }
    for building in buildings:
        payload = read_attributes(dataset_dir, building, GEOMETRY_PROVIDER) or {}
        value = ((payload.get("attributes") or {}).get("floors") or {}).get("value")
        if value is not None:
            result["storeys"][building] = float(value)
    truth = load_truth(dataset_dir, truth_source) if truth_source else {}
    result["truth"] = {building: float(values["floors"]) for building, values in truth.items() if values.get("floors") is not None}
    return result


def _cell(value: Any) -> str:
    if value is None or value == []:
        return "not available"
    return ", ".join(str(item) for item in value) if isinstance(value, list) else str(value)


def render(names: list[str], sides: list[dict[str, Any]], matched: int, differences: dict[str, Any], truth_source: str | None) -> str:
    rows = [
        ("Imagery", "imagery"), ("Panoramas", "panoramas"), ("Width downloaded (px)", "width"), ("Below original resolution", "below_original"),
        ("Median file (MB)", "median_mb"), ("Heading comes from", "heading_sources"), ("Position comes from", "position_sources"), ("Panoramas analyzed", "analyzed"),
        ("Median wall/mask overlap before pose search (IoU)", "facade_iou"), ("Poses the search corrected", "poses_refined"),
    ]
    lines = [f"| | {names[0]} | {names[1]} |", "| --- | --- | --- |"]
    lines += [f"| {title} | {_cell(sides[0][key])} | {_cell(sides[1][key])} |" for title, key in rows]
    lines.append(f"| Buildings matched | {len(sides[0]['buildings'])} | {len(sides[1]['buildings'])} |")
    # Storeys are scored on one list of buildings, or the platform that skips the hard ones would look better.
    truth = {**sides[0]["truth"], **sides[1]["truth"]}
    common = sorted(building for building in truth if building in sides[0]["buildings"] and building in sides[1]["buildings"])
    both = [building for building in common if building in sides[0]["storeys"] and building in sides[1]["storeys"]]
    for title, chosen in () if truth_source is None else ((f"Storeys against {truth_source}, buildings both match", common), (f"Storeys against {truth_source}, buildings both measure", both)):
        cells = []
        for side in sides:
            score = numeric_scores([truth[building] for building in chosen], [side["storeys"].get(building) for building in chosen], 1.0) if chosen else {}
            cells.append(f"{score['answered']}/{score['n']} measured, MAE {score['mae']}, {score['within_tolerance']:.0%} within one" if score.get("answered") else "not available")
        lines.append(f"| {title} | {cells[0]} | {cells[1]} |")
    lines += ["", f"Differences on the {matched} photos that both platforms hold:", "", "| | Photos | Median | 90th percentile |", "| --- | --- | --- | --- |"]
    lines += [f"| {title} | {value['n']} | {value['median']} | {value['p90']} |" if value else f"| {title} | 0 | not available | not available |" for title, value in differences.items()]
    lines += ["", "The overlap of projected walls and building mask says how well a pose explains the picture; it is not a position error."]
    return "\n".join(lines) + "\n"


def compare(data_root: Path, names: list[str], truth_source: str | None, only_paired: bool) -> str:
    records = [[record for record in dataset_manifest(data_root, name)["images"] if record.get("geometry")] for name in names]
    matched = pairs(*records)
    if only_paired:
        records = [[pair[0] for pair in matched], [pair[1] for pair in matched]]
    sides = [describe(data_root, name, side, truth_source) for name, side in zip(names, records)]
    return render(names, sides, len(matched), paired_differences(matched), truth_source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs=2)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--truth", choices=("bdnb", "catastro"), help="official reference to score storeys with; never an input")
    parser.add_argument("--only-paired", action="store_true", help="describe only the photos both platforms hold")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = compare(args.data_root, args.datasets, args.truth, args.only_paired)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
