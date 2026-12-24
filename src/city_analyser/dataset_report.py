"""One printable page per dataset: coverage, structure, review status, model accuracy and provenance.

``city-analyser-export`` writes it as ``report.html`` next to the tables. It
describes what the viewer card shows for each building (a review, then an OSM
tag, then the model, then the geometric measurement), whatever ``--provider``
the tables use. It is computed from the stored files only: no model, no network
(the OSM dates come from the local cache), and the same files give the same page
apart from its date. Model accuracy is measured against blind engineer labels
(``attributes.review``), never against the cadastre, which stays an evaluation
source of the experiments.

``report_data`` gathers the numbers (JSON-ready, tested); ``render_report`` lays them out.
"""

from __future__ import annotations

import html
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .attributes.card import building_card
from .attributes.cli import read_attributes
from .attributes.review import attribute_summary
from .attributes.taxonomy import GEM_LLRS, GEM_MATERIALS
from .building_analysis import ANALYSIS_VERSION
from .experiments.metrics import TOLERANCE, evaluate
from .experiments.runner import code_revision
from .groundtruth import load_truth
from .image_sources import imagery_credit
from .multi_view_analysis import panorama_coordinates
from .osm_footprints import osm_cell, read_osm_cell

# The viewer's map families and colors (viewer/attribute-map.mjs): three hues checked for color vision deficiency.
MATERIAL_FAMILIES = (
    ("concrete", "Concrete (CR, CU, C99, SRC)", "#2a78d6", ("CR", "CU", "C99", "SRC")),
    ("masonry", "Masonry (MUR, MCF, MR, M99)", "#eb6834", ("MUR", "MCF", "MR", "M99")),
    ("other", "Steel, metal, wood or earth", "#1baf7a", ("S", "ME", "W", "EU", "ER", "E99")),
)
UNDETERMINED_COLOR = "#898781"
FLOOR_BINS = (("1 to 2", 2), ("3 to 4", 4), ("5 to 7", 7), ("8 or more", math.inf))
SOURCES = {"human_review": "Engineer review", "osm_tag": "OSM tag"}
ATTRIBUTE_LABELS = {
    "gem_material": "GEM material", "gem_llrs": "GEM lateral system", "floors": "Floors",
    "building_type": "Use", "surface_material": "Facade material", "construction_year": "Construction year",
}
# Below this many labels an accuracy is only indicative; the interval says how far it may be off.
FEW_LABELS = 30
WORK_LIST = 15


def _value(entry: dict[str, Any] | None) -> Any:
    return None if not entry or entry.get("abstained") else entry.get("value")


def _source(entry: dict[str, Any] | None) -> str:
    if not entry or entry.get("abstained") or entry.get("value") is None:
        return "Not determined"
    if entry.get("source") in SOURCES:
        return SOURCES[entry["source"]]
    return "Model" if str(entry.get("provider", "")).startswith("vlm:") else "Geometric measurement"


def _floor_bin(floors: Any) -> str:
    if floors is None:
        return "Not determined"
    return next(label for label, top in FLOOR_BINS if round(float(floors)) <= top)


def _material_family(code: Any) -> tuple[str, str, str]:
    for key, label, color, codes in MATERIAL_FAMILIES:
        if code in codes:
            return key, label, color
    return "undetermined", "Not determined", UNDETERMINED_COLOR


def _counted(counter: Counter, order: list[str] | None = None) -> list[dict[str, Any]]:
    """Largest first, "Not determined" last (it is not a class), unless ``order`` is given."""
    total = sum(counter.values())
    keys = order if order is not None else [key for key, _ in sorted(counter.items(), key=lambda item: (item[0] == "Not determined", -item[1], str(item[0])))]
    return [{"label": key, "count": counter[key], "share": round(counter[key] / total, 4) if total else 0.0} for key in keys if counter[key]]


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95 % interval of a proportion; honest for small samples, unlike the normal approximation."""
    if n <= 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def _accuracy(dataset_dir: Path, cards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    truth = load_truth(dataset_dir, "evaluation_set")
    predictions = {}
    for building in truth:
        model = (cards.get(building) or {}).get("model")
        payload = read_attributes(dataset_dir, building, model) if model else None
        if payload:
            predictions[building] = payload.get("predictions") or {}
    scores = evaluate(predictions, truth)
    rows = []
    for attribute, result in scores.items():
        row = {"attribute": attribute, "label": ATTRIBUTE_LABELS.get(attribute, attribute), "labels": result["n"], "answered": result["answered"]}
        if "accuracy" in result:
            correct = round(result["accuracy"] * result["answered"])
            row.update(measure="agrees", value=result["accuracy"], interval=wilson_interval(correct, result["answered"]),
                       baseline=result["majority_baseline"], baseline_name="most common label")
        elif "within_tolerance" in result:
            correct = round(result["within_tolerance"] * result["answered"])
            row.update(measure=f"within {TOLERANCE[attribute]:g}", value=result["within_tolerance"], interval=wilson_interval(correct, result["answered"]),
                       mae=result["mae"], bias=result["bias"])
        rows.append(row)
    return {"labeled_buildings": len(truth), "rows": rows}


def _provenance(images: list[dict[str, Any]], analyses: list[tuple[dict[str, Any], dict[str, Any], str]], cards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cells = {}
    for image in images:
        coordinates = panorama_coordinates(image)
        if coordinates is not None:
            cell = osm_cell(coordinates[1], coordinates[0])
            cells.setdefault(cell, read_osm_cell(*cell) or {})
    fetched = sorted(str(cell.get("fetched_at"))[:10] for cell in cells.values() if cell.get("fetched_at"))
    segmentation = Counter(f"{analysis.get('model')} ({analysis.get('model_revision') or 'no revision'})" for _, analysis, _ in analyses)
    attribute_models = Counter(str(card["model"]) for card in cards.values() if card.get("model"))
    try:
        revision = code_revision()
    except Exception:  # noqa: BLE001 - a missing git must not stop the report
        revision = None
    return {
        "analysis_version": ANALYSIS_VERSION, "segmentation_models": _counted(segmentation), "attribute_models": _counted(attribute_models),
        "osm_cells": len(cells), "osm_frozen": sum(bool(cell.get("frozen")) for cell in cells.values()),
        "osm_fetched": [fetched[0], fetched[-1]] if fetched else None, "code_revision": revision,
        "imagery": imagery_credit(images),
    }


def report_data(
    data_root: Path, dataset_id: str, rows: list[dict[str, Any]], coverage: dict[str, Any], images: list[dict[str, Any]],
    analyses: list[tuple[dict[str, Any], dict[str, Any], str]], generated_at: str,
) -> dict[str, Any]:
    """Every number the page shows, from the export's building rows and coverage report."""
    dataset_dir = (data_root / dataset_id).resolve()
    cards = {row["building_id"]: card for row in rows if (card := building_card(dataset_dir, dataset_id, row["building_id"])) is not None}
    material, llrs, floors, gem, sources = Counter(), Counter(), Counter(), Counter(), {name: Counter() for name in ATTRIBUTE_LABELS}
    footprints = []
    for row in rows:
        card = cards.get(row["building_id"])
        attributes = (card or {}).get("attributes") or {}
        if card is not None:
            material[_value(attributes.get("gem_material")) or "Not determined"] += 1
            llrs[_value(attributes.get("gem_llrs")) or "Not determined"] += 1
            floors[_floor_bin(_value(attributes.get("floors")))] += 1
            gem[card["gem"]["string"]] += 1
            for name in ATTRIBUTE_LABELS:
                sources[name][_source(attributes.get(name))] += 1
        family = _material_family(_value(attributes.get("gem_material")))
        footprints.append({"building": row["building_id"], "geometry": row["_geometry"], "family": family[0] if card else "not_surveyed",
                           "gem": card["gem"]["string"] if card else None})
    summary = attribute_summary(dataset_dir, dataset_id)
    queue = sorted((entry["urgency"], building, entry) for building, entry in summary["buildings"].items() if entry["needs_review"])
    complete = sum(card["gem"]["complete"] for card in cards.values())
    accuracy = _accuracy(dataset_dir, cards)
    gem_rows = _counted(gem)
    top = gem_rows[:8]
    if len(gem_rows) > 8:
        top.append({"label": f"{len(gem_rows) - 8} other strings", "count": sum(item["count"] for item in gem_rows[8:]),
                    "share": round(sum(item["share"] for item in gem_rows[8:]), 4)})
    return {
        "dataset": dataset_id, "generated_at": generated_at,
        "figures": {
            "panoramas_analyzed": coverage["panoramas"].get("analyzed_current", 0), "panoramas": coverage["panoramas"].get("in_manifest", 0),
            "buildings_matched": len(rows), "near_captured_streets": coverage["footprints"].get("near_captured_streets"),
            "described": len(cards), "complete_gem": complete, "reviewed": summary["counts"]["reviewed"],
            "needs_review": summary["counts"]["needs_review"], "labeled": accuracy["labeled_buildings"],
        },
        "coverage": coverage,
        "structure": {
            "gem_material": [{**item, "meaning": GEM_MATERIALS.get(item["label"])} for item in _counted(material)],
            "gem_llrs": [{**item, "meaning": GEM_LLRS.get(item["label"])} for item in _counted(llrs)],
            "floors": _counted(floors, [label for label, _ in FLOOR_BINS] + ["Not determined"]),
            "gem_strings": top,
            "sources": {name: _counted(counter) for name, counter in sources.items() if counter},
        },
        "work_list": [{"building": building, "gem": entry["gem"], "reason": entry["needs_review"]} for _, building, entry in queue[:WORK_LIST]],
        "accuracy": accuracy,
        "map": {"footprints": footprints, "captures": [coordinates for image in images if (coordinates := panorama_coordinates(image)) is not None]},
        "provenance": _provenance(images, analyses, cards),
    }


# Rendering

def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _percent(share: float | None) -> str:
    if share is None:
        return "n/a"
    return "<1%" if 0 < share < 0.005 else f"{share * 100:.0f}%"


def _rings(geometry: dict[str, Any]) -> list[list[list[float]]]:
    if geometry.get("type") == "Polygon":
        return geometry["coordinates"]
    if geometry.get("type") == "MultiPolygon":
        return [ring for polygon in geometry["coordinates"] for ring in polygon]
    return []


def _map_svg(data: dict[str, Any], width: int = 640, height: int = 420, pad: int = 12) -> str:
    footprints, captures = data["map"]["footprints"], data["map"]["captures"]
    points = [point for item in footprints if isinstance(item["geometry"], dict) for ring in _rings(item["geometry"]) for point in ring] + list(captures)
    if not points:
        return '<p class="note">No footprint to draw.</p>'
    west, east = min(p[0] for p in points), max(p[0] for p in points)
    south, north = min(p[1] for p in points), max(p[1] for p in points)
    shrink = math.cos(math.radians((south + north) / 2))  # meters per degree of longitude, relative to latitude
    span_x, span_y = max((east - west) * shrink, 1e-9), max(north - south, 1e-9)
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
    offset_x, offset_y = (width - span_x * scale) / 2, (height - span_y * scale) / 2

    def xy(lon: float, lat: float) -> str:
        return f"{offset_x + (lon - west) * shrink * scale:.1f},{offset_y + (north - lat) * scale:.1f}"

    colors = {key: color for key, _, color, _ in MATERIAL_FAMILIES} | {"undetermined": UNDETERMINED_COLOR}
    shapes = []
    for item in footprints:
        rings = _rings(item["geometry"]) if isinstance(item["geometry"], dict) else []
        if not rings:
            continue
        path = " ".join("M" + " L".join(xy(*point[:2]) for point in ring) + " Z" for ring in rings)
        surveyed = item["family"] != "not_surveyed"
        fill = colors.get(item["family"], UNDETERMINED_COLOR) if surveyed else "none"
        title = f"{item['building']} · {item['gem']}" if item["gem"] else f"{item['building']} · not surveyed"
        shapes.append(f'<path d="{path}" fill="{fill}" class="{"footprint" if surveyed else "footprint unsurveyed"}"><title>{_e(title)}</title></path>')
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="1.6" class="capture"/>' for x, y in (xy(*point).split(",") for point in captures))
    meters_per_unit = 111_320 / scale
    bar_m = next((m for m in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if m / meters_per_unit >= 60), 5000)
    bar = bar_m / meters_per_unit
    scale_bar = (f'<g class="scale"><line x1="{pad}" y1="{height - pad}" x2="{pad + bar:.1f}" y2="{height - pad}"/>'
                 f'<text x="{pad}" y="{height - pad - 5}">{bar_m} m</text><text x="{width - pad}" y="{pad + 10}" text-anchor="end">N ↑</text></g>')
    return (f'<svg class="map" viewBox="0 0 {width} {height}" role="img" aria-label="Footprints colored by GEM material family, '
            f'with the capture points">{"".join(shapes)}{dots}{scale_bar}</svg>')


def _bar_table(items: list[dict[str, Any]], caption: str, meaning: bool = False) -> str:
    """Counts with a bar each, scaled to the largest class; "Not determined" is gray, since it is not a class."""
    if not items:
        return ""
    largest = max(item["count"] for item in items) or 1
    body = "".join(
        f'<tr><th scope="row">{_e(item["label"])}{f" <small>{_e(item["meaning"])}</small>" if meaning and item.get("meaning") else ""}</th>'
        f'<td class="bar"><span class="{"undetermined" if item["label"] == "Not determined" else "known"}" style="width:{item["count"] / largest * 100:.1f}%"></span></td>'
        f'<td class="num">{item["count"]}</td><td class="num">{_percent(item["share"])}</td></tr>'
        for item in items
    )
    return f'<table class="bars"><caption>{_e(caption)}</caption><thead><tr><th scope="col">Class</th><th scope="col"><span class="sr">Share</span></th><th scope="col" class="num">Buildings</th><th scope="col" class="num">Share</th></tr></thead><tbody>{body}</tbody></table>'


def _tile(value: Any, label: str, detail: str = "") -> str:
    return f'<div class="tile"><strong>{_e(value)}</strong><span>{_e(label)}</span>{f"<small>{_e(detail)}</small>" if detail else ""}</div>'


STYLE = """
:root { color-scheme: light dark; --undetermined: #898781; --surface: #ffffff; --raised: #f6f5f2; --text: #1f1e1d; --soft: #5f5e5a; --line: #dcdad4; --bar: #2a78d6; --outline: #3b3a38; }
@media (prefers-color-scheme: dark) { :root { --surface: #191919; --raised: #232322; --text: #f1f0ed; --soft: #b5b3ad; --line: #3a3936; --bar: #3d8be5; --outline: #e6e4de; } }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 960px; padding: 32px 24px 48px; background: var(--surface); color: var(--text); font: 14px/1.5 system-ui, sans-serif; }
h1 { margin: 0 0 4px; font-size: 1.6rem; } h2 { margin: 32px 0 8px; font-size: 1.15rem; } h3 { margin: 16px 0 6px; font-size: 0.95rem; }
.lede, .note, small, caption { color: var(--soft); } .note { font-size: 0.85rem; }
table, .map, .tile, dl { break-inside: avoid; } h2, h3 { break-after: avoid; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 8px; margin: 16px 0; }
.tile { display: grid; padding: 10px 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--raised); }
.tile strong { font-size: 1.5rem; font-variant-numeric: tabular-nums; } .tile span { font-weight: 600; } .tile small { font-size: 0.8rem; }
.columns { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 8px 32px; align-items: start; }
.wide { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; margin: 4px 0 12px; font-variant-numeric: tabular-nums; }
caption { text-align: left; font-weight: 600; padding-bottom: 4px; }
th, td { padding: 3px 6px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; font-weight: normal; }
thead th { color: var(--soft); font-size: 0.8rem; } th small { display: block; font-size: 0.75rem; }
.num { text-align: right; white-space: nowrap; }
td.bar { width: 40%; vertical-align: middle; } td.bar span { display: block; height: 10px; min-width: 2px; border-radius: 0 4px 4px 0; background: var(--bar); }
td.bar span.undetermined { background: var(--undetermined); }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
.map { width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px; background: var(--raised); }
.map .footprint { stroke: var(--outline); stroke-width: 0.6; fill-rule: evenodd; }
.map .unsurveyed { stroke: var(--soft); stroke-dasharray: 2 2; }
.map .capture { fill: var(--text); opacity: 0.55; } .map .scale line { stroke: var(--text); stroke-width: 2; } .map .scale text { fill: var(--text); font-size: 11px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; padding: 0; margin: 8px 0; list-style: none; font-size: 0.85rem; }
.legend i { display: inline-block; width: 12px; height: 12px; margin-right: 6px; border: 1px solid var(--outline); border-radius: 2px; vertical-align: -1px; }
.legend i.dashed { border-style: dashed; background: none; } .legend i.dot { width: 6px; height: 6px; border-radius: 50%; background: var(--text); border: 0; vertical-align: 1px; }
dl { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 2px 16px; margin: 0; } dt { color: var(--soft); } dd { margin: 0; overflow-wrap: anywhere; }
@page { size: A4; margin: 14mm; }
@media print { body { max-width: none; padding: 0; font-size: 11px; } h2 { margin-top: 20px; } .columns { grid-template-columns: 1fr 1fr; } .tiles { grid-template-columns: repeat(5, 1fr); } }
@media (max-width: 480px) { body { padding: 20px 12px 32px; } .columns { grid-template-columns: 1fr; } }
"""


def render_report(data: dict[str, Any]) -> str:
    figures, coverage, structure = data["figures"], data["coverage"], data["structure"]
    footprints, fractions = coverage["footprints"], coverage["fractions"]
    near = figures["near_captured_streets"]
    tiles = "".join((
        _tile(f"{figures['panoramas_analyzed']} / {figures['panoramas']}", "Panoramas analyzed"),
        _tile(figures["buildings_matched"], "Buildings seen", f"of {near} near the captured streets" if near else ""),
        _tile(figures["described"], "With attributes", f"{figures['complete_gem']} with a complete GEM string"),
        _tile(figures["reviewed"], "Reviewed by an engineer", f"{figures['needs_review']} model answers to check"),
        _tile(figures["labeled"], "Blind labels", "ground truth for the accuracy below"),
    ))
    families = Counter(item["family"] for item in data["map"]["footprints"])
    legend = "".join(
        f'<li><i style="background:{color}"></i>{_e(label)} ({families[key]})</li>'
        for key, label, color, _ in MATERIAL_FAMILIES if families[key]
    ) + (f'<li><i style="background:{UNDETERMINED_COLOR}"></i>Material not determined ({families["undetermined"]})</li>' if families["undetermined"] else "") \
      + (f'<li><i class="dashed"></i>Not surveyed yet ({families["not_surveyed"]})</li>' if families["not_surveyed"] else "") \
      + '<li><i class="dot"></i>Panorama</li>'
    coverage_rows = [
        ("Footprints near the captured streets", footprints.get("near_captured_streets")),
        ("In line of sight of a panorama", footprints.get("in_line_of_sight")),
        ("Seen in the imagery and matched", footprints.get("matched")),
        ("Seen from two or more panoramas", footprints.get("multi_view")),
        ("Seen from one panorama", footprints.get("single_view")),
        ("Only weak views (small or flagged)", footprints.get("weak_views_only")),
        ("In line of sight but not matched", footprints.get("seen_but_not_matched")),
    ]
    coverage_table = "".join(f'<tr><th scope="row">{_e(label)}</th><td class="num">{_e(value)}</td></tr>' for label, value in coverage_rows if value is not None)
    shares = "; ".join(f"{label} {_percent(fractions[key])}" for key, label in (
        ("matched_of_nearby", "matched"), ("usable_view_of_nearby", "with a usable view"), ("line_of_sight_of_nearby", "in line of sight"),
    ) if fractions.get(key) is not None)
    source_rows = "".join(
        f'<tr><th scope="row">{_e(ATTRIBUTE_LABELS[name])}</th>'
        + "".join(f'<td class="num">{next((item["count"] for item in items if item["label"] == source), 0)}</td>'
                  for source in ("Engineer review", "OSM tag", "Model", "Geometric measurement", "Not determined"))
        + "</tr>"
        for name, items in structure["sources"].items()
    )
    accuracy = data["accuracy"]
    if accuracy["rows"]:
        accuracy_rows = "".join(
            f'<tr><th scope="row">{_e(row["label"])}</th><td class="num">{row["labels"]}</td><td class="num">{row["answered"]}</td>'
            f'<td class="num">{_percent(row.get("value"))} <small>{_e(row.get("measure", ""))}</small></td>'
            f'<td class="num">{_percent(row["interval"][0]) + " to " + _percent(row["interval"][1]) if row.get("interval") else "n/a"}</td>'
            f'<td class="num">{_percent(row["baseline"]) + " (" + _e(row["baseline_name"]) + ")" if row.get("baseline") is not None else ("MAE " + _e(row["mae"]) + ", bias " + _e(row["bias"])) if "mae" in row else ""}</td></tr>'
            for row in accuracy["rows"]
        )
        few = accuracy["labeled_buildings"] < FEW_LABELS
        accuracy_html = (
            '<div class="wide"><table><thead><tr><th scope="col">Attribute</th><th scope="col" class="num">Labels</th><th scope="col" class="num">Model answered</th>'
            '<th scope="col" class="num">Model agrees</th><th scope="col" class="num">95% interval</th><th scope="col" class="num">Reference point</th></tr></thead>'
            f"<tbody>{accuracy_rows}</tbody></table></div>"
            '<p class="note">Agreement counts the buildings the model answered; abstentions lower "Model answered", not agreement. '
            "The reference point is what always answering the most common label would score."
            + (f" With fewer than {FEW_LABELS} labeled buildings these figures are indicative only." if few else "") + "</p>"
        )
    else:
        accuracy_html = ('<p class="note">No blind labels yet. Label a random sample of buildings in the viewer with <code>blind=1</code> in its URL: '
                         "the answers stay hidden while you label, and every label made there counts as ground truth.</p>")
    work = "".join(
        f'<tr><td>{_e(item["building"])}</td><td>{_e(item["gem"])}</td><td>{_e(item["reason"])}</td></tr>' for item in data["work_list"]
    )
    work_html = (f'<div class="wide"><table><thead><tr><th scope="col">Building</th><th scope="col">Model\'s GEM string</th><th scope="col">Why</th></tr></thead><tbody>{work}</tbody></table></div>'
                 if work else '<p class="note">No model answer is flagged for review.</p>')
    provenance = data["provenance"]
    osm = (f"{provenance['osm_cells']} cells fetched {provenance['osm_fetched'][0]}"
           + (f" to {provenance['osm_fetched'][1]}" if provenance["osm_fetched"][1] != provenance["osm_fetched"][0] else "")
           + f", {provenance['osm_frozen']} frozen") if provenance["osm_fetched"] else f"{provenance['osm_cells']} cells, none in the local cache"

    def models(items: list[dict[str, Any]]) -> str:
        return "; ".join(f"{item['label']} ({item['count']})" for item in items) or "none"
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(data["dataset"])}: building survey report</title><style>{STYLE}</style></head>
<body>
<header><h1>{_e(data["dataset"])}: building survey</h1>
<p class="lede">Generated {_e(data["generated_at"].replace("T", " ").removesuffix("Z")[:16])} UTC from street-level panoramas and OpenStreetMap footprints. Each value is what the viewer shows:
an engineer's review, then an OSM tag, then the model, then a geometric measurement.</p></header>
<section><div class="tiles">{tiles}</div></section>
<section><h2>Map</h2>{_map_svg(data)}<ul class="legend">{legend}</ul>
<p class="note">Colored by GEM material family; hover a footprint for its GEM string. Buildings near the streets that no panorama matched are counted below, not drawn.</p></section>
<section><h2>Coverage</h2><table><tbody>{coverage_table}</tbody></table>
<p class="note">{_e(shares + ". " if shares else "")}{_e(coverage["note"])}</p></section>
<section><h2>Structure</h2><div class="columns">
{_bar_table(structure["gem_material"], "GEM material", meaning=True)}
{_bar_table(structure["gem_llrs"], "GEM lateral load-resisting system", meaning=True)}
{_bar_table(structure["floors"], "Floors above ground")}
{_bar_table(structure["gem_strings"], "Most common GEM v3 strings")}
</div>
<h3>Where each value comes from</h3>
<div class="wide"><table><thead><tr><th scope="col">Attribute</th><th scope="col" class="num">Engineer review</th><th scope="col" class="num">OSM tag</th><th scope="col" class="num">Model</th>
<th scope="col" class="num">Geometric</th><th scope="col" class="num">Not determined</th></tr></thead><tbody>{source_rows}</tbody></table></div>
<p class="note">Model values are uncalibrated votes of a general-purpose vision-language model; check them against the accuracy below before using them in a risk model.</p></section>
<section><h2>Model accuracy against blind engineer labels</h2>{accuracy_html}</section>
<section><h2>Answers to check</h2><p class="note">The model answers most worth an engineer's look, weakest first ({figures["needs_review"]} in all; the viewer's Review tab lists them).</p>{work_html}</section>
<section><h2>Provenance</h2><dl>
<dt>Analysis version</dt><dd>{_e(provenance["analysis_version"])}</dd>
<dt>Segmentation model</dt><dd>{_e(models(provenance["segmentation_models"]))}</dd>
<dt>Attribute model</dt><dd>{_e(models(provenance["attribute_models"]))}</dd>
<dt>OSM footprints</dt><dd>{_e(osm)}</dd>
<dt>Code revision</dt><dd>{_e(provenance["code_revision"] or "unknown")}</dd>
<dt>Licenses</dt><dd>Footprints: OpenStreetMap contributors, ODbL 1.0. Imagery: {_e(provenance["imagery"])}.</dd>
</dl></section>
</body>
</html>
"""
