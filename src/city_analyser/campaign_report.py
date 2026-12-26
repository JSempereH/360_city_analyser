"""The report of a campaign: one HTML file that opens without a network, and the same numbers as JSON.

Development blocks by default. ``test=True`` opens the test blocks and writes
the date and the settings to ``test-opened.json``: an entry with other settings
means the test blocks no longer measure an untouched choice, and the report says so.

A run that was not made is reported as "not run"; nothing is filled in for it.
"""

from __future__ import annotations

import base64
import html
import json
import math
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .analysis_cache import atomic_write_bytes, atomic_write_json, canonical_json_sha256
from .building_inspection.crops import crops_directory
from .campaign import CampaignConfig, campaign_dir, experiment_config, run_folders
from .comparison import CATEGORICAL, NUMERIC, Building, Value, collect, compare_dataset
from .comparison import compare as compare_values
from .datasets import dataset_manifest
from .experiments import statistics
from .experiments.runner import code_revision, experiment_dir

REPORT_VERSION = 1
LARGEST = 30
NAMES = {"floors": "Storeys", "height_m": "Height (m)", "construction_year": "Construction year", "building_type": "Use", "surface_material": "Facade material"}
CONSTANT, NEARBY = "typical value (development blocks)", "nearby buildings (register)"


def _known(values: Mapping[str, Value]) -> dict[str, Any]:
    return {name: value.value for name, value in values.items() if value.value is not None}


def reference_sources(buildings: list[Building], attribute: str) -> list[tuple[str, str]]:
    """``(source, lineage)`` an estimate is scored against: the register, blind labels and what OSM says, in that order."""
    found = {(value.source, value.lineage) for building in buildings for value in building.values.get(attribute, {}).values() if value.lineage != "image" and value.value is not None}
    # Another reading of the same record would only repeat the first one.
    found = {item for item in found if item[0] not in ("cadastre_max", "osm_levels_plus_roof")}
    order = {"register": 0, "cadastre": 0, "human": 1, "osm": 2}
    return sorted(found, key=lambda item: (order[item[1]], item[0]))


def _margins(folder: Path) -> dict[str, dict[str, float | None]]:
    out = {}
    for path in (folder / "attributes").rglob("attributes-*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        out[payload["building"]["id"]] = (payload.get("run") or {}).get("margins") or {}
    return out


def _group_names(attribute: str, building: Building, reference: str, distance: float | None) -> dict[str, str]:
    """The groups a building belongs to, by property."""
    floors = next((value.value for name in ("register_storeys", "cadastre_street") if (value := building.values.get("floors", {}).get(name)) and value.value is not None), None)
    best = max(building.views.values(), key=lambda view: view["score"], default=None)
    note = (building.values.get(attribute, {}).get(reference) or Value("", "")).note
    out = {"register warning": "warned about" if note else "no warning", "views": str(min(len(building.views), 4)) + ("+" if len(building.views) >= 4 else "")}
    if floors is not None:
        out["storeys (register)"] = "1 to 3" if floors <= 3 else "4 to 6" if floors <= 6 else "7 or more"
    if distance is not None:
        out["distance"] = "under 15 m" if distance < 15 else "15 to 30 m" if distance <= 30 else "over 30 m"
    if best is not None:
        out["facade seen in the best view"] = "under half" if best["projection_coverage"] < 0.5 else "half or more"
    return out


def build(data_root: Path, config: CampaignConfig, plan: dict[str, Any], only: list[str] | None, part: str) -> dict[str, Any]:
    folders, controls = run_folders(data_root, config), run_folders(data_root, config, controls=True)
    planned = {osm_id: entry for osm_id, entry in plan["buildings"].items() if only is None or osm_id in set(only)}
    # The baselines are taken from development also when the test blocks are scored.
    everything, details = collect(data_root, config.dataset, runs={**folders, **controls}, only=planned)
    development = {building.osm_id for building in everything if planned[building.osm_id]["part"] == "development"}
    chosen = [building for building in everything if planned[building.osm_id]["part"] == part]
    blocks = {building.osm_id: planned[building.osm_id]["block"] for building in everything}
    scale = 111_195.0
    middle = sum(entry["place"][1] for entry in planned.values()) / max(1, len(planned))
    places = {osm_id: (entry["place"][0] * scale * math.cos(math.radians(middle)), entry["place"][1] * scale) for osm_id, entry in planned.items()}
    margins = {run: _margins(folder) for run, folder in folders.items()}
    options = {"resamples": config.bootstrap, "seed": config.seed}
    tables, left_out = [], Counter()
    for attribute in (*NUMERIC, *CATEGORICAL):
        numeric = attribute in NUMERIC
        for reference, lineage in reference_sources(everything, attribute):
            truth_all = {building.osm_id: value.value for building in everything if (value := building.values.get(attribute, {}).get(reference)) and value.value is not None}
            answers: dict[str, dict[str, Any]] = {}
            changed: set[str] = set()
            unnamed: Counter[str] = Counter()
            for run in (*folders, *controls):
                answers[run] = {}
                for building in chosen:
                    given, said = building.values.get(attribute, {}).get(run), building.values.get(attribute, {}).get(reference)
                    if given is None or said is None:
                        continue
                    result = compare_values(given, said, building, attribute)
                    if result["reason"] == "date_gap":
                        # Built or altered between the photo and the record: left out for every run.
                        changed.add(building.osm_id)
                    elif result["status"] == "not_comparable":
                        # The source has no name for this answer. It counts as no answer of this run: leaving the building
                        # out would let an answer choose what it is scored on.
                        unnamed[run] += 1
                    elif given.value is not None:
                        answers[run][building.osm_id] = given.value
            truth = {building.osm_id: truth_all[building.osm_id] for building in chosen if building.osm_id in truth_all and building.osm_id not in changed}
            left_out[f"{attribute} / {reference}"] = len(changed)
            if not truth:
                continue
            constant = statistics.constant_baseline(truth_all, development, numeric)
            yardsticks = {CONSTANT: dict.fromkeys(truth, constant) if constant is not None else {}}
            if lineage in ("register", "cadastre"):
                yardsticks[NEARBY] = statistics.nearby_baseline(truth_all, places, blocks, numeric)
            if lineage != "osm":
                # OSM itself, scored the same way: do photos say more than the free map does?
                name = "osm_levels" if attribute == "floors" else "osm"
                said = {building.osm_id: value.value for building in chosen if (value := building.values.get(attribute, {}).get(name)) and value.value is not None}
                if said:
                    yardsticks["OSM tags"] = said
            rows = {}
            asked = [run for run in answers if any(attribute in building.values and run in building.values[attribute] for building in chosen)]
            for name, given in [*((run, answers[run]) for run in asked), *yardsticks.items()]:
                rows[name] = {"kind": "run" if name in folders else "control" if name in controls else "yardstick", "unnamed": unnamed[name],
                              **statistics.score(attribute, truth, given, blocks, numeric=numeric, margins={b: (margins.get(name, {}).get(b) or {}).get(attribute) for b in truth}, **options)}
            runs = [run for run in asked if run in folders]
            pairs = []
            for index, run in enumerate(runs):
                for other in (*runs[index + 1:], *(control for control in asked if control in controls), *yardsticks):
                    result = statistics.paired(attribute, truth, answers[run], answers[other] if other in answers else yardsticks[other], blocks, numeric=numeric, **options)
                    if result["n"]:
                        pairs.append({"first": run, "second": other, **result})
            membership: dict[str, dict[str, str]] = {}
            for building in chosen:
                for kind, group in _group_names(attribute, building, reference, planned[building.osm_id]["distance_m"]).items():
                    membership.setdefault(kind, {})[building.osm_id] = group
            tables.append({
                "attribute": attribute, "reference": reference, "lineage": lineage, "primary": reference == config.primary_floors, "buildings": len(truth),
                "rows": rows, "pairs": pairs, "groups": {run: {kind: statistics.groups(attribute, truth, answers[run], members, numeric=numeric) for kind, members in membership.items()} for run in runs},
                "points": {run: [[truth[b], round(float(answers[run][b]), 2)] for b in sorted(truth) if b in answers[run]] for run in runs} if numeric else {},
            })
    present = {run.id for run in config.runs if run.id in folders or run.id in controls}
    summaries = {run: json.loads((folder / "run.json").read_text(encoding="utf-8")) for run, folder in {**folders, **controls}.items()}
    return {
        "report_version": REPORT_VERSION, "campaign": config.name, "part": part, "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "trial": only is not None,
        "buildings": len(chosen), "blocks": len({blocks[building.osm_id] for building in chosen}), "tables": tables,
        "largest": largest(chosen, config, list(folders)), "agreement": agreement(chosen, [*folders]),
        "coverage": {"planned": sum(entry["part"] == part for entry in planned.values()), "with_analysis": len(chosen), "photos": dict(details["panoramas"]),
                     "changed": {key: count for key, count in left_out.items() if count}},
        "runs": {run.id: {"settings": run.to_dict(), **({key: summaries[run.id][key] for key in ("statuses", "seconds_per_building", "versions", "code_revision", "finished_at")}
                                                        if run.id in present else {"not_run": True})} for run in config.runs},
        "provenance": {"code_revision": code_revision(), "plan_created_at": plan["created_at"], "plan_settings_sha256": plan["settings_sha256"], "osm_date": config.osm_date,
                       "settings": campaign_fingerprint(config), "register": details["register"], "inputs": details["inputs"], "evaluation": {"bootstrap": config.bootstrap, **config.split_settings()}},
        "credits": ["Footprints and tags: OpenStreetMap contributors, ODbL 1.0", f"Photos: {details['imagery_credit']}", *([details["register"]["attribution"]] if details["register"] else [])],
    }


def campaign_fingerprint(config: CampaignConfig) -> str:
    return canonical_json_sha256({"plan": config.plan_settings(), "runs": [run.to_dict() for run in config.runs], "analysis": config.analysis, "primary": config.primary_floors})


def agreement(buildings: list[Building], runs: list[str]) -> dict[str, Any]:
    """For every attribute, how often each pair of sources says the same (storeys and classes) or nearly (years, heights)."""
    out = {}
    for attribute in (*NUMERIC, *CATEGORICAL):
        sources: dict[str, Value] = {}
        for building in buildings:
            for name, value in building.values.get(attribute, {}).items():
                if value.value is not None and (value.lineage != "image" or name in runs):
                    sources.setdefault(name, value)
        names = sorted(sources)
        cells = {}
        for index, one in enumerate(names):
            for other in names[index + 1:]:
                same = total = 0
                shared: set[str] = set()
                for building in buildings:
                    a, b = building.values[attribute].get(one) if attribute in building.values else None, building.values.get(attribute, {}).get(other)
                    if a is None or b is None or a.value is None or b.value is None:
                        continue
                    result = compare_values(a, b, building, attribute, {"floors": (0.5, 1.0), "height_m": (3.0, 3.0), "construction_year": (10.0, 10.0)})
                    if result["status"] in ("missing", "abstained", "not_comparable"):
                        continue
                    total += 1
                    same += result["status"] == "match"
                    shared |= a.origins & b.origins
                if total:
                    cells[f"{one}|{other}"] = {"n": total, "same": round(same / total, 4), "shared_origin": sorted(shared)}
        if cells:
            out[attribute] = {"sources": names, "cells": cells}
    return out


def largest(buildings: list[Building], config: CampaignConfig, runs: list[str]) -> list[dict[str, Any]]:
    """The largest storey differences between a run and the primary reference, one row per building."""
    rows = []
    for building in buildings:
        known = building.values.get("floors", {})
        reference = known.get(config.primary_floors or "")
        if reference is None or reference.value is None:
            continue
        gaps = {}
        for run in runs:
            if run in known and known[run].value is not None and (result := compare_values(known[run], reference, building, "floors"))["status"] != "not_comparable":
                gaps[run] = result
        if gaps:
            worst = max(gaps, key=lambda run: (abs(gaps[run]["difference"]), run))
            if abs(gaps[worst]["difference"]) >= 1:
                rows.append({"building": building.osm_id, "run": worst, "difference": gaps[worst]["difference"], "reason": gaps[worst]["reason"], "note": reference.note,
                             "values": {name: round(float(value), 1) for name, value in _known(known).items()}, "images": list(known[worst].images)})
    return sorted(rows, key=lambda row: (-abs(row["difference"]), row["building"]))[:LARGEST]


# ---- page ------------------------------------------------------------------------------------------------------------------


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def _interval(item: dict[str, Any] | None, percent: bool = False, sign: bool = False) -> str:
    if not item or item["value"] is None:
        return "-"

    def text(value: float) -> str:
        return f"{100 * value:{'+' if sign else ''}.0f}%" if percent else f"{value:{'+' if sign else ''}.2f}"

    return text(item["value"]) + (f" <small>({text(item['low'])} to {text(item['high'])})</small>" if item["low"] is not None else "")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Cells are HTML already."""
    return ("<div class=wide><table><thead><tr>" + "".join(f"<th>{html.escape(cell)}</th>" for cell in headers) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows) + "</tbody></table></div>")


def _scatter(points: list[list[float]], title: str) -> str:
    """Answers against the reference; the area of a dot is the number of buildings there."""
    counts = Counter((round(x), round(y)) for x, y in points)
    low, high = min(min(pair) for pair in counts), max(max(pair) for pair in counts)
    pad = max(1, (high - low) * 0.05)
    low, high = low - pad, high + pad
    size, left = 260, 40

    def spot(value: float) -> float:
        return (value - low) / (high - low) * (size - left - 10)

    dots = "".join(f"<circle cx='{left + spot(x):.1f}' cy='{size - left - spot(y):.1f}' r='{min(9, 2 + 1.3 * count ** 0.5):.1f}'><title>reference {x}, answer {y}: {count}</title></circle>"
                   for (x, y), count in sorted(counts.items()))
    first, last = round(low + pad), round(high - pad)
    ends = "".join(f"<text x='{left + spot(value):.0f}' y='{size - left + 16}' text-anchor=middle>{value}</text><text x='{left - 6}' y='{size - left - spot(value) + 4:.0f}' text-anchor=end>{value}</text>"
                   for value in {first, last})
    edge = size - left
    return (f"<figure><svg viewBox='0 0 {size} {size}' role=img aria-label='{html.escape(title)}'><path d='M{left} 10V{edge}H{size - 10}' class=axis /><path d='M{left} {edge}L{size - 10} 10' class=same />"
            f"{dots}{ends}<text x='{(left + size) / 2:.0f}' y='{size - 6}' text-anchor=middle>reference</text><text x='12' y='{size / 2:.0f}' text-anchor=middle transform='rotate(-90 12 {size / 2:.0f})'>answer</text></svg>"
            f"<figcaption>{html.escape(title)}</figcaption></figure>")


def _score_rows(table: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    numeric = table["attribute"] in NUMERIC
    exact = {"floors": "Exact", "height_m": "Within 3 m", "construction_year": "Within 10 years"}.get(table["attribute"], "Right")
    headers = ["Source", "Answered", exact, f"{exact}, no answer = wrong"]
    if table["attribute"] == "floors":
        headers.append("Within 1")
    headers += ["Mean abs. error", "Median abs. error", "Bias"] if numeric else ["Mean of classes"]
    rows = []
    for name, row in table["rows"].items():
        label = html.escape(name) + ("" if row["kind"] == "run" else f" <small>{row['kind']}</small>") + ("" if row["reliable"] or not row["answered"] else f" <small>only {row['blocks']} block{'' if row['blocks'] == 1 else 's'}: unreliable</small>")
        cells = [label, f"{row['answered']} of {row['n']}", _interval(row["right"], True), _interval(row["right_of_all"], True)]
        if table["attribute"] == "floors":
            cells.append(_interval(row.get("near"), True))
        if numeric:
            cells += [_interval(row.get("mean_absolute_error")), f"{row['median_absolute_error']:g}" if "median_absolute_error" in row else "-", _interval(row.get("bias"), sign=True)]
        else:
            cells.append(_percent(row.get("balanced")))
        rows.append(cells)
    return headers, rows


def _crops(data_root: Path, config: CampaignConfig, row: dict[str, Any], credits: dict[str, str]) -> str:
    """The photos behind a discrepancy, inside the page, each with its author."""
    shape = next((run.crop for run in config.runs if run.id == row["run"] and run.kind == "vlm"), next((run.crop for run in config.runs if run.kind == "vlm"), "square"))
    out = []
    for path in sorted(crops_directory((data_root / config.dataset).resolve(), row["building"], shape).glob("crop-*.jpg"))[:2]:
        sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        image = str((sidecar.get("view") or {}).get("image_id") or (sidecar.get("source") or {}).get("image_id") or "")
        out.append(f"<figure><img alt='Crop of {html.escape(row['building'])}' src='data:image/jpeg;base64,{base64.b64encode(path.read_bytes()).decode()}'><figcaption>{credits.get(image, html.escape(image))}</figcaption></figure>")
    return "".join(out) or "<p>No crop.</p>"


STYLE = (":root{color-scheme:light dark;--bg:#fbfbf9;--fg:#1c2420;--muted:#56645a;--line:#dde2d8;--mark:#0b6e99}"
         "@media (prefers-color-scheme:dark){:root{--bg:#101413;--fg:#ecf0e8;--muted:#a3b2a8;--line:#2f3934;--mark:#6cc3e8}}"
         "body{margin:0 auto;max-width:1080px;padding:24px 16px;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}"
         "table{border-collapse:collapse;margin:8px 0 18px;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid var(--line);padding:5px 10px 5px 0;text-align:left;vertical-align:top}"
         "th,small,.note,figcaption{color:var(--muted)}.wide{overflow-x:auto}.warn{border-left:3px solid #c77700;padding-left:12px}h2{margin-top:36px}"
         ".row{display:flex;flex-wrap:wrap;gap:16px}figure{margin:0}figure svg{width:260px}figure img{height:300px}circle{fill:var(--mark);fill-opacity:.7}"
         ".axis,.same{fill:none;stroke:var(--muted)}.same{stroke-dasharray:4 4}svg text{fill:var(--muted);font-size:11px}")


def to_html(report: dict[str, Any], data_root: Path, config: CampaignConfig) -> str:
    esc = html.escape
    parts = [f"<h1>{esc(report['campaign'])}: what the 360 photos say about each building</h1>",
             f"<p class=note>{'Development' if report['part'] == 'development' else 'Test'} blocks: {report['buildings']} buildings in {report['blocks']} blocks. {report['created_at']}</p>"]
    if report["trial"]:
        parts.append("<p class=warn>This is a trial on a few buildings. It shows that every step works; its scores mean nothing.</p>")
    if report["part"] == "development":
        parts.append("<p class=warn>These blocks may be used to choose settings, so their scores are not the result. The result comes from the test blocks (<code>report --test</code>).</p>")
    for text in report.get("warnings", []):
        parts.append(f"<p class=warn>{esc(text)}</p>")
    parts.append("<p>The photos are the only input of the runs. OSM gives each footprint and its name, but its heights were hidden from the analysis. The register decides which buildings can be scored and scores them; it reaches no run. "
                 "Intervals are 95 %, from resampling whole city blocks.</p>")
    missing = [run for run, entry in report["runs"].items() if entry.get("not_run")]
    if missing:
        parts.append(f"<p class=warn>Not run: {esc(', '.join(missing))}.</p>")
    ordered = sorted(report["tables"], key=lambda table: (not table["primary"], table["lineage"] == "osm"))
    if not ordered:
        parts.append("<p class=warn>No answer could be scored.</p>")
    for table in ordered:
        headers, rows = _score_rows(table)
        parts.append(f"<h2>{NAMES[table['attribute']]} against {esc(table['reference'])}{' (main result)' if table['primary'] else ''}</h2>")
        if table["lineage"] == "osm":
            parts.append("<p class=note>Anyone can edit OSM tags, and nobody checked these. This shows agreement, not accuracy.</p>")
        cut = max((row.get("cut_at_16", 0) for row in table["rows"].values()), default=0)
        if cut:
            parts.append(f"<p class=note>{cut} buildings have more than 16 storeys. Both sides are cut at 16, the last option the models are given.</p>")
        parts.append(_table(headers, rows))
        odd = [f"{name} {row['unnamed']}" for name, row in table["rows"].items() if row["unnamed"]]
        if odd:
            parts.append(f"<p class=note>Answers this source has no name for, counted as no answer: {esc(', '.join(odd))}.</p>")
        if table["pairs"]:
            pair_rows = [[f"{esc(pair['first'])} minus {esc(pair['second'])}" + ("" if pair["reliable"] else " <small>few blocks: unreliable</small>"), str(pair["n"]), _interval(pair["right"], True, True),
                          _interval(pair.get("absolute_error"), sign=True)] for pair in table["pairs"]]
            parts.append("<details><summary>Differences on the buildings both answered</summary>" + _table(["Pair", "Buildings", "Right answers", "Absolute error"], pair_rows) + "</details>")
        if table["points"] and table["lineage"] != "osm":
            parts.append("<div class=row>" + "".join(_scatter(points, run) for run, points in table["points"].items() if points) + "</div>")
        told = [[esc(name), str(row["margin"]["n"]), "-" if row["margin"]["auroc"] is None else f"{row['margin']['auroc']:.2f}",
                 "; ".join(f"{_percent(point['accuracy'])} right at {_percent(point['coverage'])} answered" for point in row["margin"]["risk_coverage"])] for name, row in table["rows"].items() if row.get("margin")]
        if told:
            parts.append("<h3>Does the model's margin tell right answers from wrong ones?</h3>" + _table(["Run", "Answers", "AUROC (0.5 = no)", "Keeping only the surest"], told))
        if table["lineage"] != "osm":
            group_rows = [[esc(run), esc(kind), esc(group), f"{item['answered']} of {item['n']}", _percent(item["right"]) if "right" in item else "too few",
                           f"{item['mean_absolute_error']:.2f}" if "mean_absolute_error" in item else "-", f"{item['bias']:+.2f}" if "bias" in item else "-"]
                          for run, kinds in table["groups"].items() for kind, groups in kinds.items() for group, item in groups.items()]
            parts.append("<details><summary>By kind of building and view</summary>" + _table(["Run", "Property", "Group", "Answered", "Right", "Mean abs. error", "Bias"], group_rows) + "</details>")
    parts.append("<h2>Which sources agree</h2><p class=note>Share of buildings where both say the same storeys or class, a year within 10 or a height within 3 m. * the two may share an origin, so their agreement proves nothing.</p>")
    for attribute, matrix in report["agreement"].items():
        names = matrix["sources"]
        rows = []
        for one in names:
            cells = [esc(one)]
            for other in names:
                cell = matrix["cells"].get(f"{one}|{other}") or matrix["cells"].get(f"{other}|{one}")
                cells.append("" if one == other else "-" if cell is None else f"{_percent(cell['same'])}{'*' if cell['shared_origin'] else ''} <small>of {cell['n']}</small>")
            rows.append(cells)
        parts.append(f"<h3>{NAMES[attribute]}</h3>" + _table(["", *names], rows))
    parts.append("<h2>Largest storey differences</h2>")
    records = {str(record["id"]): record for record in dataset_manifest(data_root, config.dataset)["images"]}
    credits = {image: f"<a href='{esc(str(record.get('source_page') or ''))}'>{esc(str((record.get('creator') or {}).get('username') or 'unknown author'))}</a>, Mapillary, CC BY-SA 4.0, cropped" for image, record in records.items()}
    for row in report["largest"]:
        values = ", ".join(f"{esc(name)} {value:g}" for name, value in row["values"].items())
        notes = "; ".join(text.replace("_", " ") for text in (row["reason"], row["note"]) if text)
        parts.append(f"<details><summary><a href='https://www.openstreetmap.org/{esc(row['building'])}'>{esc(row['building'])}</a>: {row['difference']:+g} ({esc(row['run'])}){' - ' + esc(notes) if notes else ''}</summary>"
                     f"<p>{values}</p><div class=row>{_crops(data_root, config, row, credits)}</div></details>")
    if not report["largest"]:
        parts.append("<p>None of one storey or more.</p>")
    coverage = report["coverage"]
    parts.append(f"<h2>Coverage</h2><p>{coverage['planned']} buildings planned in these blocks, {coverage['with_analysis']} with a usable mask in some photo. A building without one counts nowhere above, so the scores are about buildings the photos show.</p>")
    if coverage["changed"]:
        parts.append("<p>Left out because the building was built or altered between the photo and the record: " + ", ".join(f"{esc(key)} {count}" for key, count in coverage["changed"].items()) + ".</p>")
    parts.append("<h2>Limits</h2><ul><li>One neighborhood: the scores say nothing certain about other cities.</li><li>The register is a record kept by people, with its own errors; the largest differences above are where to look for them.</li>"
                 "<li>A year is learned from looks: a refurbished facade misleads it.</li><li>The nearby-buildings yardstick reads the register, so it is not something a photo-only method could use.</li>"
                 "<li>Heights have no independent reference here, except the few OSM height tags.</li></ul>")
    run_rows = [[esc(run), esc(json.dumps(entry["settings"], ensure_ascii=False)), "not run" if entry.get("not_run") else esc(", ".join(f"{key} {count}" for key, count in entry["statuses"].items())),
                 "-" if entry.get("not_run") or not entry["seconds_per_building"] else f"{entry['seconds_per_building']['median']:g} s", esc(str(entry.get("code_revision") or "-"))] for run, entry in report["runs"].items()]
    parts.append("<h2>How it was made</h2>" + _table(["Run", "Settings", "Buildings", "Median time", "Code"], run_rows) + f"<details><summary>Inputs</summary><pre>{esc(json.dumps(report['provenance'], indent=2, ensure_ascii=False))}</pre></details>")
    parts.append("<h2>Credits</h2><ul>" + "".join(f"<li>{esc(text)}</li>" for text in report["credits"]) + "</ul>")
    return f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{esc(report['campaign'])}</title><style>{STYLE}</style></head><body>{''.join(parts)}</body></html>\n"


def write_campaign_report(data_root: Path, config: CampaignConfig, plan: dict[str, Any], only: list[str] | None, *, test: bool = False) -> Path:
    """Write the comparison table and the report; returns the HTML file. ``only`` marks a trial, which cannot open the test blocks."""
    folder = campaign_dir(data_root, config)
    folders = run_folders(data_root, config)
    if not folders:
        raise ValueError(f"no run has answers in {experiment_dir(data_root, experiment_config(config, []))}")
    part = "test" if test else "development"
    report = build(data_root, config, plan, only, part)
    if test:
        opened = json.loads((folder / "test-opened.json").read_text(encoding="utf-8")) if (folder / "test-opened.json").is_file() else []
        settings = campaign_fingerprint(config)
        if not any(entry["settings"] == settings for entry in opened):
            opened.append({"opened_at": report["created_at"], "settings": settings, "code_revision": code_revision()})
            atomic_write_json(folder / "test-opened.json", opened)  # type: ignore[arg-type]
        if len(opened) > 1:
            report["warnings"] = [f"The test blocks were opened with {len(opened)} different settings (first on {opened[0]['opened_at']}). Settings chosen after the first look are not measured fairly here."]
    # The table and the viewer's layer hold every planned building: they show values, not scores.
    compare_dataset(data_root, config.dataset, runs=folders, only=only if only is not None else plan["buildings"])
    name = "report" if part == "development" else "report-test"
    atomic_write_json(folder / f"{name}.json", report)
    atomic_write_bytes(folder / f"{name}.html", to_html(report, data_root, config).encode("utf-8"))
    return folder / f"{name}.html"
