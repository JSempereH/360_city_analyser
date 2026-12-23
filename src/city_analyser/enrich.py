"""city-analyser-enrich: combine a dataset's model answers with the regional prior, and write what a global model can use.

    city-analyser-enrich madrid-salesas --gem Exposure_Summary_Adm1_Taxonomy.csv --iso3 ESP --region ES-MD \\
        --settlement BIG_CITY --provider vlm_Qwen_Qwen3-VL-8B-Instruct --calibration lisboa-alvalade:evaluation_set:PRT

The answers are used only when all of this holds; otherwise every building gets the prior alone, nothing is offered to a
global model, and ``structure-update.json`` says why (``answers_not_used``):

* the labels are far from the buildings described here (closer ones are dropped);
* both sets were answered with the same prompt, without a regional construction history in it: that text is already a
  regional prior, and multiplying by GEM's would count the region twice;
* the labels cover separate zones, and the answers beat the prior in the zone left out, beyond sampling error.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from shapely.geometry import shape

from .analysis_cache import atomic_write_bytes, atomic_write_json
from .attributes.calibration import (
    ABSTAINED,
    MIN_LABELS_PER_CLASS,
    MIN_ZONES,
    LabeledBuilding,
    StructureEvidence,
    Validation,
    fit_evidence,
    posterior,
    validate,
)
from .attributes.cli import attributes_path, write_attributes
from .attributes.global_prior import (
    ATTRIBUTION,
    PROVIDER,
    SETTLEMENTS,
    USES,
    RegionalPrior,
    attributes_from_shares,
    band_of,
    prior_attributes,
)
from .attributes.models import BuildingAttributes, NumericPrediction
from .geo import distance_meters
from .global_contribution import evidence_record, update_shares
from .groundtruth import load_truth
from .groundtruth.matching import dataset_footprints

POSTERIOR_PROVIDER = "gem-prior-calibrated"
# Labels closer than this chain into one zone, which is held out whole; labels this close to a described building are dropped.
ZONE_GAP_M = 150.0
BLOCK_DEGREES = 0.002  # about 200 m: neighbors resampled together
OSM_ATTRIBUTION = "Footprints and identifiers: OpenStreetMap contributors, ODbL 1.0."
Payloads = dict[str, dict[str, Any]]


def answer(predictions: dict[str, Any], name: str) -> str:
    item = predictions.get(name) or {}
    scores = item.get("scores") or {}
    return ABSTAINED if item.get("abstained") or not scores else max(scores, key=lambda code: scores[code])


def known(predictions: dict[str, Any]) -> tuple[float | None, str | None]:
    """Storeys and use as the provider gave them."""
    floors = predictions.get("floors") or {}
    use = answer(predictions, "building_type")
    return (None if floors.get("abstained") else floors.get("value")), (None if use == ABSTAINED else use)


def read_answers(dataset_dir: Path, provider: str) -> Payloads:
    found = {}
    for path in sorted((dataset_dir / "attributes").rglob(f"attributes-{provider}.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        found[payload["building"]["id"]] = payload
    return found


def centers_of(dataset_dir: Path) -> dict[str, tuple[float, float]]:
    centers = {building: shape(geometry).centroid for building, geometry in dataset_footprints(dataset_dir).items()}
    return {building: (point.x, point.y) for building, point in centers.items()}


def zones(centers: Sequence[tuple[float, float]], gap_m: float = ZONE_GAP_M) -> list[int]:
    """A zone number per point; points linked by steps shorter than ``gap_m`` share it."""
    found = [-1] * len(centers)
    for start in range(len(centers)):
        if found[start] >= 0:
            continue
        found[start], pending = start, [start]
        while pending:
            current = pending.pop()
            for index, center in enumerate(centers):
                if found[index] < 0 and distance_meters(centers[current], center) < gap_m:
                    found[index] = start
                    pending.append(index)
    return found


def prompt_of(payload: dict[str, Any]) -> tuple[Any, ...]:
    """What the model was asked. ``None`` as the regions: the answer predates that record, so nobody knows."""
    run = payload.get("run") or {}
    regions = run.get("guidance_regions")
    return run.get("prompt_version"), run.get("guidance_version"), payload.get("taxonomy_version"), tuple(regions) if regions is not None else None


def prompt_problem(prompts: set[tuple[Any, ...]]) -> str | None:
    if any(prompt[-1] is None for prompt in prompts):
        return "regional_guidance_unknown"
    if any(prompt[-1] for prompt in prompts):
        return "regional_guidance_in_prompt"
    return "different_prompts" if len(prompts) > 1 else None


def labeled_buildings(dataset_dir: Path, source: str, provider: str, prior: RegionalPrior) -> tuple[list[LabeledBuilding], set[tuple[Any, ...]]]:
    """The dataset's labeled and answered buildings, and the prompts behind their answers."""
    answers, centers, items, prompts = read_answers(dataset_dir, provider), centers_of(dataset_dir), [], set()
    for building, truth in load_truth(dataset_dir, source).items():
        if building not in answers or building not in centers or not truth.get("gem_material") or not truth.get("gem_llrs"):
            continue
        predictions, (x, y) = answers[building]["predictions"], centers[building]
        prompts.add(prompt_of(answers[building]))
        items.append(LabeledBuilding(
            "", prior.shares(*known(predictions)), answer(predictions, "gem_material"), answer(predictions, "gem_llrs"),
            (truth["gem_material"], truth["gem_llrs"]), f"{math.floor(x / BLOCK_DEGREES)}:{math.floor(y / BLOCK_DEGREES)}", (x, y)))
    return items, prompts


def apart_from(labels: list[LabeledBuilding], centers: Sequence[tuple[float, float]]) -> list[LabeledBuilding]:
    """The labels far from every described building, with their zones."""
    far = [item for item in labels if item.center is None or all(distance_meters(item.center, center) >= ZONE_GAP_M for center in centers)]
    located = [item for item in far if item.center is not None]
    numbers = zones([item.center for item in located if item.center is not None])
    return [item for item in far if item.center is None] + [
        replace(item, group=f"zone-{number}", block=f"zone-{number}:{item.block}") for item, number in zip(located, numbers)]


def calibrate(labels: list[LabeledBuilding], prompts: set[tuple[Any, ...]]) -> tuple[StructureEvidence | None, Validation | None, str | None]:
    """The evidence model, how it did in the zones left out, and the reason when it must not be used."""
    if not labels:
        return None, None, "no_labels"
    if (problem := prompt_problem(prompts)) is not None:
        return None, None, problem
    if len({item.group for item in labels}) < MIN_ZONES:
        return None, None, "labels_in_one_zone"
    check = validate(labels)
    return (fit_evidence(labels), check, None) if check.adopted else (None, check, "not_shown_to_beat_the_prior")


def with_floors(attributes: BuildingAttributes, floors: float | None, provider: str) -> BuildingAttributes:
    """Adds the storeys the shares were conditioned on, credited to the provider that counted them."""
    if floors is not None:
        attributes.predictions["floors"] = NumericPrediction("floors", floors, None, provider)
    return attributes


def enrich(
    dataset_dir: Path, provider: str, prior: RegionalPrior, labels: list[LabeledBuilding], captured: str,
    label_prompts: set[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    answers, centers = read_answers(dataset_dir, provider), centers_of(dataset_dir)
    if not answers:
        raise ValueError(f"no attributes-{provider}.json under {dataset_dir / 'attributes'}")
    kept = apart_from(labels, [centers[building] for building in answers if building in centers])
    evidence, check, problem = calibrate(kept, {prompt_of(payload) for payload in answers.values()} | (label_prompts or set()))
    calibration: dict[str, Any] = {"labels": len(kept), "labels_too_close": len(labels) - len(kept), "zones": len({item.group for item in kept})}
    pairs = evidence.measured_pairs() if evidence is not None else []
    published = {"labels": calibration["labels"], "zones": calibration["zones"], "minimum_labels_per_class": MIN_LABELS_PER_CLASS,
                 "answers_assumed_independent": True}
    features, strata = [], defaultdict(list)
    for building, payload in answers.items():
        predictions = payload["predictions"]
        floors, use = known(predictions)
        write_attributes(dataset_dir, with_floors(prior_attributes(prior, building, floors, use), floors, provider))
        if evidence is None:
            # Left by an earlier run whose calibration held; it would pass for a current result.
            attributes_path(dataset_dir, building, POSTERIOR_PROVIDER).unlink(missing_ok=True)
            continue
        shares = prior.shares(floors, use)
        said = answer(predictions, "gem_material"), answer(predictions, "gem_llrs")
        likelihood = evidence.likelihoods(*said, shares)
        write_attributes(dataset_dir, with_floors(attributes_from_shares(
            building, POSTERIOR_PROVIDER, posterior(shares, likelihood), "probability", "calibrated_fusion",
            {"prior": PROVIDER, "answers": provider, "calibration": calibration, "attribution": ATTRIBUTION}), floors, provider))
        if building in centers and pairs:
            # Only structures measured on labels, so nothing here depends on GEM's list of classes.
            features.append(evidence_record(building, centers[building], evidence.likelihoods(*said, pairs), identifiers={"osm": building}, height_m=None,
                                            floors=floors, captured=captured, provider=provider, calibration=published))
        if band_of(floors) is not None:
            strata[(USES.get(use or ""), band_of(floors))].append((floors, use, likelihood))
    updates = []
    for (use_code, band), items in sorted(strata.items(), key=str):
        before = prior.shares(items[0][0], items[0][1])
        result = update_shares(before, [item[2] for item in items])
        updates.append({"iso3": prior.iso3, "region": prior.region, "settlement": prior.settlement, "use": use_code, "storey_band": band,
                        "buildings": result.buildings, "effective_buildings": round(result.effective_buildings, 1), "shares": [
                            {"material": pair[0], "llrs": pair[1], "before": round(before[pair], 4), "after": round(value, 4),
                             "standard_error_lower_bound": round(result.standard_error_lower_bound[pair], 4)}
                            for pair, value in sorted(result.shares.items(), key=lambda item: -item[1])]})
    summary = {"dataset": dataset_dir.name, "buildings": len(answers), "answers_used": evidence is not None, "answers_not_used": problem,
               "calibration": {**calibration, **({"held_out": asdict(check)} if check else {})},
               "strata": updates, "attribution": f"Prior: {ATTRIBUTION}. {OSM_ATTRIBUTION}"}
    atomic_write_json(dataset_dir / "exports" / "structure-update.json", summary)
    collection = {"type": "FeatureCollection", "attribution": OSM_ATTRIBUTION, "features": features}
    atomic_write_bytes(dataset_dir / "exports" / "structure-evidence.geojson", (json.dumps(collection) + "\n").encode("utf-8"))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine structure answers with GEM's regional prior and export the evidence for global models.")
    parser.add_argument("dataset")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--gem", type=Path, required=True, help="World/summaries/Exposure_Summary_Adm1_Taxonomy.csv of gem/global_exposure_model")
    parser.add_argument("--iso3", required=True)
    parser.add_argument("--region", help="GEM first-level region code, e.g. ES-MD (default: the whole country)")
    parser.add_argument("--settlement", choices=SETTLEMENTS, help="GEM settlement class of the dataset, where the country has it (default: all together)")
    parser.add_argument("--provider", required=True, help="file suffix of the answers, e.g. vlm_<model>")
    parser.add_argument("--calibration", action="append", default=[], metavar="DATASET:SOURCE:ISO3[:REGION[:SETTLEMENT]]", help="labeled dataset, away from this one; repeat for several cities")
    parser.add_argument("--captured", default="unknown", help="month of the captures, e.g. 2026-12")
    args = parser.parse_args()
    try:
        labels: list[LabeledBuilding] = []
        prompts: set[tuple[Any, ...]] = set()
        for item in args.calibration:
            name, source, *place = item.split(":")
            if not 1 <= len(place) <= 3:
                raise ValueError(f"{item!r} is not DATASET:SOURCE:ISO3[:REGION[:SETTLEMENT]]")
            found, asked = labeled_buildings(args.data_root / name, source, args.provider, RegionalPrior.read(args.gem, *place))
            labels, prompts = labels + found, prompts | asked
        prior = RegionalPrior.read(args.gem, args.iso3, args.region, args.settlement)
        summary = enrich(args.data_root / args.dataset, args.provider, prior, labels, args.captured, prompts)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"{type(error).__name__}: {error}")
    print(f"{summary['buildings']} buildings, {summary['calibration']['labels']} labels: "
          + ("answers beat the prior and were used" if summary["answers_used"] else f"prior only ({summary['answers_not_used']})"))


if __name__ == "__main__":
    main()
