"""Scores with intervals that respect the street layout.

Buildings of one block look alike and share photos, so they are not separate
samples: every interval comes from resampling whole blocks. Two runs are
compared on the buildings both answered, resampled together.

Pure functions on plain values, no files.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# Fewer blocks than this say little about other blocks, and fewer buildings than this say nothing about a group.
MIN_BLOCKS = 10
MIN_GROUP = 10
# The closed question ends at "16 or more", so both sides are cut there.
MAX_STOREYS = 16.0
# (errors up to this are "near", its name). Storeys also report exact answers.
NEAR = {"floors": 1.0, "height_m": 3.0, "construction_year": 10.0}


def _weights(blocks: Sequence[str], resamples: int, seed: int) -> tuple[Any, Any]:
    """Resampled block counts (resamples x blocks) and the block number of every item. The same seed repeats the draw."""
    names = sorted(set(blocks))
    position = {name: index for index, name in enumerate(names)}
    draws = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=resamples)
    return draws, np.array([position[block] for block in blocks])


def mean_interval(values: Sequence[float], blocks: Sequence[str], resamples: int, seed: int) -> dict[str, Any]:
    """Mean and 95 % interval over resampled blocks."""
    if not values:
        return {"value": None, "low": None, "high": None}
    data = np.asarray(values, dtype=float)
    result = {"value": round(float(data.mean()), 4), "low": None, "high": None}
    count = len(set(blocks))
    if count < 2:
        return result
    draws, member = _weights(blocks, resamples, seed)
    sums, sizes = np.bincount(member, data, minlength=count), np.bincount(member, minlength=count)
    low, high = np.percentile(draws @ sums / (draws @ sizes), [2.5, 97.5])
    return {**result, "low": round(float(low), 4), "high": round(float(high), 4)}


def auroc(margins: Sequence[float], right: Sequence[bool]) -> float | None:
    """How often a right answer has a larger margin than a wrong one (ties count half); ``None`` when all are right or all wrong."""
    good, bad = [m for m, ok in zip(margins, right) if ok], [m for m, ok in zip(margins, right) if not ok]
    if not good or not bad:
        return None
    wins = sum((one > other) + 0.5 * (one == other) for one in good for other in bad)
    return round(wins / (len(good) * len(bad)), 4)


def risk_coverage(margins: Sequence[float], right: Sequence[bool], total: int) -> list[dict[str, float]]:
    """Accuracy when only the answers with the largest margins are kept. ``total`` includes the buildings without an answer."""
    order = sorted(range(len(margins)), key=lambda index: -margins[index])
    curve = []
    for share in (0.25, 0.5, 0.75, 1.0):
        kept = order[: max(1, round(len(order) * share))]
        if kept:
            curve.append({"coverage": round(len(kept) / total, 4), "accuracy": round(sum(right[index] for index in kept) / len(kept), 4), "margin": round(margins[kept[-1]], 4)})
    return curve


def errors(attribute: str, truth: Mapping[str, Any], answers: Mapping[str, Any]) -> dict[str, float]:
    """``{building: answer - truth}`` of a numeric attribute, for the buildings with both."""
    limit = MAX_STOREYS if attribute == "floors" else math.inf
    return {building: min(float(answers[building]), limit) - min(float(value), limit) for building, value in truth.items() if answers.get(building) is not None}


def right_answers(attribute: str, truth: Mapping[str, Any], answers: Mapping[str, Any], numeric: bool) -> dict[str, bool]:
    """Exact storeys, the right class, or a year or height near enough."""
    if not numeric:
        return {building: answers[building] == value for building, value in truth.items() if answers.get(building) is not None}
    allowed = 0.0 if attribute == "floors" else NEAR[attribute]
    # Storeys of the measurement are estimates with decimals: the nearest whole number is its answer.
    whole = {building: round(float(value)) if attribute == "floors" and value is not None else value for building, value in answers.items()}
    return {building: abs(error) <= allowed for building, error in errors(attribute, truth, whole).items()}


def score(attribute: str, truth: Mapping[str, Any], answers: Mapping[str, Any], blocks: Mapping[str, str], *, numeric: bool,
          margins: Mapping[str, float | None] | None = None, resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Everything reported about one source of answers against one reference."""
    def interval(values: Mapping[str, float]) -> dict[str, Any]:
        return mean_interval([float(value) for value in values.values()], [blocks[building] for building in values], resamples, seed)

    right = right_answers(attribute, truth, answers, numeric)
    answered = [building for building in truth if building in right]
    result: dict[str, Any] = {
        "n": len(truth), "answered": len(answered), "blocks": len({blocks[building] for building in answered}),
        "coverage": round(len(answered) / len(truth), 4) if truth else 0.0,
        "right": interval(right),
        # An abstention counted as a wrong answer.
        "right_of_all": interval({building: right.get(building, False) for building in truth}),
    }
    result["reliable"] = result["blocks"] >= MIN_BLOCKS
    if not answered:
        return result
    if numeric:
        gaps = errors(attribute, truth, answers)
        result["near"] = interval({building: abs(gap) <= NEAR[attribute] for building, gap in gaps.items()})
        result["mean_absolute_error"] = interval({building: abs(gap) for building, gap in gaps.items()})
        result["median_absolute_error"] = round(statistics.median(abs(gap) for gap in gaps.values()), 3)
        result["bias"] = interval(gaps)
        if attribute == "floors":
            result["cut_at_16"] = sum(float(truth[building]) > MAX_STOREYS for building in answered)
    else:
        classes = sorted({truth[building] for building in answered})
        recalls = [statistics.mean(right[building] for building in answered if truth[building] == name) for name in classes]
        result["balanced"] = round(statistics.mean(recalls), 4)
        result["confusion"] = {f"{one} -> {other}": count for (one, other), count in sorted(Counter((truth[b], answers[b]) for b in answered).items())}
    told = [building for building in answered if (margins or {}).get(building) is not None]
    if told:
        values, hits = [float(margins[building]) for building in told], [right[building] for building in told]  # type: ignore[index,arg-type]
        result["margin"] = {"n": len(told), "auroc": auroc(values, hits), "risk_coverage": risk_coverage(values, hits, len(truth))}
    return result


def paired(attribute: str, truth: Mapping[str, Any], first: Mapping[str, Any], second: Mapping[str, Any], blocks: Mapping[str, str], *, numeric: bool,
           resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """First minus second on the buildings both answered: right answers, and absolute error for numbers."""
    one, other = right_answers(attribute, truth, first, numeric), right_answers(attribute, truth, second, numeric)
    shared = [building for building in truth if building in one and building in other]
    where = [blocks[building] for building in shared]
    result = {"n": len(shared), "blocks": len(set(where)), "reliable": len(set(where)) >= MIN_BLOCKS,
              "right": mean_interval([float(one[b]) - float(other[b]) for b in shared], where, resamples, seed)}
    if numeric:
        a, b = errors(attribute, truth, first), errors(attribute, truth, second)
        result["absolute_error"] = mean_interval([abs(a[building]) - abs(b[building]) for building in shared], where, resamples, seed)
    return result


def groups(attribute: str, truth: Mapping[str, Any], answers: Mapping[str, Any], membership: Mapping[str, str], *, numeric: bool) -> dict[str, dict[str, Any]]:
    """The main figures per group of buildings; a group under ``MIN_GROUP`` answers only says how many it has."""
    right = right_answers(attribute, truth, answers, numeric)
    gaps = errors(attribute, truth, answers) if numeric else {}
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(set(membership.values())):
        inside = [building for building in truth if membership.get(building) == name]
        done = [building for building in inside if building in right]
        out[name] = {"n": len(inside), "answered": len(done)}
        if len(done) < MIN_GROUP:
            continue
        out[name]["right"] = round(statistics.mean(right[building] for building in done), 4)
        if numeric:
            out[name]["mean_absolute_error"] = round(statistics.mean(abs(gaps[building]) for building in done), 3)
            out[name]["bias"] = round(statistics.mean(gaps[building] for building in done), 3)
    return out


def constant_baseline(truth: Mapping[str, Any], development: set[str], numeric: bool) -> Any:
    """The answer that needs no photo: the median or most common value of the development blocks."""
    known = [truth[building] for building in sorted(truth) if building in development]
    if not known:
        return None
    return float(statistics.median(float(value) for value in known)) if numeric else Counter(known).most_common(1)[0][0]


def nearby_baseline(truth: Mapping[str, Any], places: Mapping[str, tuple[float, float]], blocks: Mapping[str, str], numeric: bool, *,
                    neighbors: int = 5, min_distance_m: float = 50.0) -> dict[str, Any]:
    """What the nearest buildings of other blocks, at least ``min_distance_m`` away, would suggest.

    It reads the reference, so it is a yardstick for the runs and never a prediction. ``places`` are in meters.
    """
    out: dict[str, Any] = {}
    for building in truth:
        x, y = places[building]
        ranked = sorted((math.hypot(places[other][0] - x, places[other][1] - y), other) for other in truth if blocks[other] != blocks[building])
        near = [truth[other] for distance, other in ranked if distance >= min_distance_m][:neighbors]
        if near:
            out[building] = float(statistics.median(float(value) for value in near)) if numeric else Counter(near).most_common(1)[0][0]
    return out
