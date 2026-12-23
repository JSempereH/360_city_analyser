"""How a region builds, as numbers: GEM's Global Exposure Model as the prior every other source must beat.

Reads ``World/summaries/Exposure_Summary_Adm1_Taxonomy.csv`` of https://github.com/gem/global_exposure_model
(CC BY-NC-SA 4.0: keep the attribution, and do not ship values derived from it in a commercial product).

The prior is *joint*: a share for every (material, lateral system) pair, given the storeys and the use. Masonry frames
barely exist, so multiplying separate material and system shares would invent them.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from .models import BuildingAttributes, CategoricalPrediction, abstain_categorical
from .taxonomy import GEM_LLRS, GEM_MATERIALS

PROVIDER = "gem-regional-prior"
SOURCE = "gem_global_exposure"
Pair = tuple[str, str]
Shares = dict[Pair, float]
FLOOR_BANDS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 15), (16, 999))
MATERIAL_ALIASES = {"C": "C99", "M": "M99", "E": "E99"}
SYSTEM_ALIASES = {"LHV": "LH"}
# Share of every prior taken from the whole country: a structure the stratum does not list stays possible, so strong
# evidence can still reveal it. Without it a zero in the census table could never be corrected.
BACKOFF = 0.02
ATTRIBUTION = "GEM Global Exposure Model, CC BY-NC-SA 4.0"
# GEM splits homes by settlement in some countries; everything else, and other countries, is under TOTAL.
SETTLEMENTS = ("RURAL", "URBAN", "CITY", "BIG_CITY")
OTHER: Pair = ("other", "other")  # hybrid, informal and unlisted types: kept as mass, never dropped
USES = {"apartments": "RES", "house": "RES", "industrial": "IND", "retail": "COM", "office": "COM", "hotel": "COM"}


def pair_of(taxonomy: str) -> Pair:
    """Library codes of a GEM string: ``CR+PC/LFM/CDL+ERH/H:2/IND`` -> ``("CR", "LFM")``."""
    material = re.split(r"[+(]", taxonomy.split("/")[0])[0]
    material = MATERIAL_ALIASES.get(material, material)
    match = re.search(r"/(L[A-Z]+)", taxonomy)
    system = SYSTEM_ALIASES.get(match.group(1), match.group(1)) if match else ""
    return (material, system) if material in GEM_MATERIALS and system in GEM_LLRS else OTHER


def storeys_of(taxonomy: str) -> float | None:
    match = re.search(r"/H(?:BET)?:(>?)(\d+)(?:[-,](\d+))?", taxonomy)
    if match is None:
        return None
    low = float(match.group(2))
    if match.group(1):
        return low + 1
    return (low + float(match.group(3))) / 2 if match.group(3) else low


def band_of(floors: float | None) -> int | None:
    if floors is None or not math.isfinite(floors) or floors < 1:
        return None
    return next((index for index, (_, high) in enumerate(FLOOR_BANDS) if floors <= high), len(FLOOR_BANDS) - 1)


def normalized(counts: Mapping[Pair, float]) -> Shares:
    total = sum(counts.values())
    return {pair: value / total for pair, value in counts.items() if value > 0} if total > 0 else {}


class RegionalPrior:
    """Building counts of one country or first-level region, by use, storey band and structure."""

    def __init__(self, rows: Iterable[Mapping[str, str]], iso3: str, region: str | None = None, settlement: str | None = None) -> None:
        if settlement is not None and settlement not in SETTLEMENTS:
            raise ValueError(f"unknown settlement {settlement!r} (one of {', '.join(SETTLEMENTS)})")
        self.iso3, self.region, self.settlement = iso3, region, settlement
        settled = False
        self.counts: dict[tuple[str, int], dict[Pair, float]] = defaultdict(lambda: defaultdict(float))
        self.country: dict[Pair, float] = defaultdict(float)
        for row in rows:
            if row["ID_0"] != iso3:
                continue
            self.country[pair_of(row["TAXONOMY"])] += float(row["BUILDINGS"] or 0)
            if region is not None and row["ID_1"] != region:
                continue
            if settlement is not None and row.get("SETTLEMENT", "TOTAL") not in (settlement, "TOTAL"):
                continue
            settled |= row.get("SETTLEMENT") == settlement
            band = band_of(storeys_of(row["TAXONOMY"]))
            if band is not None:
                self.counts[(row["OCCUPANCY"], band)][pair_of(row["TAXONOMY"])] += float(row["BUILDINGS"] or 0)
        if not self.counts:
            raise ValueError(f"no exposure for {iso3}{f'/{region}' if region else ''}")
        if settlement is not None and not settled:
            raise ValueError(f"GEM has no {settlement} buildings for {iso3}{f'/{region}' if region else ''}")

    @classmethod
    def read(cls, path: Path, iso3: str, region: str | None = None, settlement: str | None = None) -> RegionalPrior:
        with path.open(encoding="utf-8", newline="") as source:
            return cls(csv.DictReader(source), iso3, region, settlement)

    def shares(self, floors: float | None = None, use: str | None = None) -> Shares:
        """Joint shares given what is known; an empty stratum falls back to the same storeys in any use, then to all."""
        band, occupancy = band_of(floors), USES.get(use or "")
        for want_use, want_band in ((occupancy, band), (None, band), (occupancy, None), (None, None)):
            pooled: dict[Pair, float] = defaultdict(float)
            for (row_use, row_band), counts in self.counts.items():
                if (want_use is None or row_use == want_use) and (want_band is None or row_band == want_band):
                    for pair, value in counts.items():
                        pooled[pair] += value
            if sum(pooled.values()) > 0:
                local, country = normalized(pooled), normalized(self.country)
                return {pair: (1 - BACKOFF) * local.get(pair, 0.0) + BACKOFF * country.get(pair, 0.0) for pair in {*local, *country}}
        return {}


def marginal(shares: Mapping[Pair, float], axis: int) -> dict[str, float]:
    result: dict[str, float] = defaultdict(float)
    for pair, value in shares.items():
        result[pair[axis]] += value
    return {code: round(value, 6) for code, value in sorted(result.items(), key=lambda item: -item[1])}


def attributes_from_shares(building_id: str, provider: str, shares: Mapping[Pair, float], kind: str, source: str, run: dict[str, object], min_share: float = 0.5) -> BuildingAttributes:
    """Both marginals as predictions, abstaining below ``min_share``, with the joint shares kept in ``run``."""
    predictions = {}
    for axis, name in enumerate(("gem_material", "gem_llrs")):
        scores = marginal(shares, axis)
        best = max(scores, key=lambda code: scores[code]) if scores else None
        if best is None:
            predictions[name] = abstain_categorical(name, source, "no shares")
        else:
            weak = best == OTHER[0] or scores[best] < min_share
            predictions[name] = CategoricalPrediction(name, scores, kind, source, weak, f"top share {scores[best]:.2f} ({best})" if weak else None)
    joint = [{"material": pair[0], "llrs": pair[1], "share": round(value, 6)} for pair, value in sorted(shares.items(), key=lambda item: -item[1])]
    return BuildingAttributes(building_id, provider, predictions, run={**run, "joint": joint})


def prior_attributes(prior: RegionalPrior, building_id: str, floors: float | None, use: str | None) -> BuildingAttributes:
    return attributes_from_shares(building_id, PROVIDER, prior.shares(floors, use), "prior_share", SOURCE,
                                  {"iso3": prior.iso3, "region": prior.region, "settlement": prior.settlement, "floors": floors, "use": use, "attribution": ATTRIBUTION})
