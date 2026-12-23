"""What a surveyed city gives back to a global model.

Two products, neither with images or personal data:

* ``evidence_record``: one per building, with the *likelihood* of each structure (no prior inside), the measured
  height, identifiers and provenance. A global model multiplies it by its own prior.
* ``update_shares``: better regional shares. Buildings nobody photographed change too, because the mix of structures of
  their stratum (region, storeys, use) is re-estimated from the ones that were.

``update_shares`` solves ``theta`` by EM under a Dirichlet prior centered on the current shares. Averaging the
buildings' posteriors instead would count the prior once per building and never move away from it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .attributes.global_prior import Pair, Shares

SCHEMA = "structure-evidence/1"
# How many surveyed buildings the current regional shares are worth. Raise it where the census is recent and local.
PRIOR_STRENGTH = 50.0


@dataclass(frozen=True)
class ShareUpdate:
    shares: Shares
    # A lower bound: it takes the class assigned to each building as known.
    standard_error_lower_bound: Shares
    buildings: int
    effective_buildings: float


def update_shares(
    prior: Mapping[Pair, float], likelihoods: Sequence[Mapping[Pair, float]], weights: Sequence[float] | None = None,
    prior_strength: float = PRIOR_STRENGTH, design_effect: float = 2.0, iterations: int = 500,
) -> ShareUpdate:
    """Shares of a stratum given its current shares and the evidence of its surveyed buildings.

    ``weights`` are inverse inclusion probabilities (streets are not a random sample); ``design_effect`` discounts
    neighbors that repeat each other, so 200 houses of one development do not count as 200 independent ones.
    """
    if design_effect < 1 or prior_strength <= 0:
        raise ValueError("the design effect must be at least 1 and the prior strength positive")
    raw = list(weights) if weights is not None else [1.0] * len(likelihoods)
    if len(raw) != len(likelihoods) or any(value <= 0 for value in raw):
        raise ValueError("one positive weight per building is required")
    effective = sum(raw) ** 2 / sum(value**2 for value in raw) / design_effect if raw else 0.0
    scale = effective / sum(raw) if raw else 0.0
    current = dict(prior)
    counts: dict[Pair, float] = {}
    for _ in range(iterations):
        counts = {pair: prior_strength * share for pair, share in prior.items()}
        for likelihood, weight in zip(likelihoods, raw):
            joint = {pair: current[pair] * likelihood.get(pair, 1.0) for pair in current}
            total = sum(joint.values())
            if total > 0:
                for pair, value in joint.items():
                    counts[pair] += scale * weight * value / total
        mass = sum(counts.values())
        updated = {pair: value / mass for pair, value in counts.items()}
        change = max(abs(updated[pair] - current[pair]) for pair in current)
        current = updated
        if change < 1e-9:
            break
    # Dirichlet spread of the completed counts: a lower bound, since it takes the assigned classes as known.
    mass = prior_strength + effective
    errors = {pair: math.sqrt(share * (1 - share) / (mass + 1)) for pair, share in current.items()}
    return ShareUpdate(current, errors, len(likelihoods), effective)


def evidence_record(
    building_id: str, centroid: tuple[float, float], likelihood: Mapping[Pair, float], *, identifiers: Mapping[str, str],
    height_m: tuple[float, float] | None, floors: float | None, captured: str, provider: str, calibration: Mapping[str, Any],
) -> dict[str, Any]:
    """GeoJSON feature of one building. ``captured`` is a month (``2026-12``), which is enough to date the evidence."""
    return {
        "type": "Feature", "geometry": {"type": "Point", "coordinates": [round(centroid[0], 6), round(centroid[1], 6)]},
        "properties": {
            "schema": SCHEMA, "building_id": building_id, "identifiers": dict(identifiers),
            "likelihood": [{"material": pair[0], "llrs": pair[1], "value": round(value, 5)} for pair, value in sorted(likelihood.items(), key=lambda item: -item[1])],
            "height_m": round(height_m[0], 1) if height_m else None, "height_sigma_m": round(height_m[1], 1) if height_m else None,
            "floors": floors, "captured": captured, "provider": provider, "calibration": dict(calibration),
        },
    }
