"""From a model's answers to evidence: likelihoods measured on labeled buildings, then combined with the prior.

A vision-language model's vote shares are not probabilities. What can be measured is how often it *answers* ``a`` when
the building *is* ``c``. That table (the confusion matrix, one per attribute) turns an answer into a likelihood
``P(a | c)`` for every class ``c``, and Bayes' rule combines it with the regional prior:

    P(c | a, place) = P(a | c) P(c | place) / sum over classes

The likelihood is also what a survey should publish: unlike a posterior it contains no prior, so a global model can
combine it with its own without counting the same census twice.

Known limit: material and system are multiplied as if independent given the true structure. A model that derives one
answer from the other ("concrete, so an infilled frame") gives one piece of evidence that is counted twice, and the
result is overconfident by an amount not measured yet. Measuring it needs joint labels (roadmap of
docs/global-enrichment.md, phase 3); until then the held-out comparison below is the only protection.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .global_prior import Pair, Shares

ABSTAINED = "abstained"
MIN_LABELS = 100
MIN_LABELS_PER_CLASS = 10
MIN_ZONES = 2
MIN_BLOCKS = 5
BOOTSTRAP_SAMPLES = 2000


@dataclass
class ConfusionModel:
    """``P(answer | true class)`` with every row shrunk toward the overall answer frequencies.

    A class with few labels therefore gets a flat likelihood ratio: the answer moves its probability little, instead
    of being read as if it had been measured.
    """

    counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    strength: float = 10.0

    @classmethod
    def fit(cls, pairs: Iterable[tuple[str, str]], strength: float = 10.0) -> ConfusionModel:
        """``pairs`` are (true class, answer); an abstention is an answer (``ABSTAINED``), it carries information too."""
        model = cls(strength=strength)
        for true, answer in pairs:
            model.counts[true][answer] += 1
        return model

    @property
    def labels(self) -> int:
        return sum(sum(row.values()) for row in self.counts.values())

    def measured(self, code: str) -> bool:
        return sum(self.counts[code].values()) >= MIN_LABELS_PER_CLASS if code in self.counts else False

    def likelihood(self, answer: str, code: str) -> float:
        answers: Counter[str] = Counter()
        for row in self.counts.values():
            answers.update(row)
        vocabulary = len(answers) + 1
        base = (answers[answer] + 1) / (self.labels + vocabulary)
        row = self.counts.get(code, Counter())
        return (row[answer] + self.strength * base) / (sum(row.values()) + self.strength)


@dataclass
class StructureEvidence:
    material: ConfusionModel
    system: ConfusionModel
    # Structures seen among the labels. Only these can be published: any other likelihood was never measured.
    labeled_pairs: frozenset[Pair] = frozenset()

    def measured_pairs(self) -> list[Pair]:
        return sorted(pair for pair in self.labeled_pairs if self.material.measured(pair[0]) and self.system.measured(pair[1]))

    def likelihoods(self, material_answer: str, system_answer: str, pairs: Iterable[Pair]) -> dict[Pair, float]:
        """Per class pair, scaled so the largest is 1. The two answers are taken as independent given the true pair."""
        raw = {pair: self.material.likelihood(material_answer, pair[0]) * self.system.likelihood(system_answer, pair[1]) for pair in pairs}
        largest = max(raw.values(), default=0.0)
        return {pair: value / largest for pair, value in raw.items()} if largest > 0 else {}


def posterior(prior: Mapping[Pair, float], likelihood: Mapping[Pair, float]) -> Shares:
    raw = {pair: share * likelihood.get(pair, 1.0) for pair, share in prior.items()}
    total = sum(raw.values())
    return {pair: value / total for pair, value in raw.items()} if total > 0 else dict(prior)


def log_loss(cases: Sequence[tuple[Mapping[Pair, float], Pair]]) -> float:
    """Mean negative log probability of the true class (a class given no mass costs as if it had 0.1 %)."""
    return sum(-math.log(max(shares.get(true, 0.0), 1e-3)) for shares, true in cases) / len(cases)


@dataclass(frozen=True)
class Validation:
    buildings: int
    prior_log_loss: float
    posterior_log_loss: float
    prior_top1: float
    posterior_top1: float
    zones: int
    blocks: int
    # Lower end of the 95 % bootstrap interval, over blocks of neighbors, of how much the log loss drops.
    gain_lower_bound: float

    @property
    def adopted(self) -> bool:
        return self.buildings >= MIN_LABELS and self.blocks >= MIN_BLOCKS and self.gain_lower_bound > 0


@dataclass(frozen=True)
class LabeledBuilding:
    group: str  # the zone held out together: neighbors share architects, streets and pose errors
    prior: Shares
    material_answer: str
    system_answer: str
    true: Pair
    block: str = ""  # neighbors resampled together inside a zone; the zone itself when empty
    center: tuple[float, float] | None = None  # longitude, latitude


def fit_evidence(buildings: Iterable[LabeledBuilding]) -> StructureEvidence:
    items = list(buildings)
    return StructureEvidence(ConfusionModel.fit((item.true[0], item.material_answer) for item in items),
                             ConfusionModel.fit((item.true[1], item.system_answer) for item in items),
                             frozenset(item.true for item in items))


def gain_lower_bound(gains: Mapping[str, Sequence[float]], samples: int = BOOTSTRAP_SAMPLES) -> float:
    """2.5th percentile of the mean gain when whole blocks are resampled (fixed seed: the same labels, the same answer)."""
    totals = np.array([sum(values) for _, values in sorted(gains.items())])
    sizes = np.array([len(values) for _, values in sorted(gains.items())])
    chosen = np.random.default_rng(0).integers(0, len(totals), (samples, len(totals)))
    return float(np.quantile(totals[chosen].sum(axis=1) / sizes[chosen].sum(axis=1), 0.025))


def validate(buildings: Sequence[LabeledBuilding]) -> Validation:
    """Leave-one-zone-out: does the evidence beat the prior where the model was not calibrated?"""
    if len({item.group for item in buildings}) < MIN_ZONES:
        raise ValueError(f"validation needs labeled buildings in at least {MIN_ZONES} separate zones")
    before, after = [], []
    gains: dict[str, list[float]] = defaultdict(list)
    for group in sorted({item.group for item in buildings}):
        evidence = fit_evidence(item for item in buildings if item.group != group)
        for item in buildings:
            if item.group == group:
                before.append((item.prior, item.true))
                after.append((posterior(item.prior, evidence.likelihoods(item.material_answer, item.system_answer, item.prior)), item.true))
                gains[item.block or group].append(log_loss(before[-1:]) - log_loss(after[-1:]))

    def top1(cases: Sequence[tuple[Mapping[Pair, float], Pair]]) -> float:
        return sum(max(shares, key=lambda pair: shares[pair]) == true for shares, true in cases) / len(cases)

    return Validation(len(before), log_loss(before), log_loss(after), top1(before), top1(after),
                      len({item.group for item in buildings}), len(gains), gain_lower_bound(gains))
