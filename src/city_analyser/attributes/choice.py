"""One closed question per attribute and view: the model picks a letter and its token probabilities give the margin.

Each option gets a single letter, shuffled per view with a fixed seed so a
liking for "A" does not favor one answer. The margin is the probability of the
chosen letter minus the best other one, among the letters only. A server that
returns no token probabilities gives ``None``: the model is never asked how
sure it is. "Not visible" and answers that are no letter are abstentions.
The probability of every option is kept per view, so intervals can be computed
later without asking again.

The prompt has no place, date, region or tag, whatever the crop carries.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import string
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .fusion import DEFAULT_MIN_SHARE, fuse_categorical, fuse_numeric
from .models import BuildingAttributes
from .taxonomy import BUILDING_TYPES, SURFACE_MATERIALS, TAXONOMY_VERSION
from .vlm import Crop

# Bump when a question, its options or the way answers are read changes.
CHOICE_VERSION = 1
NOT_VISIBLE = "not visible"
# The last option holds every taller building: an answer of 16 means 16 or more.
MAX_STOREYS = 16
# Periods and the year that stands for each: the middle one, so an answer is right to about half a period.
PERIODS = {
    "before 1900": 1885, "1900 to 1919": 1910, "1920 to 1939": 1930, "1940 to 1959": 1950, "1960 to 1969": 1965, "1970 to 1979": 1975,
    "1980 to 1989": 1985, "1990 to 1999": 1995, "2000 to 2009": 2005, "2010 to 2019": 2015, "2020 or later": 2022,
}


@dataclass(frozen=True)
class Question:
    attribute: str
    text: str
    # {option as shown: value}
    options: dict[str, Any]


QUESTIONS = {question.attribute: question for question in (
    Question("floors", "How many storeys above ground does it have? Count the ground floor as one and every storey you can see above it. Do not count basements.",
             {**{str(value): float(value) for value in range(1, MAX_STOREYS)}, f"{MAX_STOREYS} or more": float(MAX_STOREYS)}),
    Question("construction_year", "When was it most likely built?", {name: float(year) for name, year in PERIODS.items()}),
    Question("building_type", "What is it mainly used for?", {name: name for name in BUILDING_TYPES}),
    Question("surface_material", "What covers most of its facade?", {name: name for name in SURFACE_MATERIALS}),
)}
PROTOCOLS = {"floors_choice": ("floors",), "choices": tuple(QUESTIONS)}
INTRODUCTION = "The questions are about the building in the middle of the photo. Some of the buildings around it may be painted gray. Judge only from what the photo shows."
CLOSING = "Answer with the letter of one option and nothing else."


def letters_for(question: Question, seed: int, view: int) -> dict[str, str]:
    """``{letter: option}`` for one view, the same on every run."""
    options = [*question.options, NOT_VISIBLE]
    random.Random(f"{seed}/{question.attribute}/{view}").shuffle(options)
    return dict(zip(string.ascii_uppercase, options))


def choice_prompt(question: Question, letters: dict[str, str]) -> str:
    return "\n".join([INTRODUCTION, question.text, *(f"{letter}: {option}" for letter, option in letters.items()), CLOSING])


def read_letter(text: str, letters: dict[str, str]) -> str | None:
    # The letter alone or followed by a mark, as in "B" or "B: 4": the "I" of "I think five" is not an answer.
    match = re.match(r"^[\s*(\"'`]*([A-Z])(?:[.:)*\"'`]|\s*$)", text or "")
    return match.group(1) if match and match.group(1) in letters else None


def letter_probabilities(tokens: dict[str, float] | None, letters: dict[str, str]) -> dict[str, float] | None:
    """Probabilities among the letters from ``{token: log-probability}``, ``None`` without them. " A" and "A" are one letter."""
    if not tokens:
        return None
    mass = dict.fromkeys(letters, 0.0)
    for token, value in tokens.items():
        if token.strip() in mass and math.isfinite(value):
            mass[token.strip()] += math.exp(value)
    total = sum(mass.values())
    return {letter: value / total for letter, value in mass.items()} if total > 0 else None


def margin(probabilities: dict[str, float] | None, letter: str) -> float | None:
    if probabilities is None:
        return None
    return round(probabilities[letter] - max(value for other, value in probabilities.items() if other != letter), 6)


def choice_fingerprint(provider: str, crops: Sequence[Crop], attributes: Sequence[str], seed: int) -> str:
    """What a result depends on. The capture context and region are left out because the prompt never has them."""
    payload = {"provider": provider, "choice_version": CHOICE_VERSION, "taxonomy_version": TAXONOMY_VERSION, "attributes": list(attributes), "seed": seed,
               "crops": [[hashlib.sha256(crop.image).hexdigest(), round(crop.weight, 6)] for crop in crops]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class ChoiceProvider:
    """Asks every question about every crop through ``client.choose(images, prompt) -> (text, {token: log-probability} | None)``."""

    def __init__(self, client: Any, name: str, attributes: Sequence[str], *, seed: int = 0, min_views: int = 1, min_share: float = DEFAULT_MIN_SHARE,
                 attempts: int = 2, retry_pause_s: float = 2.0):
        unknown = set(attributes) - set(QUESTIONS)
        if unknown or not attributes:
            raise ValueError(f"no closed question for {', '.join(sorted(unknown)) or 'nothing'}")
        self.client, self.name, self.attributes, self.seed = client, name, tuple(attributes), seed
        self.min_views, self.min_share, self.attempts, self.retry_pause_s = min_views, min_share, max(1, attempts), retry_pause_s

    def _ask(self, call: Callable[[], tuple[str, dict[str, float] | None]]) -> tuple[str, dict[str, float] | None, str | None]:
        for attempt in range(1, self.attempts + 1):
            try:
                return (*call(), None)
            except RuntimeError as error:
                if attempt == self.attempts:
                    return "", None, str(error)[:300]
                time.sleep(self.retry_pause_s)
        raise AssertionError("unreachable")

    def predict(self, building_id: str, crops: Sequence[Crop]) -> BuildingAttributes:
        evidence = [{**crop.reference, "answer": {}, "choice": {}} for crop in crops]
        predictions: dict[str, Any] = {}
        margins: dict[str, float | None] = {}
        for attribute in self.attributes:
            question, answers = QUESTIONS[attribute], []
            for index, crop in enumerate(crops):
                letters = letters_for(question, self.seed, index)
                text, tokens, error = self._ask(lambda crop=crop, letters=letters: self.client.choose([crop.image], choice_prompt(question, letters)))
                letter = read_letter(text, letters)
                option = letters[letter] if letter else None
                probabilities = letter_probabilities(tokens, letters)
                sure = margin(probabilities, letter) if letter else None
                value = question.options.get(option) if option else None
                answers.append((value, crop.weight, sure))
                evidence[index]["choice"][attribute] = {"option": option, "margin": sure, **({} if probabilities is None else {"probabilities": {letters[key]: round(value, 5) for key, value in probabilities.items()}}), **({} if letter else {"text": text[:80]}), **({"error": error} if error else {})}
                if error:
                    evidence[index]["error"] = error
                if value is not None:
                    evidence[index]["answer"][attribute] = value
            if attribute in ("floors", "construction_year"):
                predictions[attribute] = fuse_numeric(attribute, [(value, weight) for value, weight, _ in answers], self.name, min_views=self.min_views)
            else:
                predictions[attribute] = fuse_categorical(attribute, tuple(question.options), [({value: 1.0} if value else {}, weight) for value, weight, _ in answers],
                                                          self.name, min_views=self.min_views, min_share=self.min_share)
            # The building's margin: the mean over the views that answered, by weight. Unknown if any of them has none.
            told = [(sure, weight) for value, weight, sure in answers if value is not None and weight > 0]
            margins[attribute] = round(sum(sure * weight for sure, weight in told) / sum(weight for _, weight in told), 6) \
                if told and all(sure is not None for sure, _ in told) else None
        run = {"choice_version": CHOICE_VERSION, "seed": self.seed, "margins": margins, "guidance_regions": [],
               "inputs_sha256": choice_fingerprint(self.name, crops, self.attributes, self.seed)}
        return BuildingAttributes(building_id, self.name, predictions, evidence, run=run)
