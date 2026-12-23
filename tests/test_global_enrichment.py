"""Regional prior, calibration, satellite heights and what goes back to a global model (simulated answers, not real ones)."""

import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from shapely.geometry import box

from city_analyser import enrich as enrich_module
from city_analyser.attributes.card import building_card
from city_analyser.attributes.calibration import (
    ABSTAINED,
    LabeledBuilding,
    fit_evidence,
    posterior,
    validate,
)
from city_analyser.attributes.global_prior import (
    OTHER,
    RegionalPrior,
    band_of,
    pair_of,
    prior_attributes,
    storeys_of,
)
from city_analyser.attributes.models import BuildingAttributes, CategoricalPrediction
from city_analyser.global_contribution import evidence_record, update_shares
from city_analyser.satellite_heights import combine, transfer_heights

ROWS = [
    {"ID_0": "ESP", "ID_1": "ES-MD", "OCCUPANCY": "RES", "TAXONOMY": "MUR+CL/LWAL/CDN+ERN/H:5/RES", "BUILDINGS": "600"},
    {"ID_0": "ESP", "ID_1": "ES-MD", "OCCUPANCY": "RES", "TAXONOMY": "CR/LFINF(MUR)/CDL+ERL/H:5/RES", "BUILDINGS": "400"},
    {"ID_0": "ESP", "ID_1": "ES-MD", "OCCUPANCY": "RES", "TAXONOMY": "HYB(W;M)/LWAL/H:1/RES", "BUILDINGS": "50"},
    {"ID_0": "ESP", "ID_1": "ES-AN", "OCCUPANCY": "IND", "TAXONOMY": "S/LFM/CDL+ERM/H:1/IND", "BUILDINGS": "100"},
    {"ID_0": "FRA", "ID_1": "FR-X", "OCCUPANCY": "RES", "TAXONOMY": "W/LWAL/H:5/RES", "BUILDINGS": "9999"},
]
WALLS, FRAME = ("MUR", "LWAL"), ("CR", "LFINF")


class PriorTests(unittest.TestCase):
    def test_gem_strings(self):
        self.assertEqual(pair_of("CR+PC/LFM/CDL+ERH/H:2/IND"), ("CR", "LFM"))
        self.assertEqual(pair_of("CR/LFINF(MUR+CL)/CDL+ERM/H:3/COM"), FRAME)
        self.assertEqual(pair_of("HYB(W;M)/LWAL/H:1/RES"), OTHER)
        self.assertEqual((storeys_of("CR/LFM/H:>7/COM"), storeys_of("CR/LFM/HBET:4-6"), storeys_of("CR/LFM")), (8.0, 5.0, None))
        self.assertEqual((band_of(5), band_of(None), band_of(80)), (3, None, 6))

    def test_shares_use_the_region_and_keep_rare_national_types_possible(self):
        shares = RegionalPrior(ROWS, "ESP", "ES-MD").shares(5, "apartments")
        self.assertAlmostEqual(sum(shares.values()), 1)
        self.assertGreater(shares[WALLS], shares[FRAME])
        self.assertTrue(0 < shares[("S", "LFM")] < 0.01)
        self.assertNotIn(("W", "LWAL"), shares)

    def test_the_settlement_selects_its_homes_and_keeps_what_gem_does_not_split(self):
        rows = [{**ROWS[0], "SETTLEMENT": "RURAL"}, {**ROWS[1], "SETTLEMENT": "BIG_CITY"},
                {**ROWS[1], "OCCUPANCY": "COM", "TAXONOMY": "S/LFM/H:5/COM", "SETTLEMENT": "TOTAL"}]
        prior = RegionalPrior(rows, "ESP", "ES-MD", "BIG_CITY")
        self.assertGreater(prior.shares(5, "apartments")[FRAME], 0.95)
        self.assertGreater(prior.shares(5, "office")[("S", "LFM")], 0.95)
        with self.assertRaises(ValueError):
            RegionalPrior(rows, "ESP", "ES-MD", "CITY")

    def test_the_regional_statistic_never_fills_the_card(self):
        def said(provider, material, system, kind):
            return BuildingAttributes("way/1", provider, {
                name: CategoricalPrediction(name, {code: 1.0}, kind, provider) if code else CategoricalPrediction(name, {}, kind, provider, True, "views disagree")
                for name, code in (("gem_material", material), ("gem_llrs", system))})

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            enrich_module.write_attributes(root, said("vlm:x", "CR", None, "vote_share"))
            enrich_module.write_attributes(root, said("gem-regional-prior", "MUR", "LWAL", "prior_share"))
            enrich_module.write_attributes(root, said("gem-prior-calibrated", "MUR", "LWAL", "probability"))
            card = building_card(root, "city", "way/1")
        self.assertEqual((card["gem"]["string"], card["providers"]), ("CR/L99/H99", ["vlm:x"]))
        self.assertTrue(card["attributes"]["gem_llrs"]["abstained"])

    def test_a_weak_prior_abstains_but_keeps_its_shares(self):
        result = prior_attributes(RegionalPrior(ROWS, "ESP", "ES-MD"), "way/1", 5, None)
        self.assertFalse(result.predictions["gem_material"].abstained)
        self.assertEqual(result.predictions["gem_material"].kind, "prior_share")
        self.assertTrue(prior_attributes(RegionalPrior(ROWS, "ESP", "ES-MD"), "way/1", 1, "house").predictions["gem_material"].abstained)
        with self.assertRaises(ValueError):
            RegionalPrior(ROWS, "ITA")


def labeled(count, accuracy, seed=0, areas=5, share=0.6):
    rng = random.Random(seed)
    prior, items = {WALLS: share, FRAME: 1 - share}, []
    for index in range(count):
        true = WALLS if rng.random() < share else FRAME
        said = true if rng.random() < accuracy else (FRAME if true == WALLS else WALLS)
        items.append(LabeledBuilding(f"area-{index % areas}", prior, said[0], said[1] if rng.random() < 0.7 else ABSTAINED, true))
    return items


class CalibrationTests(unittest.TestCase):
    def test_useful_answers_are_adopted_and_noise_is_not(self):
        useful, noise = validate(labeled(400, 0.85)), validate(labeled(400, 0.5))
        self.assertTrue(useful.adopted)
        self.assertGreater(useful.posterior_top1, useful.prior_top1 + 0.1)
        self.assertFalse(noise.adopted)
        self.assertGreater(noise.posterior_log_loss, useful.posterior_log_loss + 0.1)
        self.assertLess(abs(noise.posterior_log_loss - noise.prior_log_loss), 0.05)

    def test_answers_that_carry_nothing_are_adopted_about_as_often_as_the_interval_says(self):
        self.assertLessEqual(sum(validate(labeled(300, 0.5, seed=seed, areas=8)).adopted for seed in range(20)), 1)

    def test_a_class_without_labels_keeps_its_prior(self):
        evidence = fit_evidence(labeled(300, 0.9))
        prior = {WALLS: 0.5, FRAME: 0.4, ("W", "LPB"): 0.1}
        after = posterior(prior, evidence.likelihoods("CR", ABSTAINED, prior))
        self.assertFalse(evidence.material.measured("W"))
        self.assertGreater(after[FRAME], after[WALLS])
        self.assertTrue(0.05 < after[("W", "LPB")] < 0.3, after)

    def test_validation_needs_two_zones(self):
        with self.assertRaises(ValueError):
            validate(labeled(50, 0.9, areas=1))


class ContributionTests(unittest.TestCase):
    def survey(self, true_share, count, seed=0):
        evidence, rng = fit_evidence(labeled(600, 0.85, seed=9)), random.Random(seed)
        likelihoods = []
        for _ in range(count):
            true = WALLS if rng.random() < true_share else FRAME
            said = true if rng.random() < 0.85 else (FRAME if true == WALLS else WALLS)
            likelihoods.append(evidence.likelihoods(said[0], said[1] if rng.random() < 0.7 else ABSTAINED, (WALLS, FRAME)))
        return likelihoods

    def test_survey_moves_a_wrong_prior_further_than_averaging_posteriors(self):
        prior, likelihoods = {WALLS: 0.8, FRAME: 0.2}, self.survey(0.3, 800)
        update = update_shares(prior, likelihoods)
        averaged = float(np.mean([posterior(prior, item)[WALLS] for item in likelihoods]))
        self.assertLess(abs(update.shares[WALLS] - 0.3), 0.15)
        self.assertLess(abs(update.shares[WALLS] - 0.3), abs(averaged - 0.3))
        self.assertAlmostEqual(sum(update.shares.values()), 1)

    def test_only_structures_seen_in_the_labels_can_be_published(self):
        evidence = fit_evidence([*labeled(300, 0.9), LabeledBuilding("a", {}, "W", "LWAL", ("W", "LWAL"))])
        self.assertEqual(evidence.measured_pairs(), sorted([WALLS, FRAME]))

    def test_no_survey_changes_nothing_and_no_evidence_changes_nothing(self):
        prior = {WALLS: 0.8, FRAME: 0.2}
        self.assertEqual(update_shares(prior, []).shares, prior)
        self.assertAlmostEqual(update_shares(prior, [{WALLS: 1.0, FRAME: 1.0}] * 100).shares[WALLS], 0.8)

    def test_record_holds_evidence_and_no_images(self):
        item = evidence_record("way/1", (-3.7, 40.4), {WALLS: 1.0, FRAME: 0.2}, identifiers={"osm": "way/1"}, height_m=(17.24, 1.1),
                               floors=5, captured="2026-12", provider="vlm:x", calibration={"labels": 600})
        self.assertEqual(item["properties"]["likelihood"][0], {"material": "MUR", "llrs": "LWAL", "value": 1.0})
        self.assertFalse(any("image" in key for key in item["properties"]))


LEVEL_PROMPT = {"prompt_version": 4, "guidance_version": 1, "guidance_regions": []}


class EnrichTests(unittest.TestCase):
    def run_enrich(self, root, labels, run=LEVEL_PROMPT):
        for index, (material, system) in enumerate([("CR", "LFINF")] * 30 + [("MUR", "LWAL")] * 10, start=1):
            target = root / "attributes" / "way" / str(index)
            target.mkdir(parents=True, exist_ok=True)
            categorical = {name: {"scores": {code: 1.0}, "abstained": False} for name, code in (("gem_material", material), ("gem_llrs", system), ("building_type", "apartments"))}
            (target / "attributes-vlm_x.json").write_text(json.dumps({"building": {"id": f"way/{index}"}, "run": run, "predictions": {**categorical, "floors": {"value": 5, "abstained": False}}}))
        square = {"type": "Polygon", "coordinates": [[[0, 0], [0.001, 0], [0.001, 0.001], [0, 0]]]}
        with mock.patch.object(enrich_module, "dataset_footprints", return_value={f"way/{index}": square for index in range(1, 41)}):
            summary = enrich_module.enrich(root, "vlm_x", RegionalPrior(ROWS, "ESP", "ES-MD"), labels, "2026-12")
        evidence = json.loads((root / "exports" / "structure-evidence.geojson").read_text())
        return summary, evidence, sorted(path.name for path in (root / "attributes" / "way" / "1").iterdir())

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "city"

    def test_uncalibrated_answers_are_not_used_or_offered(self):
        summary, evidence, files = self.run_enrich(self.root, [])
        self.assertEqual((summary["answers_used"], summary["answers_not_used"]), (False, "no_labels"))
        self.assertEqual((evidence["features"], summary["strata"]), ([], []))
        self.assertEqual(files, ["attributes-gem-regional-prior.json", "attributes-vlm_x.json"])

    def test_calibrated_answers_move_buildings_and_region(self):
        summary, evidence, files = self.run_enrich(self.root, labeled(400, 0.85))
        self.assertTrue(summary["answers_used"])
        self.assertEqual(len(evidence["features"]), 40)
        self.assertIn("attributes-gem-prior-calibrated.json", files)
        frames = next(item for item in summary["strata"][0]["shares"] if item["material"] == "CR")
        self.assertGreater(frames["after"], frames["before"])
        # The published evidence names only what the labels measured, and carries no GEM value or licence.
        self.assertEqual({(item["material"], item["llrs"]) for item in evidence["features"][0]["properties"]["likelihood"]}, {WALLS, FRAME})
        self.assertNotIn("GEM", json.dumps(evidence))

    def test_a_failed_calibration_removes_the_earlier_result(self):
        self.run_enrich(self.root, labeled(400, 0.85))
        summary, _, files = self.run_enrich(self.root, labeled(400, 0.5))
        self.assertEqual(summary["answers_not_used"], "not_shown_to_beat_the_prior")
        self.assertNotIn("attributes-gem-prior-calibrated.json", files)

    def test_a_prompt_with_the_regions_history_is_not_multiplied_by_the_regions_prior(self):
        for regions, reason in ((["es"], "regional_guidance_in_prompt"), (None, "regional_guidance_unknown")):
            run = {**LEVEL_PROMPT, "guidance_regions": regions}
            self.assertEqual(self.run_enrich(self.root, labeled(400, 0.85), run)[0]["answers_not_used"], reason)

    def test_labels_near_the_described_buildings_are_dropped_and_zones_are_whole(self):
        labels = [replace(item, center=((0.0006, 0.0006) if index % 2 else (1 + index % 40 * 0.0005, 1.0))) for index, item in enumerate(labeled(400, 0.85))]
        summary, _, _ = self.run_enrich(self.root, labels)
        self.assertEqual((summary["calibration"]["labels"], summary["calibration"]["labels_too_close"]), (200, 200))
        self.assertEqual(summary["answers_not_used"], "labels_in_one_zone")
        self.assertEqual(enrich_module.zones([(0, 0), (0.001, 0), (0.002, 0), (0.01, 0)]), [0, 0, 0, 3])


class SatelliteTests(unittest.TestCase):
    def test_heights_follow_overlap_and_thin_overlaps_are_ignored(self):
        found = transfer_heights({"a": box(0, 0, 10, 10), "b": box(20, 0, 30, 10)}, [box(0, 0, 5, 10), box(5, 0, 21, 10)], [10, 20])
        self.assertEqual(found, {"a": (15.0, 1.0)})

    def test_disagreement_widens_the_error_and_asks_for_review(self):
        near, far = combine((10, 3), (12, 2)), combine((10, 3), (40, 2))
        self.assertFalse(near["review"])
        self.assertTrue(far["review"])
        self.assertGreater(far["sigma_m"], near["sigma_m"] * 3)
        self.assertIsNone(combine(None, None))


if __name__ == "__main__":
    unittest.main()
