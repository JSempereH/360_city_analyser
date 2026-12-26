"""What a scored run may see: the photo, and nothing about the place, the tags or the references."""

import io
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from city_analyser.attributes.choice import (
    NOT_VISIBLE,
    QUESTIONS,
    ChoiceProvider,
    choice_prompt,
    letter_probabilities,
    letters_for,
    margin,
    read_letter,
)
from city_analyser.attributes.vlm import Crop, OpenAICompatibleClient
from city_analyser.building_analysis import analysis_configuration
from city_analyser.building_inspection.crops import (
    TALL_SIZE,
    crops_directory,
    export_building_crops,
    render_tall,
)
from city_analyser.experiments.config import load_config
from city_analyser.experiments.runner import donors, experiment_dir, run_experiment
from city_analyser.osm_footprints import HEIGHT_TAGS, nearby_buildings, without_heights

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "e2e"))
import fixture  # noqa: E402
from choice_server import ChoiceServer  # noqa: E402


def jpeg(size=(40, 40)):
    output = io.BytesIO()
    Image.new("RGB", size, (200, 10, 10)).save(output, format="JPEG")
    return output.getvalue()


class Scripted:
    """Answers with the letters of the given options, with token probabilities when told."""

    def __init__(self, options, tokens=None):
        self.options, self.tokens, self.prompts = list(options), tokens, []

    def choose(self, images, prompt):
        self.prompts.append(prompt)
        letters = dict(re.findall(r"^([A-Z]): (.+)$", prompt, re.M))
        option = self.options[(len(self.prompts) - 1) % len(self.options)]
        letter = next((key for key, value in letters.items() if value == option), option)
        other = next(key for key in letters if key != letter)
        return letter, {letter: math.log(0.6), f" {letter}": math.log(0.1), other: math.log(0.2), "The": math.log(0.1)} if self.tokens else None


class ChoiceTests(unittest.TestCase):
    def test_the_margin_is_computed_among_the_letters_only(self):
        letters = {"A": "3", "B": "4", "C": NOT_VISIBLE}
        found = letter_probabilities({"A": math.log(0.5), " A": math.log(0.1), "B": math.log(0.2), "Sure": math.log(0.2)}, letters)
        self.assertAlmostEqual(found["A"], 0.75)
        self.assertEqual((margin(found, "A"), margin(found, "B")), (0.5, -0.5))
        self.assertIsNone(letter_probabilities(None, letters))
        self.assertIsNone(letter_probabilities({"Sure": -0.1}, letters))
        self.assertIsNone(margin(None, "A"))

    def test_only_a_letter_on_offer_is_an_answer(self):
        letters = {"A": "3", "B": "4"}
        self.assertEqual([read_letter(text, letters) for text in ("A", " B.", "(A)", "**B**", "A: 3", "A) 3", "About 4", "A think", "C", "", "4")], ["A", "B", "A", "B", "A", "A", None, None, None, None, None])

    def test_letters_are_shuffled_per_view_and_repeat(self):
        question = QUESTIONS["floors"]
        first = letters_for(question, 0, 0)
        self.assertEqual(first, letters_for(question, 0, 0))
        self.assertNotEqual(first, letters_for(question, 0, 1))
        self.assertNotEqual(first, letters_for(question, 1, 0))
        self.assertEqual(set(first.values()), {*question.options, NOT_VISIBLE})
        self.assertEqual(len(first), 17)

    def test_views_are_joined_by_a_weighted_median_and_keep_their_answers(self):
        client = Scripted(["5", "7", NOT_VISIBLE], tokens=True)
        crops = [Crop(b"a", 2.0, {"image_id": "1"}), Crop(b"b", 1.0, {"image_id": "2"}), Crop(b"c", 9.0, {"image_id": "3"})]
        result = ChoiceProvider(client, "vlm:x", ("floors",)).predict("way/1", crops).to_dict()
        self.assertEqual((result["predictions"]["floors"]["value"], result["predictions"]["floors"]["abstained"]), (5.0, False))
        self.assertEqual([view["choice"]["floors"]["option"] for view in result["evidence"]], ["5", "7", NOT_VISIBLE])
        # Every option keeps its probability, so intervals need no second run.
        kept = result["evidence"][0]["choice"]["floors"]["probabilities"]
        self.assertEqual(set(kept), {*QUESTIONS["floors"].options, NOT_VISIBLE})
        self.assertAlmostEqual(kept["5"], 0.7 / 0.9, places=4)
        # 0.7 against 0.2 of the 0.9 that fell on letters.
        self.assertAlmostEqual(result["run"]["margins"]["floors"], 0.5 / 0.9, places=5)

    def test_without_token_probabilities_the_margin_is_unknown(self):
        result = ChoiceProvider(Scripted(["5"]), "vlm:x", ("floors",)).predict("way/1", [Crop(b"a", 1.0, {"image_id": "1"})]).to_dict()
        self.assertNotIn("probabilities", result["evidence"][0]["choice"]["floors"])
        self.assertIsNone(result["run"]["margins"]["floors"])
        self.assertEqual(result["predictions"]["floors"]["value"], 5.0)

    def test_not_visible_and_unreadable_answers_abstain(self):
        for reply in (NOT_VISIBLE, "I think five"):
            result = ChoiceProvider(Scripted([reply], tokens=True), "vlm:x", ("floors", "surface_material")).predict("way/1", [Crop(b"a", 1.0, {"image_id": "1"})]).to_dict()
            self.assertTrue(all(prediction["abstained"] for prediction in result["predictions"].values()), reply)

    def test_the_prompt_has_nothing_about_the_place_whatever_the_crop_carries(self):
        client = Scripted(["5"])
        crop = Crop(b"a", 1.0, {"image_id": "1", "building": "way/77"}, "photo taken in Spain at latitude 40.4168, longitude -3.7038 in 2024-10", "es")
        ChoiceProvider(client, "vlm:x", tuple(QUESTIONS)).predict("way/77", [crop])
        self.assertEqual(client.prompts, [choice_prompt(question, letters_for(question, 0, 0)) for question in QUESTIONS.values()])
        for prompt in client.prompts:
            self.assertNotRegex(prompt, r"Spain|latitude|longitude|40\.41|2024-10|way/|77|OpenStreetMap|cadastre|register")

    def test_the_server_client_reads_the_first_token_and_survives_one_without_probabilities(self):
        for supported in (True, False):
            server = ChoiceServer({"floors": "7"}, logprobs=supported)
            self.addCleanup(server.close)
            client = OpenAICompatibleClient(server.url, "fake")
            result = ChoiceProvider(client, "vlm:fake", ("floors",)).predict("way/1", [Crop(jpeg(), 1.0, {"image_id": "1"})]).to_dict()
            self.assertEqual(result["predictions"]["floors"]["value"], 7.0)
            self.assertEqual(result["run"]["margins"]["floors"] is not None, supported)


class TallCropTests(unittest.TestCase):
    def scene(self):
        panorama = np.full((900, 1800, 3), 200, np.uint8)
        ids = np.zeros((450, 900), np.uint16)
        ids[150:240, 430:470] = 1  # 30 degrees up to 6 down, 16 degrees wide, straight ahead
        ids[150:240, 470:520] = 2  # touches the target on the right
        return panorama, ids

    def test_size_masking_margin_and_what_is_inside(self):
        panorama, ids = self.scene()
        content, seen = render_tall(panorama, ids, 0.0, 1, True)
        tile = np.asarray(Image.open(io.BytesIO(content)))
        self.assertEqual(tile.shape, (TALL_SIZE[1], TALL_SIZE[0], 3))
        self.assertEqual((seen["roof_line_inside"], seen["base_inside"], seen["sides_inside"]), (True, True, True))
        row = 500  # 15 degrees up
        gray = np.flatnonzero(np.abs(tile[row, :, 0].astype(int) - 127) < 12)
        # The target ends 8 degrees right of the center; the neighbor is gray only from 3 degrees farther on.
        self.assertAlmostEqual((gray[0] / TALL_SIZE[0] - 0.5) * 90, 11.0, delta=0.5)
        self.assertEqual(render_tall(panorama, ids, 0.0, 1, True)[0], content)

    def test_a_roof_above_the_window_is_reported(self):
        panorama, ids = self.scene()
        ids[0:240, 430:470] = 1  # up to the zenith
        self.assertFalse(render_tall(panorama, ids, 0.0, 1, True)[1]["roof_line_inside"])


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ, fixture.create_workspace(self.root))
        environment.start()
        self.addCleanup(environment.stop)
        self.dataset_dir = self.root / "data" / fixture.DATASET
        (self.dataset_dir / "groundtruth").mkdir()
        (self.dataset_dir / "groundtruth" / "helsinki.json").write_text(json.dumps({"buildings": {
            "way/101": {"floors": 13, "construction_year": 1987, "surface_material": "brick"}, "way/103": {"floors": 11, "construction_year": 1993}}}))

    def config(self, runs):
        path = self.root / "photo.toml"
        path.write_text(f'name = "photo"\ndataset = "{fixture.DATASET}"\ntruth = ["helsinki"]\n{runs}')
        return load_config(path)

    def test_no_reference_tag_or_place_reaches_a_scored_prompt(self):
        server = ChoiceServer({"floors": "7", "construction_year": "2010 to 2019", "building_type": "office", "surface_material": "glass"})
        self.addCleanup(server.close)
        config = self.config("".join(f'''
[[runs]]
id = "{name}"
kind = "vlm"
url = "{server.url}"
model = "fake"
regional_guidance = false
capture_context = false
{extra}
''' for name, extra in (("closed", 'protocol = "choices"\ncrop = "tall"'), ("notes", ""))))
        run_experiment(self.root / "data", config, log=lambda _: None)
        prompts = [part["text"] for request in server.requests for message in request["messages"] for part in message["content"] if part["type"] == "text"]
        self.assertGreater(len(prompts), 8)
        manifest = json.loads((self.dataset_dir / "manifest.json").read_text())
        longitude, latitude = manifest["images"][0]["computed_geometry"]["coordinates"]
        for prompt in prompts:
            self.assertNotRegex(prompt, r"way/|Context:|latitude|commercial|residential\b|building:levels|1987|1993|Spain")
            self.assertNotIn(f"{latitude:.2f}", prompt)
            self.assertNotIn(f"{longitude:.2f}", prompt)

    def test_old_experiments_keep_the_capture_context(self):
        server = ChoiceServer({"floors": "7"})
        self.addCleanup(server.close)
        run_experiment(self.root / "data", self.config(f'\n[[runs]]\nid = "old"\nkind = "vlm"\nurl = "{server.url}"\nmodel = "fake"\n'), log=lambda _: None)
        self.assertIn("Context: photo taken", server.requests[0]["messages"][0]["content"][1]["text"])

    def test_runs_resume_and_a_changed_seed_asks_again(self):
        server = ChoiceServer({"floors": "7"})
        self.addCleanup(server.close)
        text = f'\n[[runs]]\nid = "closed"\nkind = "vlm"\nurl = "{server.url}"\nmodel = "fake"\nprotocol = "floors_choice"\n'
        for extra, status in (("", "written"), ("", "unchanged"), ("seed = 3\n", "written")):
            result = run_experiment(self.root / "data", self.config(text + extra), log=lambda _: None)["closed"]["statuses"]
            self.assertEqual(result, {status: 2})

    def test_controls_replace_the_photo(self):
        server = ChoiceServer({"floors": "7"})
        self.addCleanup(server.close)
        config = self.config("".join(f'\n[[runs]]\nid = "{name}"\nkind = "vlm"\nurl = "{server.url}"\nmodel = "fake"\nprotocol = "floors_choice"\ncontrol = "{name}"\n' for name in ("donor", "blank")))
        run_experiment(self.root / "data", config, log=lambda _: None)
        folder = experiment_dir(self.root / "data", config)
        lent = {json.loads(path.read_text())["building"]["id"]: json.loads(path.read_text())["evidence"][0]["donor"] for path in (folder / "donor").rglob("attributes-*.json")}
        self.assertEqual(lent, {"way/101": "way/103", "way/103": "way/101"})
        last = server.requests[-1]["messages"][0]["content"][0]["image_url"]["url"]
        import base64

        pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(last.split(",")[1]))))
        self.assertLess(int(pixels.max()) - int(pixels.min()), 3)

    def test_a_donor_is_never_from_the_same_block(self):
        blocks = {"a": "1", "b": "1", "c": "2", "d": "3"}
        for seed in range(5):
            found = donors(list(blocks), blocks, seed)
            self.assertEqual(set(found), set(blocks))
            self.assertTrue(all(blocks[one] != blocks[other] for one, other in found.items()))
        self.assertEqual(donors(["a", "b"], blocks, 0), {})

    def test_tall_crops_live_apart_and_say_what_they_show(self):
        export_building_crops(self.root / "data", fixture.DATASET, ["way/101"], mask_others=True, shape="tall")
        sidecars = sorted(crops_directory(self.dataset_dir, "way/101", "tall").glob("crop-*.json"))
        crop = json.loads(sidecars[0].read_text())["crop"]
        self.assertEqual((crop["shape"], crop["size"]), ("tall", list(TALL_SIZE)))
        self.assertIn("roof_line_inside", crop)
        self.assertFalse(any(crops_directory(self.dataset_dir, "way/101").glob("crop-*")))

    def analyzed(self, scale):
        """The refined poses with every OSM height multiplied, analyzed with the heights hidden or not."""
        from city_analyser import osm_footprints
        from city_analyser.building_analysis import analyze_panorama

        original = osm_footprints.cell_buildings

        def edited(*cell):
            return [{**feature, "properties": {**feature["properties"], "height": str(9.0 * scale), "building:levels": str(3 * scale)}} for feature in original(*cell)]

        images = json.loads((self.dataset_dir / "manifest.json").read_text())["images"]
        with patch.object(osm_footprints, "cell_buildings", edited):
            return [analyze_panorama(self.root / "data", self.root / "models", fixture.DATASET, image, lambda _: None) for image in images]

    def test_hidden_heights_change_nothing_whatever_osm_says(self):
        def outcome(results):
            return [(result["refined_pose"], result["artifact_sha256"], [(item["osm_id"], item["render_height_m"], item["height_source"]) for item in result["building_ids"].values()]) for result in results]

        with fixture.model_stages(self.root):
            visible = outcome(self.analyzed(1)), outcome(self.analyzed(4))
            with patch.dict(os.environ, {"BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS": "1"}):
                hidden = outcome(self.analyzed(1)), outcome(self.analyzed(4))
        self.assertEqual(hidden[0], hidden[1])
        self.assertNotEqual(visible[0], visible[1])  # the tags do matter when they are not hidden
        self.assertTrue(all(source == "default" for result in hidden[0] for _, _, source in result[2]))

    def test_the_setting_is_part_of_the_analysis_identity_only_when_used(self):
        before = analysis_configuration()
        self.assertNotIn("osm_heights", before)
        with patch.dict(os.environ, {"BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS": "1"}):
            self.assertEqual(analysis_configuration(), {**before, "osm_heights": "hidden"})

    def test_a_hidden_geometry_run_refuses_an_analysis_that_saw_the_heights(self):
        run = '\n[[runs]]\nid = "geometry"\nkind = "geometry"\nhide_osm_heights = true\n'
        with self.assertRaisesRegex(ValueError, "analyzed with them"):
            run_experiment(self.root / "data", self.config(run), log=lambda _: None)
        with fixture.model_stages(self.root), patch.dict(os.environ, {"BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS": "1"}):
            self.analyzed(1)
            result = run_experiment(self.root / "data", self.config(run), log=lambda _: None)
        self.assertEqual(result["geometry"]["statuses"], {"written": 2})
        path = next((experiment_dir(self.root / "data", self.config(run)) / "geometry").rglob("attributes-*.json"))
        self.assertEqual(json.loads(path.read_text())["run"]["osm_heights"], "hidden")

    def test_hidden_tags_are_still_readable_as_tags(self):
        image = json.loads((self.dataset_dir / "manifest.json").read_text())["images"][0]
        longitude, latitude = image["computed_geometry"]["coordinates"]
        with patch.dict(os.environ, {"BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS": "1"}):
            hidden, tagged = nearby_buildings(latitude, longitude), nearby_buildings(latitude, longitude, tags=True)
        self.assertFalse(any(tag in feature["properties"] for feature in hidden for tag in HEIGHT_TAGS))
        self.assertTrue(any("building:levels" in feature["properties"] for feature in tagged))
        self.assertEqual(without_heights(tagged), hidden)


if __name__ == "__main__":
    unittest.main()
