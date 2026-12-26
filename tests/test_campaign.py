"""The campaign command from plan to report on the synthetic street: no network, no weights, a fake model server.

It proves that the stages fit together and that the rules hold. Its scores mean nothing.
"""

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import shapely.geometry
import shapely.ops
from pyproj import Transformer

from city_analyser import campaign, osm_footprints
from city_analyser.campaign import (
    choose_images,
    chosen_buildings,
    load_campaign,
    make_plan,
    run_campaign,
    write_split,
)
from city_analyser.campaign_report import write_campaign_report
from city_analyser.experiments import statistics
from city_analyser.experiments.runner import analysis_settings
from city_analyser.groundtruth import helsinki
from city_analyser.image_sources import SearchResult
from city_analyser.mapillary_street_download import image_record

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "e2e"))
import fixture  # noqa: E402
from choice_server import ChoiceServer  # noqa: E402

DATE = "2026-12-01T00:00:00Z"
STOREYS = {101: 3, 102: 4, 103: 4, 104: 6}


def campaign_file(folder, url, name="street", extra="", runs=None):
    west, south = fixture.lon_lat(-50, -50)
    east, north = fixture.lon_lat(120, 60)
    path = folder / f"{name}.toml"
    path.write_text(f'''name = "{name}"
dataset = "street"
bbox = [{west}, {south}, {east}, {north}]
osm_date = "{DATE}"
[download]
min_spacing_m = 1
[views]
min_aov_deg = 5
max_aov_deg = 180
crop = "tall"
[references]
sources = ["helsinki", "osm_tags"]
[evaluation]
development_share = 0.5
bootstrap = 200
{extra}
''' + (runs if runs is not None else f'''[[runs]]
id = "geometry"
kind = "geometry"
hide_osm_heights = true
[[runs]]
id = "model"
kind = "vlm"
url = "{url}"
model = "fake"
protocol = "choices"
regional_guidance = false
capture_context = false
[[runs]]
id = "blank"
kind = "vlm"
url = "{url}"
model = "fake"
protocol = "floors_choice"
regional_guidance = false
capture_context = false
control = "blank"
'''))
    return path


class Source:
    name, provider, fields = "mapillary", "Mapillary Graph API v4", ("thumb_original_url",)

    def __init__(self, images):
        self.images = images

    def search(self, bbox, pages, after=0, before=0):
        return SearchResult([dict(image) for image in self.images.values()])

    def download_url(self, image, size):
        return "thumb_original_url", image["id"]

    def record(self, image, local_file, metadata=None):
        return image_record(image, local_file, metadata)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data"
        environment = patch.dict(os.environ, {**fixture.create_workspace(self.root), "MAPILLARY_ACCESS_TOKEN": "test"})
        environment.start()
        self.addCleanup(environment.stop)
        osm_footprints.cell_buildings.cache_clear()
        self.addCleanup(osm_footprints.cell_buildings.cache_clear)
        manifest = json.loads((self.data / fixture.DATASET / "manifest.json").read_text())
        self.photos = {image["id"]: self.data / fixture.DATASET / image["local_file"] for image in manifest["images"]}
        self.images = {image["id"]: {"id": image["id"], "is_pano": True, "captured_at": image["captured_at_ms"], "computed_geometry": image["computed_geometry"], "geometry": image["computed_geometry"],
                                     "computed_compass_angle": image["computed_compass_angle_deg"], "width": fixture.WIDTH, "height": fixture.HEIGHT, "sequence": "street", "creator": {"id": "7", "username": "someone"}}
                       for image in manifest["images"]}
        self.server = ChoiceServer({"floors": "4", "construction_year": "1990 to 1999", "building_type": "office", "surface_material": "brick"})
        self.addCleanup(self.server.close)
        self.downloads = []

        def download(url, destination, overwrite):
            self.downloads.append(url)
            shutil.copyfile(self.photos[url], destination)
            return True, {"width": fixture.WIDTH, "height": fixture.HEIGHT, "sha256": "0"}

        def cells(wanted, date):
            for cell in wanted:
                osm_footprints._store_osm_cell(*cell, tuple(fixture.osm_features()), date, True)
            osm_footprints.cell_buildings.cache_clear()
            return 4

        forward = Transformer.from_crs("EPSG:4326", f"EPSG:{helsinki.EPSG}", always_xy=True).transform
        register = {"retrieved_at": "2026-12-20", "features": [{
            "geometry": shapely.geometry.mapping(shapely.ops.transform(forward, shapely.geometry.shape(feature["geometry"]))),
            "properties": {"ratu": index, "tila_koodi": 2, "i_kerrlkm": storeys, "c_valmpvm": "1995-01-01Z", "c_kayttark": "151", "c_julkisivu": "2"},
        } for index, (number, storeys) in enumerate(STOREYS.items(), start=1) for feature in fixture.osm_features() if feature["properties"]["osm_id"] == f"way/{number}"]}
        for target, name, value in ((campaign, "open_source", lambda *_: Source(self.images)), (campaign, "fetch_image", lambda token, image, fields: dict(self.images[image])),
                                    (campaign, "download_with_retries", download), (campaign, "fetch_osm_cells", cells), (helsinki, "fetch", lambda bounds, cache: register), (helsinki, "AREA", (-180, -90, 180, 90))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.config = load_campaign(campaign_file(self.root, self.server.url))

    def run_all(self, config=None, **options):
        with fixture.model_stages(self.root):
            return run_campaign(self.data, config or self.config, model_root=self.root / "models", log=lambda _: None, **options)

    def test_the_plan_downloads_no_photo_and_divides_whole_blocks(self):
        plan = make_plan(self.data, self.config, log=lambda _: None)
        self.assertEqual((self.downloads, self.server.requests), ([], []))
        self.assertFalse((self.data / "street" / "images").exists())
        self.assertGreaterEqual(len(plan["buildings"]), 3)
        self.assertEqual(plan["references"]["scored"]["floors"], len(plan["buildings"]))
        parts = {}
        for building in plan["buildings"].values():
            parts.setdefault(building["block"], set()).add(building["part"])
        self.assertTrue(all(len(found) == 1 for found in parts.values()))
        self.assertEqual({building["part"] for building in plan["buildings"].values()}, {"development", "test"})
        self.assertTrue(set(chosen_buildings(plan, 5, 0)) <= {osm_id for osm_id, building in plan["buildings"].items() if building["part"] == "development"})

    def test_every_stage_runs_and_a_second_run_repeats_nothing(self):
        self.run_all()
        folder = self.data / "street" / "campaigns" / "street"
        report = json.loads((folder / "report.json").read_text())
        self.assertEqual((report["part"], report["trial"]), ("development", False))
        primary = next(table for table in report["tables"] if table["primary"])
        self.assertEqual((primary["attribute"], primary["reference"]), ("floors", "register_storeys"))
        self.assertTrue({"geometry", "model", "blank"} <= set(primary["rows"]))
        self.assertEqual(primary["rows"]["blank"]["kind"], "control")
        page = (folder / "report.html").read_text()
        self.assertIn("data:image/jpeg;base64", page)
        self.assertNotRegex(page, r"<(script|link)|src='http")  # opens without a network
        self.assertIn("scores are not the result", page)
        self.assertTrue((self.data / "street" / "exports" / "comparison.csv").is_file())
        asked, downloaded = len(self.server.requests), len(self.downloads)
        self.run_all()
        self.assertEqual((len(self.server.requests), len(self.downloads)), (asked, downloaded))
        self.assertGreater(asked, 0)

    def test_the_results_travel_with_the_split_the_answers_and_the_footprints(self):
        from city_analyser.results import export_results, import_results

        self.run_all()
        export_results(self.data, "street", self.root / "results.zip")
        other = self.root / "other"
        import_results(self.root / "results.zip", other)
        for name in ("campaigns/street/split.json", "campaigns/street/report.html", "experiments/street/model/run.json", "groundtruth/helsinki.json", "exports/comparison.csv"):
            self.assertEqual((other / "street" / name).read_bytes(), (self.data / "street" / name).read_bytes(), name)
        self.assertTrue(list((other / ".osm-cache").glob("*.json")))
        self.assertTrue(list((other / "street" / "crops-tall").rglob("crop-*.jpg")))

    def test_a_changed_setting_repeats_only_what_depends_on_it(self):
        self.run_all()
        asked, plan = len(self.server.requests), (self.data / "street" / "campaigns" / "street" / "plan.json").read_text()
        text = (self.root / "street.toml").read_text().replace('control = "blank"', 'control = "blank"\nseed = 9')
        (self.root / "street.toml").write_text(text)
        self.run_all(load_campaign(self.root / "street.toml"))
        blank = sum(len(json.loads(path.read_text())["evidence"]) for path in (self.data / "street" / "experiments" / "street" / "blank").rglob("attributes-*.json"))
        self.assertEqual(len(self.server.requests) - asked, blank)
        self.assertEqual((self.data / "street" / "campaigns" / "street" / "plan.json").read_text(), plan)

    def test_an_answer_the_register_cannot_name_costs_coverage_and_keeps_the_building(self):
        other = ChoiceServer({"floors": "4", "surface_material": "plaster"})
        self.addCleanup(other.close)
        self.run_all(load_campaign(campaign_file(self.root, other.url)))
        report = json.loads((self.data / "street" / "campaigns" / "street" / "report.json").read_text())
        row = next(table for table in report["tables"] if (table["attribute"], table["reference"]) == ("surface_material", "register"))["rows"]["model"]
        self.assertGreater(row["n"], 0)
        self.assertEqual((row["answered"], row["unnamed"], row["right_of_all"]["value"]), (0, row["n"], 0.0))

    def test_an_analysis_whose_files_are_gone_is_made_again(self):
        self.run_all(stages={"download", "analysis"})
        folder = self.data / "street" / "analysis"
        before = sorted(path.name for path in folder.iterdir())
        shutil.rmtree(folder)
        self.run_all(stages={"analysis"})
        self.assertEqual(sorted(path.name for path in folder.iterdir()), before)

    def test_a_damaged_model_file_stops_the_analysis(self):
        def weights(model, content):
            blobs = self.root / "models" / f"models--{model}" / "blobs"
            blobs.mkdir(parents=True)
            path = blobs / hashlib.sha256(b"published").hexdigest()
            path.write_bytes(content)
            return path
        weights("sound--model", b"published")
        weights("fake", b"damaged, but it is the model of a run")
        self.run_all(stages={"download", "analysis"})
        damaged = weights("facebook--sam", b"publishes")
        with self.assertRaisesRegex(RuntimeError, damaged.name):
            self.run_all(stages={"analysis"})

    def test_photos_without_a_single_outlined_building_stop_the_run(self):
        folder = self.data / "street" / "analysis"
        folder.mkdir(parents=True, exist_ok=True)
        def write(found):
            for number in range(campaign.MIN_CHECKED_PHOTOS):
                (folder / f"p{number}.json").write_text(json.dumps({"analysis_configuration": {"instances": {"enabled": True}}, "visual_instances": found if number == 0 else []}))
        images = [f"p{number}" for number in range(campaign.MIN_CHECKED_PHOTOS)]
        write([{"instance": 1}])
        campaign.check_instances(self.data, self.config, images)
        write([])
        campaign.check_instances(self.data, self.config, images[1:])
        with self.assertRaisesRegex(RuntimeError, "no building was outlined"):
            campaign.check_instances(self.data, self.config, images)

    def test_opening_the_test_blocks_is_written_down_and_a_change_afterwards_is_flagged(self):
        self.run_all()
        folder = self.data / "street" / "campaigns" / "street"
        self.assertFalse((folder / "test-opened.json").exists())
        plan = json.loads((folder / "plan.json").read_text())
        for _ in range(2):
            with analysis_settings(self.config.analysis):
                page = write_campaign_report(self.data, self.config, plan, None, test=True).read_text()
            self.assertEqual(len(json.loads((folder / "test-opened.json").read_text())), 1)
        self.assertNotIn("different settings", page)
        changed = load_campaign(campaign_file(self.root, self.server.url + "/"))
        with analysis_settings(changed.analysis):
            self.assertIn("different settings", write_campaign_report(self.data, changed, plan, None, test=True).read_text())

    def test_without_a_reference_nothing_is_downloaded(self):
        with patch.object(helsinki, "fetch", lambda bounds, cache: {"retrieved_at": "2026-12-20", "features": [
                {"geometry": {"type": "Point", "coordinates": [0, 0]}, "properties": {}}]}):
            with self.assertRaisesRegex(ValueError, "nothing could be scored"):
                self.run_all()
        self.assertEqual((self.downloads, self.server.requests), ([], []))

    def test_a_building_finished_after_the_photo_is_not_planned(self):
        views = [{"image": "1", "aov_deg": 40, "distance_m": 10}, {"image": "2", "aov_deg": 40, "distance_m": 10}, {"image": "3", "aov_deg": 3, "distance_m": 10}, {"image": "4", "aov_deg": 40, "distance_m": 90}]
        years = {"1": 2023, "2": 2025, "3": 2025, "4": 2025}
        config = load_campaign(campaign_file(self.root, self.server.url))
        self.assertEqual([view["image"] for view in campaign.usable_views(config, views, years, 2023)], ["2"])
        self.assertEqual([view["image"] for view in campaign.usable_views(config, views, years, None)], ["1", "2"])

    def test_the_split_never_moves_a_block(self):
        blocks = {f"way/{index}": f"block/{index // 2}" for index in range(40)}
        first = dict(write_split(self.root, self.config, blocks, list(blocks)[:20])["blocks"])
        second = write_split(self.root, self.config, blocks, list(blocks))["blocks"]
        self.assertEqual({block: second[block] for block in first}, first)
        self.assertEqual(sum(part == "development" for part in second.values()), 10)
        changed = load_campaign(campaign_file(self.root, self.server.url, name="other", extra="seed = 4"))
        with self.assertRaisesRegex(ValueError, "fixed once"):
            write_split(self.root, changed, blocks, list(blocks))

    def test_photos_are_shared_and_a_tight_limit_keeps_the_buildings(self):
        def view(image, width=30):
            return {"image": image, "aov_deg": width, "distance_m": 10}

        usable = {"a": [view("1"), view("2", 50)], "b": [view("1"), view("3")], "c": [view("4")]}
        self.assertEqual({building: set(images) for building, images in choose_images(usable, 1, 2).items()}, {"a": {"1"}, "b": {"1"}, "c": {"4"}})
        self.assertEqual({building: set(images) for building, images in choose_images(usable, 2, 9).items()}, {"a": {"1", "2"}, "b": {"1", "3"}, "c": {"4"}})

    def test_the_file_is_refused_when_it_would_spoil_the_scores_or_send_photos_away(self):
        model = '[[runs]]\nid = "m"\nkind = "vlm"\nmodel = "x"\n'
        private = "regional_guidance = false\ncapture_context = false\n"
        for runs, message in (
            ('[[runs]]\nid = "g"\nkind = "geometry"\n', "hide_osm_heights"), (model + 'backend = "transformers"\n', "no place or date"),
            (model + private + 'url = "https://api.example.com"\n', "would send photos to api.example.com"), (model + private, "would send photos"),
            ('[[runs]]\nid = "p"\nkind = "prior"\n', "geometry or vlm"), (model + private + 'backend = "transformers"\nregional = 1\n', "unknown settings: regional"),
        ):
            with self.assertRaisesRegex(ValueError, re.escape(message)):
                load_campaign(campaign_file(self.root, "", runs=runs))
        path = campaign_file(self.root, "", runs=model + private + 'url = "https://api.example.com"\n')
        path.write_text("external_models = true\n" + path.read_text())
        self.assertTrue(load_campaign(path).external_models)

    def test_the_published_campaign_file_is_valid(self):
        config = load_campaign(Path(__file__).resolve().parents[1] / "campaigns" / "helsinki-jatkasaari.toml")
        self.assertEqual((config.register, config.primary_floors, config.analysis["BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS"]), ("helsinki", "register_storeys", "1"))


class StatisticsTests(unittest.TestCase):
    def test_an_interval_from_blocks_is_wider_than_one_from_buildings(self):
        values = [1.0] * 40 + [0.0] * 40
        blocks = [f"b{index // 8}" for index in range(80)]
        by_block = statistics.mean_interval(values, blocks, 2000, 0)
        alone = statistics.mean_interval(values, [str(index) for index in range(80)], 2000, 0)
        self.assertEqual((by_block["value"], by_block), (0.5, statistics.mean_interval(values, blocks, 2000, 0)))
        self.assertGreater(by_block["high"] - by_block["low"], 2 * (alone["high"] - alone["low"]))
        self.assertAlmostEqual(alone["high"] - alone["low"], 2 * 1.96 * (0.25 / 80) ** 0.5, delta=0.02)
        self.assertIsNone(statistics.mean_interval([1.0], ["a"], 200, 0)["low"])

    def test_scores_abstentions_and_the_cut_at_sixteen(self):
        truth = {"a": 3, "b": 5, "c": 20, "d": 4}
        result = statistics.score("floors", truth, {"a": 3.0, "b": 7.0, "c": 16.0}, {name: name for name in truth}, numeric=True, margins={"a": 0.9, "b": 0.1, "c": 0.8}, resamples=200)
        self.assertEqual((result["n"], result["answered"], result["cut_at_16"], result["reliable"]), (4, 3, 1, False))
        self.assertEqual([result[key]["value"] for key in ("right", "right_of_all", "near", "mean_absolute_error", "bias")], [0.6667, 0.5, 0.6667, 0.6667, 0.6667])
        self.assertEqual(result["margin"]["auroc"], 1.0)
        self.assertIsNone(statistics.auroc([0.1, 0.2], [True, True]))

    def test_a_fractional_measurement_is_right_at_its_nearest_storey(self):
        self.assertEqual(statistics.right_answers("floors", {"a": 4, "b": 4}, {"a": 4.4, "b": 4.6}, True), {"a": True, "b": False})

    def test_pairs_use_only_the_buildings_both_answered(self):
        truth = {"a": 3, "b": 5, "c": 6}
        result = statistics.paired("floors", truth, {"a": 3, "b": 5}, {"b": 6, "c": 6}, {name: name for name in truth}, numeric=True, resamples=200)
        self.assertEqual((result["n"], result["right"]["value"], result["absolute_error"]["value"]), (1, 1.0, -1.0))

    def test_the_nearby_yardstick_skips_the_block_and_the_close_ones(self):
        truth = {"a": 3, "same": 9, "close": 9, "far": 5}
        places = {"a": (0, 0), "same": (80, 0), "close": (30, 0), "far": (90, 0)}
        blocks = {"a": "1", "same": "1", "close": "2", "far": "3"}
        self.assertEqual(statistics.nearby_baseline(truth, places, blocks, True)["a"], 5.0)

    def test_small_groups_say_only_their_size(self):
        truth = {str(index): 3 for index in range(12)}
        found = statistics.groups("floors", truth, dict.fromkeys(truth, 4), {name: "few" if int(name) < 3 else "many" for name in truth}, numeric=True)
        self.assertEqual((found["few"], found["many"]["answered"]), ({"n": 3, "answered": 3}, 9))


if __name__ == "__main__":
    unittest.main()
