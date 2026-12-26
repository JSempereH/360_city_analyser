import csv
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import LineString, box, mapping

from city_analyser.attributes.taxonomy import height_from_osm
from city_analyser.city_blocks import city_blocks
from city_analyser.comparison import (
    COLUMNS,
    Building,
    Value,
    cadastre_values,
    compare,
    compare_dataset,
    comparison_rows,
    date_gap,
    helsinki_values,
    osm_values,
    summarize,
)
from city_analyser.groundtruth import helsinki, load_truth
from city_analyser.groundtruth.catastro import read_buildings, released_at
from city_analyser.groundtruth.frontage import street_floors
from city_analyser.groundtruth.matching import match, unmatched

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "e2e"))
import fixture  # noqa: E402
from test_experiments import GML_HEAD, building, part  # noqa: E402


def view(coverage=0.9, flags=(), mask_ok=True, score=0.8):
    return {"mask_ok": mask_ok, "quality_flags": list(flags), "score": score, "projection_coverage": coverage}


def place(*values, attribute="floors", **fields):
    item = Building("way/1", "block/way/1", {}, "p", fields.pop("views", {"p": view()}), **fields)
    for value in values:
        item.add(attribute, value)
    return item


def model(value, **fields):
    return Value("vlm:test", "image", value, images=("p",), **fields)


class CompareTests(unittest.TestCase):
    def outcome(self, a, b, attribute="floors", **fields):
        found = compare(a, b, place(*(value for value in (a, b) if value), attribute=attribute, **fields), attribute)
        return found["status"], found["reason"]

    def test_the_tolerances_split_match_close_and_mismatch(self):
        street = Value("cadastre_street", "cadastre", 5.0)
        self.assertEqual([self.outcome(model(value), street) for value in (5.0, 6.0, 7.0)], [("match", ""), ("close", ""), ("mismatch", "")])
        tag = Value("osm", "osm", 20.0)
        self.assertEqual([self.outcome(model(value), tag, "height_m")[0] for value in (21.5, 23.0, 23.1)], ["match", "close", "mismatch"])

    def test_the_difference_is_the_estimate_minus_the_reference(self):
        rows = comparison_rows([place(model(7.0), Value("cadastre_street", "cadastre", 5.0))])
        row = next(row for row in rows if row["source_b"] == "cadastre_street")
        self.assertEqual((row["source_a"], row["difference"]), ("vlm:test", 2.0))

    def test_missing_and_abstained_are_different_and_have_no_difference(self):
        street = Value("cadastre_street", "cadastre", 5.0)
        self.assertEqual(self.outcome(None, street), ("missing", ""))
        silent = model(None, abstained=True)
        self.assertEqual(self.outcome(silent, street), ("abstained", ""))
        self.assertEqual(self.outcome(silent, street, views={"p": view(coverage=0.2)}), ("abstained", "occluded"))
        self.assertIsNone(compare(silent, street, place(), "floors")["difference"])

    def test_equal_values_with_a_shared_origin_are_not_validation(self):
        osm = Value("osm_levels", "osm", 5.0, derived_from=("cadastre?",))
        highest = Value("cadastre_max", "cadastre", 5.0)
        self.assertEqual(self.outcome(osm, highest), ("match", "same_lineage"))
        self.assertEqual(self.outcome(Value("osm_levels", "osm", 5.0), highest), ("match", ""))
        rows = comparison_rows([place(osm, highest)])
        self.assertIs(next(row for row in rows if row["source_b"] == "cadastre_max")["independent"], False)

    def test_independence_is_unknown_when_a_side_says_nothing(self):
        rows = comparison_rows([place(model(5.0), Value("cadastre_max", "cadastre", 5.0))])
        flags = {row["source_b"]: row["independent"] for row in rows if row["source_a"] == "vlm:test"}
        self.assertEqual(flags, {"cadastre_max": True, "cadastre_street": None})
        self.assertEqual({pair["source_b"]: pair["independent"] for pair in summarize(rows)}, flags)

    def test_another_definition_of_the_same_record_explains_a_difference(self):
        highest, street = Value("cadastre_max", "cadastre", 7.0), Value("cadastre_street", "cadastre", 5.0)
        found = compare(model(5.0), highest, place(model(5.0), highest, street), "floors")
        self.assertEqual((found["status"], found["reason"]), ("mismatch", "setback_attic"))
        levels, roof = Value("osm_levels", "osm", 5.0), Value("osm_levels_plus_roof", "osm", 6.0)
        self.assertEqual(compare(model(6.0), levels, place(model(6.0), levels, roof), "floors")["reason"], "roof_levels")

    def test_a_poor_view_explains_a_difference_only_when_it_exists(self):
        street = Value("cadastre_street", "cadastre", 5.0)
        self.assertEqual(self.outcome(model(8.0), street, views={"p": view(flags=["blur"])}), ("mismatch", "low_quality_view"))
        self.assertEqual(self.outcome(model(8.0), street, views={"p": view(coverage=0.3)}), ("mismatch", "occluded"))
        self.assertEqual(self.outcome(model(5.0), street, views={"p": view(coverage=0.3)}), ("match", ""))

    def test_a_construction_between_two_dates_makes_them_not_comparable(self):
        photo, record = model(8.0, date="2019-05-01"), Value("cadastre_street", "cadastre", 5.0, date="2026-01-10")
        self.assertEqual(self.outcome(photo, record, built=(1950, 2022)), ("not_comparable", "date_gap"))
        self.assertEqual(self.outcome(photo, record, built=(1950,)), ("mismatch", ""))
        self.assertFalse(date_gap(None, "2026-01-10", (2022,)))

    def test_a_footprint_without_a_one_to_one_match_is_not_comparable(self):
        rows = comparison_rows([place(model(5.0), reference_match="many_to_one", iou=0.3), place(model(5.0), Value("register_storeys", "register", 5.0))])
        self.assertEqual([(row["status"], row["reason"], row["iou"]) for row in rows], [("not_comparable", "footprint_mismatch", 0.3), ("match", "", None)])

    def test_a_class_the_register_cannot_name_is_not_a_disagreement(self):
        classes = tuple(helsinki.MATERIALS.values())
        register = Value("register", "register", "brick", classes=classes)
        self.assertEqual(self.outcome(model("plaster"), register, "surface_material"), ("not_comparable", ""))
        self.assertEqual(self.outcome(model("stone"), register, "surface_material"), ("mismatch", ""))

    def test_two_readings_of_one_record_are_not_a_pair(self):
        rows = comparison_rows([place(Value("osm_levels", "osm", 5.0), Value("osm_levels_plus_roof", "osm", 6.0))])
        self.assertEqual(rows, [])


class SourceValueTests(unittest.TestCase):
    def test_osm_storeys_keep_their_definitions_and_origin(self):
        tags = {"building": "yes", "building:levels": "5", "roof:levels": "1", "osm_timestamp": "2025-03-04T00:00:00Z"}
        found = osm_values(tags, True)
        self.assertEqual([(value.source, value.value, value.derived_from) for value in found["floors"]],
                         [("osm_levels", 5.0, ("cadastre?",)), ("osm_levels_plus_roof", 6.0, ("cadastre?",))])
        self.assertEqual(osm_values(tags, False)["floors"][0].derived_from, ())
        self.assertEqual(osm_values({**tags, "source:building:levels": "survey"}, True)["floors"][0].derived_from, ())
        self.assertEqual(osm_values({**tags, "source:building:levels": "catastro"}, True)["floors"][0].derived_from, ("cadastre",))
        self.assertNotIn("building_type", found)  # building=yes is not a class
        self.assertNotIn("height_m", found)  # storeys never become a height

    def test_osm_height_needs_the_explicit_tag(self):
        self.assertEqual([height_from_osm(value) for value in ("12", "12 m", None, "0")], [12.0, 12.0, None, None])

    def test_a_cadastre_file_from_before_still_loads(self):
        old = cadastre_values({"floors": 6, "construction_year": 1900}, None)
        self.assertEqual([value.source for value in old["floors"]], ["cadastre_max"])
        new = cadastre_values({"floors": 6, "cadastre_max": 6, "cadastre_street": 5, "street": {"spread": 1}}, None)
        self.assertEqual([(value.source, value.value, value.spread) for value in new["floors"]], [("cadastre_street", 5.0, 1), ("cadastre_max", 6.0, None)])

    def test_register_warnings_follow_the_value(self):
        found = helsinki_values({"floors": 6, "note": "before_1981"}, "2026-12-24")
        self.assertEqual((found["floors"][0].source, found["floors"][0].note), ("register_storeys", "before_1981"))
        pair = summarize(comparison_rows([place(model(6.0), found["floors"][0])]))[0]
        self.assertEqual((pair["primary"], pair["compared"], pair["compared_without_note"]), (True, 1, 0))


class FrontageTests(unittest.TestCase):
    footprint = box(0, 0, 20, 12)
    # Five storeys on the street (south), seven behind.
    parts = [{"floors": 5, "geometry": box(0, 0, 20, 4)}, {"floors": 7, "geometry": box(0, 4, 20, 12)}]

    def test_the_street_side_decides_and_not_the_tallest_part(self):
        found = street_floors(self.footprint, [LineString([(0, 0), (20, 0)])], self.parts)
        self.assertEqual((found["floors"], found["spread"], list(found["by_floors"])), (5, 0, ["5"]))
        self.assertAlmostEqual(found["frontage_m"], 20.0, delta=1.0)  # half a meter of slack at each end

    def test_a_wall_seen_twice_counts_once(self):
        wall = LineString([(0, 0), (20, 0)])
        self.assertEqual(street_floors(self.footprint, [wall, wall], self.parts), street_floors(self.footprint, [wall], self.parts))

    def test_it_abstains_with_a_reason(self):
        self.assertIn("no wall", street_floors(self.footprint, [], self.parts)["reason"])
        self.assertIn("no storeys", street_floors(self.footprint, [LineString([(0, 0), (20, 0)])], [])["reason"])
        short = street_floors(self.footprint, [LineString([(5, 0), (5.5, 0)])], self.parts)
        self.assertIsNone(short["floors"])
        self.assertIn("under 2 m", short["reason"])


class GroupingTests(unittest.TestCase):
    @staticmethod
    def feature(number, west, east, **tags):
        # One degree of longitude is about 55.7 km at 60 degrees north.
        ring = [[24.95 + x / 55_660, 60.18 + y / 111_400] for x, y in ((west, 0), (east, 0), (east, 10), (west, 10), (west, 0))]
        return {"type": "Feature", "properties": {"osm_id": f"way/{number}", **tags}, "geometry": {"type": "Polygon", "coordinates": [ring]}}

    def test_blocks_join_neighbors_and_not_across_a_street(self):
        blocks = city_blocks([self.feature(12, 0, 10), self.feature(9, 10, 20), self.feature(30, 22, 30), self.feature(4, 42, 50)])
        self.assertEqual(blocks, {"way/12": "block/way/9", "way/9": "block/way/9", "way/30": "block/way/9", "way/4": "block/way/4"})

    def test_a_roof_over_the_street_does_not_join_blocks(self):
        blocks = city_blocks([self.feature(1, 0, 10), self.feature(2, 10, 30, building="roof"), self.feature(3, 30, 40)])
        self.assertEqual(len(set(blocks.values())), 3)
        self.assertEqual(city_blocks([]), {})

    def test_footprints_without_a_pair_say_why(self):
        reference = {name: {"geometry": geometry} for name, geometry in {
            "A": box(0, 0, 10, 10), "B": box(10, 0, 20, 10), "C": box(100, 0, 140, 10), "D": box(200, 0, 210, 10)}.items()}
        osm = {"way/1": box(0, 0, 20, 10), "way/2": box(100, 0, 110, 10), "way/3": box(207, 0, 217, 10), "way/4": box(300, 0, 310, 10)}
        pairs = [pair for pair in match(osm, reference) if pair[0] != "way/1"]  # way/1 ties with A and B at 0.5
        self.assertEqual({key: value["kind"] for key, value in unmatched(osm, reference, pairs).items()},
                         {"way/1": "one_to_many", "way/2": "many_to_one", "way/3": "low_overlap", "way/4": "no_counterpart"})


class CadastreFileTests(unittest.TestCase):
    def test_parts_keep_their_geometry_and_dates(self):
        ring = "0 0 10 0 10 4 0 4 0 0"
        patch_xml = f"<gml:PolygonPatch><gml:exterior><gml:LinearRing><gml:posList>{ring}</gml:posList></gml:LinearRing></gml:exterior></gml:PolygonPatch>"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "a.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr(zipfile.ZipInfo("x.building.gml", (2026, 2, 3, 0, 0, 0)),
                                GML_HEAD.replace("<gml:FeatureCollection", '<gml:FeatureCollection xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"')
                                + building("A1", 0, 0, 10, 1905, "1_residential", 6) + "</gml:FeatureCollection>")
                handle.writestr("x.buildingpart.gml", GML_HEAD + part("A1", 1, 5).replace("</bu-ext2d:BuildingPart>", patch_xml + "</bu-ext2d:BuildingPart>")
                                + part("A1", 2, 0) + "</gml:FeatureCollection>")
            found = read_buildings(archive, (-5, -5, 100, 100))["A1"]
            self.assertEqual(released_at(archive), "2026-02-03")
        self.assertEqual([(item["floors"], item["geometry"].area) for item in found["parts"]], [(5, 40.0)])


def register_feature(ratu, geometry, **properties):
    base = {"ratu": ratu, "tila_koodi": 2, "ratu_vastaavuus_koodi": 1, "i_kerrlkm": 6.0, "c_valmpvm": "1990-06-01T00:00:00Z", "c_kayttark": "039", "c_julkisivu": "2"}
    return {"type": "Feature", "geometry": mapping(geometry), "properties": {**base, **properties}}


class HelsinkiTests(unittest.TestCase):
    def test_fields_become_attributes_and_unknowns_stay_empty(self):
        values = helsinki.reference_values(register_feature(1, box(0, 0, 1, 1))["properties"])
        self.assertEqual([values[name] for name in ("floors", "construction_year", "building_type", "surface_material", "note")],
                         [6, 1990, "apartments", "brick", None])
        old = helsinki.reference_values({"i_kerrlkm": 0.0, "c_valmpvm": "1928-12-31T00:00:00Z", "c_kayttark": None, "c_rakennusluokka": "0121", "c_julkisivu": "7"})
        self.assertEqual([old[name] for name in ("floors", "building_type", "surface_material", "note")], [None, "apartments", None, "before_1981"])
        self.assertEqual(helsinki.reference_values({})["note"], "year_unknown")

    def test_only_standing_registered_buildings_and_no_values_for_a_shared_footprint(self):
        found = helsinki.read_buildings([
            register_feature(1, box(0, 0, 10, 10)), register_feature(1, box(10, 0, 20, 10)), register_feature(2, box(50, 0, 60, 10), tila_koodi=1),
            register_feature(None, box(70, 0, 80, 10)), register_feature(3, box(90, 0, 99, 10), ratu_vastaavuus_koodi=3),
        ])
        self.assertEqual(sorted(found), ["1", "3"])
        self.assertEqual((found["1"]["geometry"].area, found["3"]["floors"]), (200.0, None))

    def test_pages_are_read_once_and_a_short_answer_is_refused(self):
        pages = [{"features": [{"n": 1}, {"n": 2}], "numberMatched": 3}, {"features": [{"n": 3}], "numberMatched": 3}]
        with tempfile.TemporaryDirectory() as directory, patch.object(helsinki, "PAGE", 2):
            with patch.object(helsinki, "_get", side_effect=pages) as get:
                first = helsinki.fetch((0, 0, 1, 1), Path(directory))
                self.assertEqual(helsinki.fetch((0, 0, 1, 1), Path(directory)), first)
            self.assertEqual((get.call_count, len(first["features"])), (2, 3))
            with patch.object(helsinki, "_get", return_value={"features": [{"n": 1}], "numberMatched": 9}), self.assertRaisesRegex(ValueError, "announced 9"):
                helsinki.fetch((0, 0, 2, 2), Path(directory))
            self.assertEqual(len(list(Path(directory).iterdir())), 1)


class CommandTests(unittest.TestCase):
    """The whole command on the synthetic workspace: values are made up, so nothing here is evidence of accuracy."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        environment = patch.dict(os.environ, fixture.create_workspace(self.root))
        environment.start()
        self.addCleanup(environment.stop)
        network = patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network request"))
        network.start()
        self.addCleanup(network.stop)
        from city_analyser.demo import prepare_demo

        prepare_demo(self.root / "data", fixture.DATASET, log=lambda _: None)
        self.dataset_dir = self.root / "data" / fixture.DATASET
        (self.dataset_dir / "groundtruth").mkdir()

    def reference(self, name, buildings):
        path = self.dataset_dir / "groundtruth" / f"{name}.json"
        path.write_text(json.dumps({"released_at": "2026-12-24", "buildings": buildings}))
        return path

    def test_it_writes_every_file_offline_and_repeats_exactly(self):
        self.reference("helsinki", {"way/101": {"reference": "7", "iou": 0.9, "floors": 3, "construction_year": 1960, "building_type": "office", "note": "before_1981"}})
        summary = compare_dataset(self.root / "data", fixture.DATASET)
        exports = self.dataset_dir / "exports"
        with (exports / "comparison.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual((tuple(rows[0]), len(rows)), (COLUMNS, summary["rows"]))
        self.assertTrue(any(row["osm_id"] == "way/101" and row["source_b"] == "register_storeys" and row["reference_note"] == "before_1981" for row in rows))
        self.assertEqual(len(json.loads((exports / "comparison.geojson").read_text())["features"]), summary["buildings"])
        self.assertEqual((summary["register"]["source"], summary["register"]["footprints"]["matched"]), ("helsinki", 1))
        self.assertIn("CC BY 4.0", summary["attribution"])
        before = (exports / "comparison.csv").read_bytes()
        again = compare_dataset(self.root / "data", fixture.DATASET)
        self.assertEqual(((exports / "comparison.csv").read_bytes(), again["inputs"]), (before, summary["inputs"]))
        self.assertEqual(load_truth(self.dataset_dir, "helsinki")["way/101"], {"floors": 3, "construction_year": 1960, "building_type": "office", "note": "before_1981"})

    def test_an_old_cadastre_file_works_and_says_it_is_outdated(self):
        self.reference("catastro", {"way/101": {"floors": 3}})
        self.assertTrue(compare_dataset(self.root / "data", fixture.DATASET)["register"]["outdated"])

    def test_two_registers_or_a_damaged_one_are_refused(self):
        path = self.reference("catastro", {})
        path.write_text("{")
        with self.assertRaisesRegex(ValueError, "not readable"):
            compare_dataset(self.root / "data", fixture.DATASET)
        self.reference("helsinki", {})
        with self.assertRaisesRegex(ValueError, "more than one register"):
            compare_dataset(self.root / "data", fixture.DATASET)


if __name__ == "__main__":
    unittest.main()
