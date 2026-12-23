import csv
import io
import unittest
import xml.etree.ElementTree as ElementTree

from city_analyser.openquake_export import (
    ASSETS_FILE,
    MODEL_FILE,
    NRML_NAMESPACE,
    asset_id,
    exposure_files,
    footprint_area_m2,
    taxonomy_shares,
)


def payload(material=None, llrs=None, floors=None, abstained=()):
    predictions = {}
    if material is not None:
        predictions["gem_material"] = {"type": "categorical", "scores": material, "score_kind": "vote_share", "abstained": "gem_material" in abstained}
    if llrs is not None:
        predictions["gem_llrs"] = {"type": "categorical", "scores": llrs, "score_kind": "vote_share", "abstained": "gem_llrs" in abstained}
    if floors is not None:
        predictions["floors"] = {"type": "numeric", "value": floors, "spread": 0, "abstained": "floors" in abstained}
    return {"provider": "test", "predictions": predictions}


def square(longitude, latitude, side_deg=0.0001):
    return {"type": "Polygon", "coordinates": [[[longitude, latitude], [longitude + side_deg, latitude], [longitude + side_deg, latitude + side_deg],
                                                [longitude, latitude + side_deg], [longitude, latitude]]]}


def row(building_id, data, floors=None, longitude=-3.69, latitude=40.42):
    return {"building_id": building_id, "centroid_lon": longitude, "centroid_lat": latitude, "association_status": "multi_view",
            "floors": floors, "_payload": data, "_geometry": square(longitude, latitude)}


class TaxonomyShareTests(unittest.TestCase):
    def test_an_uncertain_structure_is_split_by_the_product_of_its_shares(self):
        shares = taxonomy_shares(payload({"CR": 0.6, "MUR": 0.4}, {"LFINF": 0.75, "LWAL": 0.25}, 5))

        self.assertEqual([taxonomy for taxonomy, _, _ in shares], ["CR/LFINF/HEX:5", "MUR/LFINF/HEX:5", "CR/LWAL/HEX:5", "MUR/LWAL/HEX:5"])
        self.assertAlmostEqual(shares[0][1], 0.45)
        self.assertAlmostEqual(sum(share for _, share, _ in shares), 1.0)
        self.assertEqual(shares[0][2], "vote_share")

    def test_small_shares_are_dropped_and_the_rest_renormalized(self):
        shares = taxonomy_shares(payload({"CR": 0.95, "S": 0.05}, {"LFM": 1.0}, 3))

        self.assertEqual(shares, [("CR/LFM/HEX:3", 1.0, "vote_share")])

    def test_top_mode_keeps_only_the_most_likely_taxonomy(self):
        self.assertEqual([item[0] for item in taxonomy_shares(payload({"CR": 0.6, "MUR": 0.4}, {"LFINF": 1.0}), "top")], ["CR/LFINF/H99"])

    def test_abstentions_and_missing_attributes_are_the_gem_unknown_codes(self):
        self.assertEqual(taxonomy_shares(None), [("MAT99/L99/H99", 1.0, "abstained")])
        self.assertEqual(taxonomy_shares(payload({"CR": 0.5}, {"LWAL": 0.5}, 4, abstained=("gem_material", "floors")))[0][0], "MAT99/LWAL/H99")

    def test_joint_shares_are_used_instead_of_the_product_of_the_attributes(self):
        data = payload({"CR": 0.5, "MUR": 0.5}, {"LFINF": 0.5, "LWAL": 0.5}, 5)
        data["run"] = {"joint": [{"material": "CR", "llrs": "LFINF", "share": 0.5}, {"material": "MUR", "llrs": "LWAL", "share": 0.3},
                                 {"material": "other", "llrs": "other", "share": 0.2}]}

        self.assertEqual([(taxonomy, round(share, 6)) for taxonomy, share, _ in taxonomy_shares(data)],
                         [("CR/LFINF/HEX:5", 0.5), ("MUR/LWAL/HEX:5", 0.3), ("MAT99/L99/HEX:5", 0.2)])

    def test_unknown_modes_are_rejected(self):
        with self.assertRaises(ValueError):
            taxonomy_shares(None, "median")


class ExposureFileTests(unittest.TestCase):
    def test_the_model_names_its_asset_file_and_every_building_sums_to_one(self):
        rows = [row("way/1", payload({"CR": 0.6, "MUR": 0.4}, {"LFINF": 1.0}, 5)), row("way/2/part-2", None)]

        files, summary = exposure_files(rows, "city", "vlm_test")

        model = ElementTree.fromstring(files[MODEL_FILE])
        exposure = model.find(f"{{{NRML_NAMESPACE}}}exposureModel")
        self.assertEqual(exposure.get("category"), "buildings")
        self.assertEqual(exposure.find(f"{{{NRML_NAMESPACE}}}assets").text, ASSETS_FILE)
        self.assertIsNone(exposure.find(f"{{{NRML_NAMESPACE}}}conversions"))
        assets = list(csv.DictReader(io.StringIO(files[ASSETS_FILE].decode("utf-8"))))
        self.assertEqual([asset["id"] for asset in assets], ["way_1-t1", "way_1-t2", "way_2_part-2"])
        self.assertAlmostEqual(sum(float(asset["number"]) for asset in assets if asset["osm_id"] == "way/1"), 1.0)
        self.assertEqual((summary["buildings"], summary["assets"], summary["split_buildings"], summary["unknown_structure"]), (2, 3, 1, 1))

    def test_a_replacement_cost_prices_floor_area_and_leaves_out_unknown_storeys(self):
        rows = [row("way/1", payload({"CR": 1.0}, {"LFINF": 1.0}, 4), floors=4), row("way/2", payload({"CR": 1.0}, {"LFINF": 1.0}))]

        files, summary = exposure_files(rows, "city", "merged", replacement_cost_per_m2=1000.0)

        assets = list(csv.DictReader(io.StringIO(files[ASSETS_FILE].decode("utf-8"))))
        self.assertEqual(len(assets), 1)
        expected = footprint_area_m2(rows[0]["_geometry"]) * 4 * 1000.0
        self.assertAlmostEqual(float(assets[0]["structural"]), expected, delta=0.01)
        self.assertEqual(summary["without_storeys_or_area"], 1)
        self.assertIn(b'costType name="structural" type="aggregated" unit="EUR"', files[MODEL_FILE])

    def test_footprint_area_is_geodesic(self):
        # 0.0001 degrees is about 11.1 m north-south and 8.5 m east-west at 40 degrees north.
        self.assertAlmostEqual(footprint_area_m2(square(-3.69, 40.42)), 11.1 * 8.48, delta=2.0)
        self.assertIsNone(footprint_area_m2({"type": "Polygon", "coordinates": []}))

    def test_asset_ids_are_plain_identifiers(self):
        self.assertEqual(asset_id("relation/12/part-3", 0, 1), "relation_12_part-3")
        self.assertEqual(asset_id("way/7", 1, 2), "way_7-t2")


if __name__ == "__main__":
    unittest.main()
