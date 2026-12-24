import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from city_analyser.panorama_geometry import level_matrix
from city_analyser.panoramax import camera_up
from evaluation.compare_sources import compare, pairs
from evaluation.panorama_angles import bearings, measured_up, summary


def record(identifier, longitude, heading, **values):
    point = {"type": "Point", "coordinates": [longitude, 48.826]}
    return {"id": identifier, "geometry": point, "selected_geometry": point, "computed_compass_angle_deg": heading, "camera_up": [0.0, 1.0, 0.0],
            "local_file": f"images/{identifier}.jpg", "creator": {"username": "u"}, "width": 2048, "original_width": 5760, **values}


class CompareSourcesTests(unittest.TestCase):
    def test_photos_pair_by_original_gps_and_ambiguous_places_are_left_out(self):
        first = [record("1", 2.35, 10.0), record("2", 2.36, 10.0), record("3", 2.36, 10.0)]
        second = [record("a", 2.35, 12.0), record("b", 2.36, 12.0)]
        self.assertEqual([(a["id"], b["id"]) for a, b in pairs(first, second)], [("1", "a")])

    def test_table_scores_both_sources_on_the_same_buildings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, images, floors in (
                ("m", [record("1", 2.35, 359.0, heading_source="platform_computed")], {"way/1": 5, "way/2": 3}),
                ("p", [record("a", 2.35, 3.0, source="panoramax", license="etalab-2.0", heading_source="recorded")], {"way/1": 8}),
            ):
                for folder in ("images", "analysis", "groundtruth"):
                    (root / name / folder).mkdir(parents=True)
                (root / name / "manifest.json").write_text(json.dumps({"query": {}, "images": images}))
                (root / name / images[0]["local_file"]).write_bytes(b"x" * 1000)
                (root / name / "analysis" / f"{images[0]['id']}.json").write_text(json.dumps({
                    "refined_pose": {"facade_iou": 0.5, "accepted": True}, "building_ids": {"1": {"osm_id": "way/1"}, "2": {"osm_id": "way/2"}},
                }))
                (root / name / "groundtruth" / "bdnb.json").write_text(json.dumps({"buildings": {"way/1": {"floors": 5}, "way/2": {"floors": 3}}}))
                for building, value in floors.items():
                    target = root / name / "attributes" / building
                    target.mkdir(parents=True)
                    (target / "attributes-image-geometry.json").write_text(json.dumps({"attributes": {"floors": {"value": value}}}))
            text = compare(root, ["m", "p"], "bdnb", True)
        self.assertIn("| heading used (deg) | 1 | 4.0 | 4.0 |", text)  # across north
        self.assertIn("Panoramax contributors, etalab-2.0", text)
        self.assertIn("buildings both match | 2/2 measured, MAE 0.0, 100% within one | 1/2 measured, MAE 3.0, 0% within one |", text)
        self.assertIn("buildings both measure | 1/1 measured, MAE 0.0, 100% within one | 1/1 measured, MAE 3.0, 0% within one |", text)


class PanoramaAnglesTests(unittest.TestCase):
    def test_tilt_is_recovered_from_vertical_edges(self):
        # Synthetic: vertical stripes all around, seen by a camera pitched down 10 degrees with its right side 4 degrees down.
        up = camera_up(-10.0, 4.0)
        width, height = 1024, 512
        columns, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        level = bearings(columns, rows, width, height) @ level_matrix(tuple(up))
        gray = 127.0 * (1.0 + np.sin(20.0 * np.arctan2(level[..., 0], level[..., 2])))  # smooth, so edges keep their direction
        found = measured_up(gray.astype(np.float32))
        self.assertLess(math.degrees(math.acos(min(1.0, float(np.dot(found, up))))), 1.0)

    def test_summary_tells_the_right_signs_from_the_wrong_ones(self):
        rows = [{"up": camera_up(-10.0, 4.0), "recorded_up": camera_up(-10.0, 4.0), "heading_error": 2.0}] * 3
        tilt, heading = summary(rows)
        self.assertIn("0.0 deg as recorded, 7.9 with roll reversed, 20.0 with pitch reversed", tilt)
        self.assertIn("median +2.0 deg", heading)


if __name__ == "__main__":
    unittest.main()
