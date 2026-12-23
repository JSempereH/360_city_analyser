"""Drive-wide pose correction: synthetic streets, and what an enabled correction changes in a dataset."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from shapely.geometry import box

from city_analyser import building_analysis
from city_analyser.analysis_cache import analysis_input_sha256
from city_analyser.pose_corrections import VERSION, pose_correction, recorded_pose
from city_analyser.sequence_pose import (
    AZIMUTHS,
    Walls,
    correct_sequence,
    known_height,
    observed_profile,
    roof_profile,
)
from tests.test_batch_resilience import Harness, _dataset, run

CAMERA_M = 2.0


def synthetic_drive(seed, gps_sigma=3.0, hidden=0.25, blocks=4, open_sky=False):
    """Streets around square blocks: true poses, noisy poses, observed profiles, and walls with satellite-like heights."""
    rng = np.random.default_rng(seed)
    polygons, heights = [], []
    side, street = 60.0, 14.0
    for i in range(blocks):
        for j in range(blocks):
            x0, y0 = i * (side + street), j * (side + street)
            for south in (True, False):
                x = x0
                while x < x0 + side - 6:
                    width, depth = min(rng.uniform(9, 22), x0 + side - x), rng.uniform(14, 24)
                    y = y0 if south else y0 + side - depth
                    polygons.append(box(x, y, x + width, y + depth))
                    heights.append(3.1 * rng.integers(1, 9) + rng.uniform(0, 1.5))
                    x += width
    heights = np.array(heights)
    satellite = np.maximum(0.92 * heights - 0.5 + rng.normal(0, 5.0, len(heights)), 2.5)
    relative = ((np.arange(AZIMUTHS) + 0.5) / AZIMUTHS - 0.5) * 360
    true_walls, runs = Walls.of(polygons, heights), []
    for j in range(blocks + 1):
        error, turn = rng.normal(0, gps_sigma, 2), rng.normal(0, 1.5)
        true, noisy, observed = [], [], []
        for x in np.arange(0, blocks * (side + street), 5.0):
            error = 0.98 * error + rng.normal(0, 0.2 * gps_sigma, 2)
            pose = np.array([x, j * (side + street) - street / 2, 90 + rng.normal(0, 0.5)])
            profile = roof_profile(true_walls.near(pose[:2], 80), pose[None, :2], pose[2] + relative, CAMERA_M)[0]
            profile = np.where(profile > 0, profile + rng.normal(0, 0.5, AZIMUTHS), 0.0 if open_sky else np.nan)
            for _ in range(int(hidden * AZIMUTHS / 10)):
                start = rng.integers(0, AZIMUTHS)
                profile[np.arange(start, start + 10) % AZIMUTHS] = np.nan
            true.append(pose)
            noisy.append(pose + (*error, turn + rng.normal(0, 0.5)))
            observed.append(profile)
        runs.append((np.array(true), np.array(noisy), np.array(observed)))
    return Walls.of(polygons, satellite), runs


def errors(poses, true):
    return np.hypot(*(poses - true)[:, :2].T)


class SyntheticDriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.walls, runs = synthetic_drive(0, blocks=3)
        cls.true, cls.noisy, cls.observed = (np.concatenate(parts) for parts in zip(*runs))
        cls.corrected, cls.decisions = correct_sequence(cls.walls, cls.noisy, cls.observed, CAMERA_M)

    def test_corrected_panoramas_move_toward_their_street(self):
        moved = (self.corrected != self.noisy).any(axis=1)
        self.assertGreater(moved.mean(), 0.1)  # most windows abstain: heights are off by 5 m here
        before, after = np.median(errors(self.noisy, self.true)[moved]), np.median(errors(self.corrected, self.true)[moved])
        self.assertLess(after, 0.5 * before)

    def test_only_panoramas_in_an_accepted_window_move(self):
        inside = np.zeros(len(self.noisy), dtype=bool)
        for decision in self.decisions:
            if decision["reason"] == "accepted":
                inside[decision["frames"][0]:decision["frames"][1] + 1] = True
        self.assertTrue(0 < inside.sum() < len(inside))
        self.assertTrue(np.array_equal((self.corrected != self.noisy).any(axis=1), inside))

    def test_a_drive_placed_on_the_wrong_streets_is_refused(self):
        _, decisions = correct_sequence(self.walls, self.true + (60, 45, 0), self.observed, CAMERA_M)
        self.assertEqual([item for item in decisions if item["reason"] == "accepted"], [])

    def test_without_recorded_heights_nothing_moves(self):
        unknown = Walls(self.walls.start, self.walls.end, np.full(len(self.walls.height), np.nan))
        corrected, decisions = correct_sequence(unknown, self.noisy[:24], self.observed[:24], CAMERA_M)
        self.assertTrue(np.array_equal(corrected, self.noisy[:24]))
        self.assertEqual({item["reason"] for item in decisions}, {"too_little_known_roof_line"})


class ProfileTests(unittest.TestCase):
    def test_an_unknown_roof_hides_only_what_it_could_rise_above(self):
        near, far = box(-50, 5, 50, 10), box(-50, 30, 50, 40)
        north, position = np.array([0.0]), np.zeros((1, 2))
        self.assertTrue(np.isnan(roof_profile(Walls.of([near], [None]), position, north, 1.7)[0, 0]))
        self.assertTrue(np.isnan(roof_profile(Walls.of([near, far], [5, None]), position, north, 1.7)[0, 0]))
        self.assertAlmostEqual(roof_profile(Walls.of([near, far], [21.7, None]), position, north, 1.7)[0, 0], np.degrees(np.arctan(4)))

    def test_missing_osm_heights_are_not_replaced_by_the_drawing_default(self):
        self.assertEqual(known_height({"building": "yes"}, None), (None, "unknown"))
        self.assertEqual(known_height({"building": "yes", "height": "12"}, None), (12, "osm_height"))
        self.assertEqual(known_height({"building": "yes", "height": "12"}, 9.5), (9.5, "given"))

    def test_open_sky_is_seen_and_a_tree_over_the_roof_is_not_a_roof_line(self):
        instances, building, tree = (np.zeros((180, 360), dtype=int) for _ in range(3))
        instances[60:100, :180] = building[60:100, :180] = 1
        tree[40:62, 90:180] = 1
        profile = observed_profile(instances, None, building > 0, tree > 0)
        self.assertTrue(np.allclose(profile[:44], 30, atol=1))
        self.assertTrue(np.isnan(profile[46:89]).all())
        self.assertTrue((profile[91:] == 0).all())
        self.assertTrue(np.isnan(observed_profile(instances, None)[91:]).all())

    def test_a_tilted_camera_is_leveled_in_azimuth_too(self):
        # A level 40 degree roof line to the right, seen by a camera tilted 20 degrees sideways.
        up = (float(np.sin(np.radians(20))), float(np.cos(np.radians(20))), 0.0)
        from city_analyser.panorama_geometry import level_matrix, pixel_directions
        rows, columns = np.mgrid[0:360, 0:720]
        level = pixel_directions(rows, columns, 720, 360) @ level_matrix(up)
        azimuth, elevation = np.degrees(np.arctan2(level[..., 0], level[..., 2])), np.degrees(np.arcsin(level[..., 1]))
        profile = observed_profile(((azimuth > 30) & (azimuth < 60) & (elevation < 40) & (elevation > -10)).astype(int), up)
        centers = ((np.arange(AZIMUTHS) + 0.5) / AZIMUTHS - 0.5) * 360
        self.assertTrue(np.allclose(profile[(centers > 35) & (centers < 55)], 40, atol=1.5))
        self.assertTrue(np.isnan(profile[(centers > 75) | (centers < 15)]).all())


class DatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.images = _dataset(self.root)

    def write(self, enabled, **changes):
        entry = {"coordinates": [4.90005, 52.30002], "heading_deg": 3.0, "recorded": recorded_pose(self.images[0]), **changes}
        (self.root / "set" / "sequence-pose.json").write_text(json.dumps({"version": VERSION, "enabled": enabled, "poses": {"0": entry}}))

    def test_only_the_moved_panorama_is_associated_again_and_the_manifest_never_changes(self):
        manifest = (self.root / "set" / "manifest.json").read_bytes()
        run(self.root, Harness())
        for enabled, expected in ((False, []), (True, ["0"]), (True, []), (False, ["0"])):
            self.write(enabled)
            harness = Harness()
            run(self.root, harness)
            self.assertEqual(harness.associated, expected)
        self.assertEqual((self.root / "set" / "manifest.json").read_bytes(), manifest)

    def test_the_fingerprint_changes_only_for_a_panorama_with_an_enabled_correction(self):
        before = [analysis_input_sha256(self.root, "set", image, {}) for image in self.images]
        self.write(False)
        self.assertEqual([analysis_input_sha256(self.root, "set", image, {}) for image in self.images], before)
        self.write(True)
        after = [analysis_input_sha256(self.root, "set", image, {}) for image in self.images]
        self.assertEqual([one == other for one, other in zip(before, after)], [False, True, True, True])

    def test_a_correction_of_another_recorded_pose_is_ignored_and_a_broken_file_is_an_error(self):
        self.write(True, recorded={"coordinates": [4.8, 52.3], "heading_deg": 0})
        self.assertIsNone(pose_correction(self.root, "set", self.images[0]))
        (self.root / "set" / "sequence-pose.json").write_text("{")
        with self.assertRaises(ValueError):
            pose_correction(self.root, "set", self.images[0])

    def test_the_association_starts_from_the_correction_and_records_it(self):
        class Reached(Exception):
            pass

        inputs = building_analysis.panorama_inputs(self.root, "set", self.images[0])
        perception = building_analysis.Perception(np.zeros((8, 16), np.uint8), np.zeros((8, 16), np.uint8), "m", None, "cpu", None, [])
        for enabled, expected in ((False, (52.3, 4.9, 0.0)), (True, (52.30002, 4.90005, 3.0))):
            self.write(enabled)
            with mock.patch.object(building_analysis, "refine_camera_pose", side_effect=Reached) as refine, self.assertRaises(Reached):
                building_analysis.associate_panorama(self.root, "set", self.images[0], inputs, perception, [], lambda message: None)
            self.assertEqual(refine.call_args.args[2:5], expected)


if __name__ == "__main__":
    unittest.main()
