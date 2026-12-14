import math
import unittest

import numpy as np

from city_analyser import panorama_geometry
from city_analyser.attributes import geometry


def facade_mask(width, height, columns, distance_m, height_m, camera_m):
    """A level panorama mask of a wall ``distance_m`` away (same distance in every column, for simplicity)."""
    mask = np.zeros((height, width), dtype=bool)
    top = math.atan2(height_m - camera_m, distance_m)
    base = -math.atan2(camera_m, distance_m)
    first = int(math.ceil((0.5 - top / math.pi) * height - 0.5))
    last = int(math.floor((0.5 - base / math.pi) * height - 0.5))
    mask[first:last + 1, columns] = True
    return mask


class GroundLineHeightTests(unittest.TestCase):
    width, height = 2048, 1024

    def measure(self, mask, wall_distance, level=np.eye(3)):
        item = geometry.facade_columns(mask, None, wall_distance, level)
        assert item is not None
        return item

    def test_ground_line_recovers_the_height_without_the_osm_distance(self):
        columns = np.arange(900, 1000)
        mask = facade_mask(self.width, self.height, columns, 9.0, 16.0, 2.0)
        # The OSM distance is 50 % too long (a bad GPS fix): only the camera height estimate uses it.
        wall_distance = np.full(self.width, np.inf)
        wall_distance[columns] = 13.5
        item = self.measure(mask, wall_distance)
        view = geometry.view_height("pano", item, 2.0, True)

        self.assertAlmostEqual(view.height_m, 16.0, delta=0.4)
        self.assertAlmostEqual(view.pose_distance_ratio, 1.5, delta=0.05)
        # The OSM-distance height inherits the 50 % distance error.
        self.assertGreater(view.osm_height_m, 21.0)

    def test_camera_height_is_the_median_over_columns_and_bounded(self):
        columns = np.arange(100, 160)
        mask = facade_mask(self.width, self.height, columns, 8.0, 12.0, 2.4)
        wall_distance = np.full(self.width, np.inf)
        wall_distance[columns] = 8.0
        item = self.measure(mask, wall_distance)

        camera_m, measured = geometry.camera_height([item])
        self.assertTrue(measured)
        self.assertAlmostEqual(camera_m, 2.4, delta=0.1)
        self.assertEqual(geometry.camera_height([]), (geometry.CAMERA_HEIGHT_M, False))

    def test_a_tilted_camera_is_leveled_before_measuring(self):
        columns = np.arange(1000, 1100)
        level_mask = facade_mask(self.width, self.height, columns, 10.0, 15.0, 2.0)
        tilt = math.radians(8)
        up = (0.0, math.cos(tilt), math.sin(tilt))
        level = panorama_geometry.level_matrix(up)
        # Resample the level mask into the tilted camera's frame, as wall_rendering.leveled does.
        rows, cols = np.mgrid[0:self.height, 0:self.width]
        leveled = panorama_geometry.pixel_directions(rows, cols, self.width, self.height) @ level
        source_columns = np.floor((np.arctan2(leveled[..., 0], leveled[..., 2]) / (2 * math.pi) + 0.5) * self.width).astype(int) % self.width
        source_rows = np.clip(np.floor((0.5 - np.arcsin(np.clip(leveled[..., 1], -1, 1)) / math.pi) * self.height).astype(int), 0, self.height - 1)
        tilted_mask = level_mask[source_rows, source_columns]
        wall_distance = np.full(self.width, 10.0)

        tilted = geometry.view_height("pano", self.measure(tilted_mask, wall_distance, level), 2.0, True)
        unleveled = self.measure(tilted_mask, wall_distance)
        self.assertAlmostEqual(tilted.height_m, 15.0, delta=0.6)
        self.assertGreater(abs(geometry.view_height("pano", unleveled, 2.0, True).height_m - 15.0), 2.0)

    def test_a_cut_roof_line_or_a_base_above_the_horizon_is_not_measured(self):
        columns = np.arange(0, 40)
        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[0:600, columns] = True  # reaches the top row: the roof line is cut
        self.assertIsNone(geometry.facade_columns(mask, None, np.full(self.width, 10.0), np.eye(3)))
        mask[:] = False
        mask[200:500, columns] = True  # base above the horizon: an overhang, no ground line
        self.assertIsNone(geometry.facade_columns(mask, None, np.full(self.width, 10.0), np.eye(3)))

    def test_views_that_disagree_make_the_building_abstain(self):
        def view(height_m):
            return geometry.ViewHeight("pano", height_m, 1.0, 50, 2.0, True, 10.0, 1.0, height_m)

        agreed = geometry.building_geometry("way/1", [view(15.0), view(16.0), view(15.5)], [])
        floors = agreed.predictions["floors"]
        assert isinstance(floors, geometry.NumericPrediction)
        self.assertFalse(floors.abstained)
        self.assertEqual(floors.value, geometry.floors_from_height(15.5))
        split = geometry.building_geometry("way/1", [view(8.0), view(30.0)], [])
        self.assertTrue(split.predictions["floors"].abstained)
        self.assertTrue(geometry.building_geometry("way/1", [], []).predictions["height_m"].abstained)


class StoreyPeriodTests(unittest.TestCase):
    def test_the_autocorrelation_finds_the_storey_height_of_a_regular_facade(self):
        step = geometry.ORTHO_STEP_M
        up = np.arange(20.0, 0, -step)
        # Dark window bands 1.4 m tall every 3.3 m above a 4 m ground storey.
        rows = np.where(((up - 4.0) % 3.3 < 1.4) & (up > 4.0), 60.0, 200.0)
        ortho = np.repeat(rows[:, None], 80, axis=1)
        found = geometry.storey_period(ortho, np.ones_like(ortho, dtype=bool))
        assert found is not None
        period, peak = found

        self.assertAlmostEqual(period, 3.3, delta=0.1)
        self.assertGreater(peak, 0.5)

    def test_a_facade_without_rhythm_gives_no_storey_height(self):
        rng = np.random.default_rng(1)
        ortho = rng.normal(128, 30, size=(200, 80))
        self.assertIsNone(geometry.storey_period(ortho, np.ones_like(ortho, dtype=bool)))


if __name__ == "__main__":
    unittest.main()


class CardRankTests(unittest.TestCase):
    def test_a_model_answer_wins_over_the_measurement_which_fills_in_alone(self):
        import tempfile
        from pathlib import Path

        from city_analyser.attributes.card import building_card
        from city_analyser.attributes.cli import write_attributes
        from city_analyser.attributes.models import (
            BuildingAttributes,
            NumericPrediction,
        )

        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            measured = geometry.building_geometry("way/1", [geometry.ViewHeight("pano", 15.4, 1.0, 50, 2.0, True, 10.0, 1.0, 15.4)], [])
            write_attributes(dataset, measured)
            card = building_card(dataset, "test", "way/1")
            assert card is not None
            self.assertEqual(card["attributes"]["floors"]["provider"], geometry.PROVIDER)

            write_attributes(dataset, BuildingAttributes("way/1", "vlm:test", {"floors": NumericPrediction("floors", 6.0, 0.0, "vlm")}))
            card = building_card(dataset, "test", "way/1")
            assert card is not None
            self.assertEqual(card["attributes"]["floors"]["provider"], "vlm:test")
            self.assertEqual([other["provider"] for other in card["attributes"]["floors"]["others"]], [geometry.PROVIDER])


class WindowStoreyTests(unittest.TestCase):
    step = geometry.WINDOW_STEP_M

    def detections(self, top_m, centers_m, columns=(1.0, 4.0, 7.0), height_m=1.4, width_m=1.0, label="window"):
        """Detections in orthophoto pixels, one per column at each center height."""
        found = []
        for center in centers_m:
            for column in columns:
                y0 = (top_m - center - height_m / 2) / self.step
                x0 = column / self.step
                found.append(((x0, y0, x0 + width_m / self.step, y0 + height_m / self.step), label, 0.5))
        return found

    def openings(self, top_m, detections):
        return geometry.window_detections(detections, (int(10 / self.step), int(top_m / self.step)), top_m)

    def test_rows_give_the_storeys_even_with_a_missed_row_and_an_undetected_ground_floor(self):
        top = 20.0
        # Upper storeys every 3.2 m above a 4 m ground floor; the row at 12.0 m is missed.
        found = self.detections(top, [5.6, 8.8, 15.2, 18.4])
        found.append(((0, 0, 9 / self.step, 19 / self.step), "window", 0.4))  # a box around the whole facade
        openings = self.openings(top, found)
        self.assertEqual(len(openings), 12)
        for method in ("kde", "gap"):
            result = geometry.window_storeys(openings, method)
            assert result is not None
            self.assertEqual(result["floors"], 6, method)
            self.assertAlmostEqual(result["storey_m"], 3.2, delta=0.1)

    def test_a_street_door_marks_the_ground_storey_and_a_balcony_door_is_a_window(self):
        top = 15.0
        found = self.detections(top, [5.6, 8.8, 12.0]) + self.detections(top, [1.2], columns=(2.0,), height_m=2.2, label="door")
        found += self.detections(top, [12.2], columns=(9.0,), height_m=2.2, label="door")
        kinds = sorted(opening["kind"] for opening in self.openings(top, found))
        self.assertEqual(kinds.count("door"), 1)
        result = geometry.window_storeys(self.openings(top, found))
        assert result is not None
        self.assertEqual(result["floors"], 4)

    def test_too_few_windows_or_no_rhythm_gives_nothing(self):
        top = 12.0
        self.assertIsNone(geometry.window_storeys(self.openings(top, self.detections(top, [6.0], columns=(1.0, 3.0)))))
        # Two rows 7 m apart: no gap in the storey range.
        self.assertIsNone(geometry.window_storeys(self.openings(top, self.detections(top, [2.0, 9.0]))))
        # Rows of single windows (a skewed wall, scattered false boxes) are not a facade's rhythm.
        self.assertIsNone(geometry.window_storeys(self.openings(top, self.detections(top, [2.4, 5.6, 8.8], columns=(1.0,)))))

    def test_rows_far_above_the_facade_belong_to_another_surface(self):
        top = 40.0
        # Four storeys, then windows of a taller building behind, 12 m above the last row.
        openings = self.openings(top, self.detections(top, [5.6, 8.8, 12.0, 15.2, 27.2, 30.4]))
        result = geometry.window_storeys(openings)
        assert result is not None
        self.assertEqual(result["floors"], 5)
        self.assertEqual(result["rows"][-1], 15.2)

    def test_strips_find_every_opening_once(self):
        top = 30.0
        truth = self.detections(top, [5.6, 8.8, 12.0, 15.2, 18.4, 21.6, 24.8])
        # Each pixel row holds its own index, so the fake detector knows where its strip sits in the orthophoto.
        rows = np.arange(int(top / self.step))
        image = np.repeat(np.repeat((rows % 256)[:, None, None], int(10 / self.step), axis=1), 3, axis=2).astype(np.uint8)
        image[..., 1] = (rows // 256)[:, None]

        def clipped(strip_image):
            """The openings that intersect the strip, cut at its edges as a real detector would see them."""
            begin = int(strip_image[0, 0, 0]) + 256 * int(strip_image[0, 0, 1])
            end = begin + strip_image.shape[0]
            return [((x0, max(y0, begin) - begin, x1, min(y1, end) - begin), label, score)
                    for (x0, y0, x1, y1), label, score in truth if y1 > begin and y0 < end]

        found = geometry.strip_detections(clipped, image)
        self.assertEqual(len(found), len(truth))
        self.assertEqual(sorted(box for box, _, _ in found), sorted(box for box, _, _ in truth))

    def test_the_orthophoto_reaches_above_a_low_measured_height(self):
        start, end = np.array([-5.0, 10.0]), np.array([5.0, 10.0])
        top = geometry.orthophoto_top(start, end, 1.7, 9.0)
        self.assertGreater(top, 30.0)  # a wall 10 m away is visible up to about 33 m at 72 degrees
        self.assertEqual(geometry.orthophoto_top(start * 5, end * 5, 1.7, 9.0), geometry.WINDOW_MAX_TOP_M)
        self.assertEqual(geometry.orthophoto_top(start * 0.2, end * 0.2, 1.7, 9.0), 11.0)


class DepthCutTests(unittest.TestCase):
    rows = np.arange(400)
    # Elevation from -30 degrees at the bottom row to +70 at the top: a wall's disparity follows cos(e).
    cos_elevation = np.cos(np.radians(70 - rows / 400 * 100))
    inside = (rows >= 50) & (rows < 380)

    def test_a_farther_surface_above_the_facade_cuts_the_column(self):
        disparity = np.where(self.rows >= 120, 0.1 + self.cos_elevation, 0.1 + 0.5 * self.cos_elevation)
        self.assertEqual(geometry.disparity_cut(disparity, self.inside, self.cos_elevation), 120)

    def test_a_wall_seen_steeply_or_crossed_by_a_cable_is_not_cut(self):
        disparity = 0.1 + self.cos_elevation  # falls a lot toward the top, but along the wall's own profile
        self.assertIsNone(geometry.disparity_cut(disparity, self.inside, self.cos_elevation))
        cable = disparity.copy()
        cable[150:156] *= 0.4
        self.assertIsNone(geometry.disparity_cut(cable, self.inside, self.cos_elevation))
