import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from city_analyser import (
    building_analysis,
    facade_geometry,
    osm_footprints,
    pose_search,
    wall_rendering,
)
from city_analyser.analysis_cache import analysis_input_sha256, file_sha256
from city_analyser.building_analysis import (
    ANALYSIS_VERSION,
    _assign_buildings_detailed,
    _sfm_depth_conflicts,
    _sfm_depth_samples,
    _sfm_depth_samples_from_payload,
    analysis_configuration,
    load_analysis,
    publish_analysis_artifacts,
)
from city_analyser.osm_footprints import (
    _feature_from_osm,
    _features_from_osm_elements,
    building_height,
    building_height_source,
    facade_bottom_height,
    facade_render_height,
)
from city_analyser.panorama_geometry import perspective_tile
from city_analyser.semantic_segmentation import (
    _segmentation_tile_size,
    segmentation_minimum_confidence,
)
from tests.helpers import osm_square


def shared_by_one_edge(scene, feature_index, start, end):
    """The party-wall test of facade_geometry.shared_wall_edges, one edge against all others without the tree."""
    direction = end - start
    length = float(np.hypot(*direction))
    if length < facade_geometry.MINIMUM_FACING_DISTANCE_M:
        return False
    others = scene.edge_feature != feature_index
    first = scene.starts[others] - start
    second = scene.ends[others] - start
    first_offset = np.abs(first[:, 0] * direction[1] - first[:, 1] * direction[0]) / length
    second_offset = np.abs(second[:, 0] * direction[1] - second[:, 1] * direction[0]) / length
    collinear = np.maximum(first_offset, second_offset) <= facade_geometry.SHARED_WALL_TOLERANCE_M
    first_projection = first @ direction / length
    second_projection = second @ direction / length
    overlap = np.maximum(
        0.0,
        np.minimum(length, np.maximum(first_projection, second_projection))
        - np.maximum(0.0, np.minimum(first_projection, second_projection)),
    )
    return bool(np.any(collinear & (overlap >= length - facade_geometry.SHARED_WALL_TOLERANCE_M)))


class BuildingAnalysisTests(unittest.TestCase):
    def test_analysis_cache_is_invalidated_when_sfm_input_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "sample"
            (dataset_dir / "images").mkdir(parents=True)
            image_path = dataset_dir / "images" / "123.jpg"
            Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(image_path)
            image = {"id": "123", "local_file": "images/123.jpg", "computed_compass_angle_deg": 10, "computed_geometry": {"type": "Point", "coordinates": [4.9, 52.3]}}
            (dataset_dir / "manifest.json").write_text(json.dumps({"images": [image]}), encoding="utf-8")
            metadata = {
                "version": ANALYSIS_VERSION, "image_id": "123", "sfm_input_sha256": None,
                "input_sha256": analysis_input_sha256(root, "sample", image, analysis_configuration()), "width": 2, "height": 2,
            }
            mask = Image.fromarray(np.zeros((2, 2), dtype=np.uint16))
            import io
            output = io.BytesIO()
            mask.save(output, format="PNG")
            metadata = publish_analysis_artifacts(root, "sample", "123", metadata, output.getvalue(), output.getvalue())

            self.assertEqual(load_analysis(root, "sample", "123"), metadata)
            (dataset_dir / "analysis" / "123-ids.png").write_bytes(b"corrupt")
            self.assertIsNone(load_analysis(root, "sample", "123"))
            metadata = publish_analysis_artifacts(root, "sample", "123", metadata, output.getvalue(), output.getvalue())
            analysis_dir = dataset_dir / "analysis"
            (analysis_dir / "123-sfm.json").write_text(json.dumps({"version": 3, "depth_samples": []}), encoding="utf-8")
            self.assertIsNone(load_analysis(root, "sample", "123"))

    def test_analysis_cache_is_invalidated_when_panorama_bytes_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "sample"
            (dataset_dir / "images").mkdir(parents=True)
            image_path = dataset_dir / "images" / "123.jpg"
            Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(image_path)
            image = {"id": "123", "local_file": "images/123.jpg", "computed_compass_angle_deg": 10, "computed_geometry": {"type": "Point", "coordinates": [4.9, 52.3]}}
            (dataset_dir / "manifest.json").write_text(json.dumps({"images": [image]}), encoding="utf-8")
            metadata = {
                "version": ANALYSIS_VERSION, "image_id": "123", "sfm_input_sha256": None,
                "input_sha256": analysis_input_sha256(root, "sample", image, analysis_configuration()), "width": 2, "height": 2,
            }
            import io
            output = io.BytesIO()
            Image.fromarray(np.zeros((2, 2), dtype=np.uint16)).save(output, format="PNG")
            publish_analysis_artifacts(root, "sample", "123", metadata, output.getvalue(), output.getvalue())

            Image.fromarray(np.ones((256, 512, 3), dtype=np.uint8)).save(image_path)

            self.assertIsNone(load_analysis(root, "sample", "123"))

    def test_osm_feature_preserves_identifier_and_tags(self):
        feature = _feature_from_osm(
            {
                "type": "way",
                "id": 42,
                "tags": {"building": "apartments", "height": "18 m"},
                "geometry": [
                    {"lon": 4.8950, "lat": 52.3710},
                    {"lon": 4.8951, "lat": 52.3710},
                    {"lon": 4.8951, "lat": 52.3711},
                ],
            }
        )
        if feature is None:
            self.fail("Expected a valid OSM feature")

        self.assertEqual(feature["properties"]["osm_id"], "way/42")
        self.assertEqual(feature["properties"]["building"], "apartments")
        self.assertEqual(feature["geometry"]["coordinates"][0][0], feature["geometry"]["coordinates"][0][-1])

    def test_height_uses_explicit_value_then_levels_then_default(self):
        self.assertEqual(building_height({"height": "18 m", "building:levels": "2"}), 18.0)
        self.assertEqual(building_height({"building:levels": "4"}), 12.8)
        self.assertEqual(building_height({"building:levels": "1"}), 3.2)
        self.assertAlmostEqual(building_height({"height": "30 ft"}), 9.144)
        self.assertEqual(facade_bottom_height({"building:min_level": "2"}), 6.4)
        self.assertEqual(building_height({}), 10.0)

    def test_osm_multipolygon_preserves_holes_and_suppresses_member_ways(self):
        def path(points):
            return [{"lon": longitude, "lat": latitude} for longitude, latitude in points]

        outer = [(0, 0), (0.001, 0), (0.001, 0.001), (0, 0.001), (0, 0)]
        inner = [(0.0002, 0.0002), (0.0008, 0.0002), (0.0008, 0.0008), (0.0002, 0.0008), (0.0002, 0.0002)]
        features = _features_from_osm_elements([
            {"type": "way", "id": 10, "tags": {"building": "yes"}, "geometry": path(outer)},
            {"type": "way", "id": 11, "tags": {}, "geometry": path(inner)},
            {"type": "way", "id": 12, "tags": {"building": "no"}, "geometry": path(outer)},
            {"type": "relation", "id": 20, "tags": {"type": "multipolygon", "building": "apartments"}, "members": [
                {"type": "way", "ref": 10, "role": "outer", "geometry": path(outer)},
                {"type": "way", "ref": 11, "role": "inner", "geometry": path(inner)},
            ]},
        ])

        self.assertEqual([feature["properties"]["osm_id"] for feature in features], ["relation/20"])
        self.assertEqual(features[0]["geometry"]["type"], "Polygon")
        self.assertEqual(len(features[0]["geometry"]["coordinates"]), 2)

    def test_incomplete_relation_does_not_suppress_a_valid_member_building(self):
        geometry = [
            {"lon": 0, "lat": 0}, {"lon": 0.001, "lat": 0},
            {"lon": 0.001, "lat": 0.001}, {"lon": 0, "lat": 0},
        ]
        features = _features_from_osm_elements([
            {"type": "way", "id": 10, "tags": {"building": "yes"}, "geometry": geometry},
            {"type": "relation", "id": 20, "tags": {"type": "multipolygon", "building": "yes"}, "members": [
                {"type": "way", "ref": 10, "role": "outer", "geometry": geometry[:2]},
            ]},
        ])

        self.assertEqual([feature["properties"]["osm_id"] for feature in features], ["way/10"])

    def test_unused_relation_member_does_not_suppress_its_standalone_way(self):
        first = [
            {"lon": 0, "lat": 0}, {"lon": 0.001, "lat": 0},
            {"lon": 0.001, "lat": 0.001}, {"lon": 0, "lat": 0},
        ]
        second = [
            {"lon": 0.002, "lat": 0}, {"lon": 0.003, "lat": 0},
            {"lon": 0.003, "lat": 0.001}, {"lon": 0.002, "lat": 0},
        ]
        features = _features_from_osm_elements([
            {"type": "way", "id": 10, "tags": {"building": "yes"}, "geometry": first},
            {"type": "way", "id": 11, "tags": {"building": "yes"}, "geometry": second},
            {"type": "relation", "id": 20, "tags": {"type": "multipolygon", "building": "yes"}, "members": [
                {"type": "way", "ref": 10, "role": "outer", "geometry": first},
                {"type": "way", "ref": 11, "role": "outer", "geometry": second[:2]},
            ]},
        ])

        self.assertEqual([feature["properties"]["osm_id"] for feature in features], ["relation/20", "way/11"])

    def test_unknown_height_uses_a_tall_render_envelope_without_changing_reported_height(self):
        self.assertEqual(building_height_source({"height": "18"}), "height")
        self.assertEqual(building_height_source({"building:levels": "4"}), "levels")
        self.assertEqual(building_height_source({}), "default")
        self.assertEqual(facade_render_height({"building:levels": "4"}), 12.8)
        self.assertGreater(facade_render_height({}), building_height({}))

    def test_nearer_facade_blocks_a_farther_footprint_on_the_same_ray(self):
        near = osm_square(1, -0.00005, 0.0002, 0.00005, 0.0003, height="16")
        far = osm_square(2, -0.00002, 0.0005, 0.00002, 0.0007, height="16")
        buildings = np.ones((1024, 2048), dtype=bool)
        vegetation = np.zeros_like(buildings)

        metadata = _assign_buildings_detailed(buildings, vegetation, [near, far], 0, 0, 0)[2]

        self.assertIn("way/1", {item["osm_id"] for item in metadata.values()})
        self.assertNotIn("way/2", {item["osm_id"] for item in metadata.values()})

    def test_sparse_sfm_depth_marks_only_incompatible_facade_samples(self):
        depth_buffer = np.full((8, 8), 20.0, dtype=np.float32)
        known, foreground, background = _sfm_depth_conflicts(depth_buffer, [
            {"u": 0.5, "v": 0.5, "distance_m": 20.0},
            {"u": 0.25, "v": 0.5, "distance_m": 10.0},
            {"u": 0.75, "v": 0.5, "distance_m": 35.0},
        ])

        self.assertTrue(known[4, 4])
        self.assertFalse(foreground[4, 4])
        self.assertFalse(background[4, 4])
        self.assertTrue(foreground[4, 2])
        self.assertTrue(background[4, 6])

    def test_stale_sfm_depth_samples_are_not_consumed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "sample"
            (dataset_dir / "images").mkdir(parents=True)
            (dataset_dir / "analysis").mkdir()
            image = {"id": "123", "local_file": "images/123.jpg", "computed_compass_angle_deg": 10, "computed_geometry": {"type": "Point", "coordinates": [4.9, 52.3]}}
            Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(dataset_dir / image["local_file"])
            (dataset_dir / "manifest.json").write_text(json.dumps({"images": [image]}), encoding="utf-8")
            (dataset_dir / "analysis" / "123-sfm.json").write_text(json.dumps({
                "version": 3,
                "image_id": "123",
                "input_sha256": "stale",
                "depth_samples": [{"u": 0.5, "v": 0.5, "distance_m": 10, "track_length": 3, "reprojection_error_px": 1}],
            }), encoding="utf-8")

            self.assertEqual(_sfm_depth_samples(root, "sample", "123"), [])

    def test_validated_remote_sfm_payload_can_supply_depth(self):
        sample = {"u": 0.5, "v": 0.5, "distance_m": 10, "track_length": 3, "reprojection_error_px": 1}
        payload = {"version": 3, "image_id": "123", "depth_samples": [sample]}

        self.assertEqual(_sfm_depth_samples_from_payload(payload, "123"), [sample])
        self.assertEqual(_sfm_depth_samples_from_payload(payload, "other"), [])

    def test_upward_perspective_tile_samples_the_upper_panorama(self):
        panorama = np.zeros((100, 200, 3), dtype=np.uint8)
        _, _, horizon_rows = perspective_tile(panorama, 0, 0, 64, 84)
        _, _, upward_rows = perspective_tile(panorama, 0, np.deg2rad(45), 64, 84)

        self.assertLess(int(np.median(upward_rows)), int(np.median(horizon_rows)))

    def test_assigned_building_keeps_the_geometry_used_for_its_mask(self):
        feature = _feature_from_osm(
            {
                "type": "way",
                "id": 99,
                "tags": {"building": "yes", "height": "12"},
                "geometry": [
                    {"lon": -0.0001, "lat": 0.0001}, {"lon": 0.0001, "lat": 0.0001},
                    {"lon": 0.0001, "lat": 0.0003}, {"lon": -0.0001, "lat": 0.0003},
                ],
            }
        )
        if feature is None:
            self.fail("Expected a valid footprint")
        buildings = np.ones((512, 1024), dtype=bool)
        metadata = _assign_buildings_detailed(buildings, np.zeros_like(buildings), [feature], 0, 0, 0)[2]

        self.assertEqual(metadata["1"]["footprint_geometry"], feature["geometry"])

    def test_custom_segmentation_tile_size_is_bounded(self):
        previous = os.environ.get("BUILDING_ANALYSIS_TILE_SIZE")
        os.environ["BUILDING_ANALYSIS_TILE_SIZE"] = "320"
        try:
            self.assertEqual(_segmentation_tile_size("segformer"), 320)
            os.environ["BUILDING_ANALYSIS_TILE_SIZE"] = "128"
            with self.assertRaises(RuntimeError):
                _segmentation_tile_size("segformer")
        finally:
            if previous is None:
                os.environ.pop("BUILDING_ANALYSIS_TILE_SIZE", None)
            else:
                os.environ["BUILDING_ANALYSIS_TILE_SIZE"] = previous

    def test_segmentation_confidence_is_bounded(self):
        previous = os.environ.get("BUILDING_ANALYSIS_MIN_CONFIDENCE")
        os.environ["BUILDING_ANALYSIS_MIN_CONFIDENCE"] = "0.45"
        try:
            self.assertEqual(segmentation_minimum_confidence(), 0.45)
            os.environ["BUILDING_ANALYSIS_MIN_CONFIDENCE"] = "0"
            with self.assertRaises(RuntimeError):
                segmentation_minimum_confidence()
        finally:
            if previous is None:
                os.environ.pop("BUILDING_ANALYSIS_MIN_CONFIDENCE", None)
            else:
                os.environ["BUILDING_ANALYSIS_MIN_CONFIDENCE"] = previous


class FacadeGeometryTests(unittest.TestCase):
    def test_translated_scene_matches_a_fresh_projection_at_the_shifted_camera(self):
        features = [osm_square(1, -0.0001, 0.0002, 0.0001, 0.0003), osm_square(2, 0.0003, -0.0001, 0.0004, 0.0001)]
        latitude, longitude = pose_search._shift_camera_position(0.0, 0.0, 4.0, -4.0)
        translated = facade_geometry.build_scene(features, 0.0, 0.0).translated(4.0, -4.0)
        fresh = facade_geometry.build_scene(features, latitude, longitude)

        np.testing.assert_allclose(translated.starts, fresh.starts, atol=1e-3)
        moved = wall_rendering.render_scene_owners(translated, facade_geometry.visible_facades(translated), 10.0, 512, 256)[0]
        projected = wall_rendering.render_facade_owners(features, latitude, longitude, 10.0, 512, 256)[0]
        self.assertLessEqual(int((moved != projected).sum()), 2)

    def test_vectorized_visibility_matches_the_per_edge_tests(self):
        # A row of attached houses (shared party walls), a detached block behind them and one across the street.
        features = [osm_square(index, -0.0003 + index * 0.0001, 0.0001, -0.0002 + index * 0.0001, 0.0002) for index in range(6)]
        features += [osm_square(10, -0.0001, 0.0003, 0.0002, 0.0004), osm_square(11, -0.0002, -0.0003, 0.0001, -0.0001)]
        scene = facade_geometry.build_scene(features, 0.0, 0.0).translated(0.7, -0.3)
        expected = np.array([
            shared_by_one_edge(scene, int(scene.edge_feature[index]), scene.starts[index], scene.ends[index])
            for index in range(len(scene.starts))
        ])
        self.assertTrue(expected.any())
        np.testing.assert_array_equal(facade_geometry.shared_wall_edges(scene), expected)

        rng = np.random.default_rng(3)
        targets = rng.uniform(-60, 60, size=(500, 2))
        edges = scene.ends - scene.starts
        anchor = scene.starts[:, 0] * edges[:, 1] - scene.starts[:, 1] * edges[:, 0]
        denominator = targets[:, :1] * edges[:, 1] - targets[:, 1:] * edges[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ray = anchor / denominator
            along = (scene.starts[:, 0] * targets[:, 1:] - scene.starts[:, 1] * targets[:, :1]) / denominator
        blocked = (np.abs(denominator) >= 1e-9) & (ray > 1e-5) & (ray < 1 - 1e-5) & (along >= 0) & (along <= 1)
        np.testing.assert_array_equal(facade_geometry._clear_lines_of_sight(scene, targets), ~blocked.any(axis=1))

    def random_block(self, rng, identifier):
        """A random courtyard block (outer ring with a hole) or a concave L, somewhere around the camera."""
        west, south = rng.uniform(-0.0006, 0.0004, size=2)
        size = rng.uniform(0.00005, 0.0002)
        height = str(int(rng.integers(3, 40)))
        if identifier % 2:
            outer = [[west, south], [west + size, south], [west + size, south + size], [west, south + size], [west, south]]
            hole = [[west + size / 3, south + size / 3], [west + size / 3, south + 2 * size / 3],
                    [west + 2 * size / 3, south + 2 * size / 3], [west + 2 * size / 3, south + size / 3], [west + size / 3, south + size / 3]]
            rings = [outer, hole]
        else:
            rings = [[[west, south], [west + size, south], [west + size, south + size / 2], [west + size / 2, south + size / 2],
                      [west + size / 2, south + size], [west, south + size], [west, south]]]
        return {"type": "Feature", "properties": {"osm_id": f"way/{identifier}", "height": height},
                "geometry": {"type": "Polygon", "coordinates": rings}}

    def test_vectorized_facing_edges_match_the_per_polygon_tests(self):
        rng = np.random.default_rng(5)
        for trial in range(20):
            features = [self.random_block(rng, identifier) for identifier in range(1, 15)]
            scene = facade_geometry.build_scene(features, 0.0, 0.0).translated(*rng.uniform(-3, 3, size=2))
            midpoints = (scene.starts + scene.ends) / 2
            distances = np.hypot(midpoints[:, 0], midpoints[:, 1])
            lengths = np.hypot(*(scene.ends - scene.starts).T)
            offsets = np.minimum(np.minimum(facade_geometry.FACING_SAMPLE_DISTANCE_M, distances / 4), lengths / 4)
            toward = -midpoints / np.where(distances > 0, distances, 1.0)[:, None]
            expected = np.zeros(len(scene.starts), dtype=bool)
            for index in np.flatnonzero(distances >= facade_geometry.MINIMUM_FACING_DISTANCE_M):
                polygon = scene.polygons[scene.edge_polygon[index]]
                exterior = (midpoints[index] + toward[index] * offsets[index])[None]
                interior = (midpoints[index] - toward[index] * offsets[index])[None]
                expected[index] = not facade_geometry.points_in_polygon(exterior, polygon)[0] and facade_geometry.points_in_polygon(interior, polygon)[0]
            self.assertTrue(expected.any(), trial)
            np.testing.assert_array_equal(facade_geometry.facing_edges(scene), expected)
            with patch.object(facade_geometry, "POINT_IN_POLYGON_PAIRS", 40):
                np.testing.assert_array_equal(facade_geometry.facing_edges(scene), expected)

    def test_visible_runs_match_a_wall_by_wall_scan(self):
        rng = np.random.default_rng(11)
        for _ in range(10):
            features = [self.random_block(rng, identifier) for identifier in range(1, 15)]
            scene = facade_geometry.build_scene(features, 0.0, 0.0).translated(*rng.uniform(-3, 3, size=2))
            expected = []
            for edge in np.flatnonzero(facade_geometry.facing_edges(scene) & ~facade_geometry.shared_wall_edges(scene)):
                start, direction = scene.starts[edge], scene.ends[edge] - scene.starts[edge]
                total = int(np.clip(np.ceil(np.hypot(*direction) / facade_geometry.VISIBILITY_SAMPLE_SPACING_M), 1, facade_geometry.MAXIMUM_VISIBILITY_SAMPLES))
                flags = facade_geometry._clear_lines_of_sight(scene, start + direction * ((np.arange(total) + 0.5) / total)[:, None])
                changes = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False]))))
                for run_start, run_end in zip(changes[::2], changes[1::2]):
                    first, second = start + direction * (run_start / total), start + direction * (run_end / total)
                    expected.append((int(scene.edge_feature[edge]), *first, *second, float(np.hypot(*((first + second) / 2)))))
            actual = [(facade.feature_index, *facade.start, *facade.end, facade.distance) for facade in facade_geometry.visible_facades(scene)]
            self.assertEqual(actual, expected)

    def test_silhouette_is_the_drawn_part_of_the_depth_tested_render(self):
        rng = np.random.default_rng(7)
        drawn = 0
        for _ in range(20):
            features = [self.random_block(rng, identifier) for identifier in range(1, 15)]
            scene = facade_geometry.build_scene(features, 0.0, 0.0).translated(*rng.uniform(-3, 3, size=2))
            facades = facade_geometry.visible_facades(scene)
            heading, width, height = float(rng.uniform(0, 360)), int(rng.choice([128, 341, 512])), int(rng.choice([64, 171, 256]))
            owners = wall_rendering.render_scene_owners(scene, facades, heading, width, height)[0]
            tops, bottoms = pose_search._wall_extents(scene, facades)
            silhouette = facade_geometry.facade_silhouette(facades, heading, width, height, tops, bottoms)
            drawn += bool(silhouette.any())
            np.testing.assert_array_equal(silhouette, owners != 0)
        self.assertGreater(drawn, 15)

    def test_nearest_wall_distance_uses_the_closest_edge(self):
        scene = facade_geometry.build_scene([osm_square(1, -0.0001, 0.0002, 0.0001, 0.0003)], 0.0, 0.0)

        self.assertAlmostEqual(float(facade_geometry.nearest_wall_distances(scene)[0]), 22.1, delta=0.2)

    def test_nearby_buildings_keeps_only_walls_within_the_query_radius(self):
        near = osm_square(1, 0.0005, 0.0005, 0.0006, 0.0006)
        far = osm_square(2, 0.0020, 0.0020, 0.0021, 0.0021)
        with patch("city_analyser.osm_footprints.cell_buildings", return_value=(near, far)):
            result = osm_footprints.nearby_buildings(0.00001, 0.00001)

        self.assertEqual([feature["properties"]["osm_id"] for feature in result], ["way/1"])

    def test_default_tile_size_follows_each_model_input_resolution(self):
        with patch.dict(os.environ, {"BUILDING_ANALYSIS_TILE_SIZE": ""}):
            self.assertEqual(_segmentation_tile_size("segformer"), 512)
            self.assertEqual(_segmentation_tile_size("mask2former"), 384)

    def test_memoized_file_hash_follows_rewrites(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            path.write_bytes(b"first")
            first = file_sha256(path)
            path.write_bytes(b"second-content")

            self.assertNotEqual(file_sha256(path), first)


class PhaseOneAssociationTests(unittest.TestCase):
    def test_a_tilted_camera_sees_the_level_horizon_shifted_by_its_tilt(self):
        width, height = 720, 360  # half a degree per pixel
        self.assertIsNone(wall_rendering._level_lookup((0.0, 1.0, 0.0), width, height))
        tilt = math.radians(10)
        # World up leans toward the image center: the camera looks 10 degrees up, so the horizon ahead sits 10 degrees low.
        lookup = wall_rendering._level_lookup((0.0, math.cos(tilt), math.sin(tilt)), width, height)
        assert lookup is not None
        rows, columns = np.divmod(lookup, width)
        below = height // 2 + 20  # 10 degrees under the panorama's own horizon, straight ahead
        self.assertAlmostEqual(int(rows[below, width // 2]), height // 2, delta=1)
        self.assertAlmostEqual(int(columns[below, width // 2]), width // 2, delta=1)
        # Behind the camera the same tilt raises the horizon.
        self.assertAlmostEqual(int(rows[height // 2 - 20, 0]), height // 2, delta=1)

    def test_the_level_lookup_is_the_same_on_one_thread_and_on_several(self):
        camera_up = wall_rendering.camera_up_vector([-0.0177, 0.9939, 0.109])
        width, height = 1024, 512
        try:
            wall_rendering.set_association_threads(1)
            wall_rendering._level_lookup.cache_clear()
            serial = wall_rendering._level_lookup(camera_up, width, height)
            wall_rendering.set_association_threads(4)
            wall_rendering._level_lookup.cache_clear()
            threaded = wall_rendering._level_lookup(camera_up, width, height)
        finally:
            wall_rendering.set_association_threads(min(4, os.cpu_count() or 1))
            wall_rendering._level_lookup.cache_clear()
        assert serial is not None and threaded is not None
        np.testing.assert_array_equal(serial, threaded)

    def test_camera_up_needs_three_finite_numbers(self):
        self.assertEqual(wall_rendering.camera_up_vector([0, 2, 0]), (0.0, 1.0, 0.0))
        for value in (None, [0, 1], [0, float("nan"), 1], [True, 1, 0], [0, 0, 0]):
            self.assertIsNone(wall_rendering.camera_up_vector(value))

    def test_projection_speckle_is_cleaned_but_instance_pixels_are_kept(self):
        labels = np.zeros((200, 400), dtype=np.uint16)
        labels[50:150, 50:350] = 1
        evidence = labels > 0
        evidence[100, 100] = False  # a pinhole in the projected facade
        evidence[20:22, 20:22] = True  # a loose blob, named by no footprint
        labels[20:22, 20:22] = 2
        outside = np.ones_like(evidence)
        outside[:, 300:] = False  # a detected instance covers the right part
        evidence[120:125, 320:325] = False  # whose own holes stay
        cleaned = building_analysis._clean_fallback(labels, evidence, outside)
        self.assertTrue(cleaned[100, 100])
        self.assertFalse(cleaned[20:22, 20:22].any())
        self.assertFalse(cleaned[120:125, 320:325].any())
        self.assertTrue(cleaned[60, 60])


class InstanceSeamTests(unittest.TestCase):
    def test_a_dominant_footprint_leaves_a_wide_second_facade_its_columns(self):
        # One detected instance over two projected facades: footprint 1 on 70% of the columns, footprint 2 on 30%.
        instance_map = np.zeros((40, 360), dtype=np.int32)
        instance_map[10:30, 100:200] = 1
        owners = np.zeros_like(instance_map, dtype=np.uint16)
        owners[:, 100:170] = 1
        owners[:, 170:200] = 2
        evidence = instance_map > 0
        labels, details = building_analysis._instance_labels(instance_map, evidence, owners, 3)
        self.assertEqual(details[0]["mode"], "columns")
        self.assertTrue((labels[20, 100:170] == 1).all() and (labels[20, 170:200] == 2).all())
        # A narrow strip of the second footprint (pose noise) still leaves the instance whole.
        owners[:, 170:200] = 1
        owners[:, 197:200] = 2
        labels, details = building_analysis._instance_labels(instance_map, evidence, owners, 3)
        self.assertEqual((details[0]["mode"], int(labels[20, 198])), ("whole", 1))
