import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from city_analyser import osm_footprints


class OsmSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.environment = patch.dict(os.environ, {"BUILDING_ANALYSIS_OSM_CACHE_DIR": self.directory.name, "BUILDING_ANALYSIS_OSM_CACHE_DAYS": "30"})
        self.environment.start()
        osm_footprints.cell_buildings.cache_clear()

    def tearDown(self):
        osm_footprints.cell_buildings.cache_clear()
        self.environment.stop()
        self.directory.cleanup()

    def test_a_dated_fetch_is_recorded_frozen_and_keeps_the_snapshot_it_replaces(self):
        with patch.object(osm_footprints, "_download_buildings", return_value=({"id": "way/1"},)) as download:
            osm_footprints.fetch_osm_cell(40430, -3694)
            osm_footprints.fetch_osm_cell(40430, -3694, date="2026-10-24T14:00:00Z", frozen=True)
        self.assertEqual(download.call_args.args[3], "2026-10-24T14:00:00Z")
        cell = osm_footprints.read_osm_cell(40430, -3694)
        assert cell is not None
        self.assertEqual((cell["date"], cell["frozen"]), ("2026-10-24T14:00:00Z", True))
        self.assertEqual(len(list((Path(self.directory.name) / "replaced").glob("40430_-3694.*.json"))), 1)

    def test_a_frozen_cell_is_never_refetched_whatever_its_age(self):
        path = Path(self.directory.name) / "40430_-3694.json"
        for frozen, expected_calls in ((False, 1), (True, 0)):
            path.write_text(json.dumps({"version": osm_footprints.OSM_CACHE_VERSION, "features": [{"id": "way/1"}], **({"frozen": True} if frozen else {})}))
            old = time.time() - 90 * 86_400
            os.utime(path, (old, old))
            osm_footprints.cell_buildings.cache_clear()
            with patch.object(osm_footprints, "_download_buildings", return_value=({"id": "way/2"},)) as download:
                osm_footprints.cell_buildings(40430, -3694)
            self.assertEqual(download.call_count, expected_calls)

    def test_a_dated_query_never_falls_back_to_the_current_map_api(self):
        with patch.object(osm_footprints, "urlopen", side_effect=OSError("down")), \
                patch.object(osm_footprints, "_download_buildings_from_osm_api") as fallback:
            with self.assertRaises(RuntimeError):
                osm_footprints._download_buildings(40.43, -3.69, 150, date="2026-10-24T14:00:00Z")
        fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
