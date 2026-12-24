import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from city_analyser import mapillary_street_download as download
from city_analyser import panoramax
from city_analyser.image_sources import (
    attribution_text,
    drop_duplicates,
    estimate_headings,
    imagery_credit,
    resolution_warning,
)
from city_analyser.local_viewer import (
    download_panoramax_panoramas,
    parse_mapillary_download,
    search_panoramax_panoramas,
)
from city_analyser.panorama_geometry import level_matrix
from city_analyser.panoramax import (
    PanoramaxSource,
    camera_up,
    image_from_item,
)

BOX = (2.348, 48.824, 2.358, 48.830)


def item(number=1, lon=2.35, lat=48.826, exif="7620/100", azimuth=76, **properties):
    """A trimmed answer of https://api.panoramax.xyz/api/search."""
    identifier = f"00000000-0000-4000-8000-{number:012d}"
    return {
        "id": identifier, "type": "Feature", "collection": "drive", "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "providers": [{"id": "account", "name": "contributor", "roles": ["producer"]}, {"name": "City of Paris", "roles": ["producer"]}],
        "links": [
            {"rel": "license", "href": "https://creativecommons.org/licenses/by-sa/4.0/"},
            {"rel": "via", "href": "https://panoramax.openstreetmap.fr", "instance_name": "osm-fr"},
        ],
        "assets": {"hd": {"href": f"https://img.test/{number}/hd.jpg"}, "sd": {"href": f"https://img.test/{number}/sd.jpg"}, "thumb": {"href": "https://img.test/t.jpg"}},
        "properties": {
            "datetime": f"2023-06-06T14:21:{number % 60:02d}+00:00", "view:azimuth": azimuth, "license": "CC-BY-SA-4.0", "quality:horizontal_accuracy": 4.0,
            "pers:pitch": -11.0, "pers:roll": 1.5, "pers:interior_orientation": {"field_of_view": 360, "sensor_array_dimensions": [5760, 2880]},
            "exif": {"Exif.GPSInfo.GPSImgDirection": exif} if exif else {}, **properties,
        },
    }


class PanoramaxItemTests(unittest.TestCase):
    def test_a_record_keeps_provenance_position_and_license(self):
        image = image_from_item(item())
        image["_selected_geometry"] = image["geometry"]
        record = PanoramaxSource().record(image, "images/x.jpg", {"width": 2048, "height": 1024, "sha256": "a"})
        self.assertEqual((record["source"], record["instance"], record["license"]), ("panoramax", "osm-fr", "CC-BY-SA-4.0"))
        self.assertEqual(record["creator"], {"id": "account", "username": "contributor, City of Paris"})
        self.assertEqual(record["source_page"], f"https://panoramax.openstreetmap.fr/?focus=pic&pic={item()['id']}")
        self.assertEqual(record["source_image_id"], item()["id"])
        self.assertNotIn("-", record["id"])  # analysis files are told apart by their hyphen
        # Panoramax does not correct positions, and the record says so.
        self.assertEqual((record["position_source"], record["computed_geometry"], record["horizontal_accuracy_m"]), ("original_gps", None, 4.0))
        self.assertEqual((record["width"], record["original_width"]), (2048, 5760))
        self.assertIn("2048 of 5760 px", resolution_warning([record]))
        self.assertIsNone(resolution_warning([{**record, "width": 5760}]))

    def test_only_full_panoramas_are_kept(self):
        self.assertIsNone(image_from_item(item(**{"pers:interior_orientation": {"field_of_view": 95, "sensor_array_dimensions": [4096, 2160]}})))
        self.assertIsNone(image_from_item(item(**{"pers:interior_orientation": {"field_of_view": 360, "sensor_array_dimensions": [8000, 2000]}})))
        self.assertIsNone(image_from_item(item(**{"pers:interior_orientation": None})))

    def test_heading_says_whether_the_camera_recorded_it(self):
        self.assertEqual(image_from_item(item())["_heading_source"], "recorded")
        # Instances fill a missing heading with the direction of travel without saying so.
        self.assertEqual(image_from_item(item(exif=None))["_heading_source"], "platform_estimated")
        self.assertEqual(image_from_item(item(azimuth=120))["_heading_source"], "platform_estimated")
        self.assertEqual(image_from_item(item(exif="35990/100", azimuth=0))["_heading_source"], "recorded")
        missing = image_from_item(item(exif=None, azimuth=None))
        self.assertIsNone(missing["computed_compass_angle"])
        self.assertIsNone(missing["_heading_source"])

    def test_tilt_signs(self):
        # Signs measured on 80 real photos from the vertical edges of their buildings.
        self.assertGreater(camera_up(10, 0)[2], 0)  # looking up: world up leans toward the image center
        self.assertLess(camera_up(0, 10)[0], 0)  # right side down: world up leans left
        up = camera_up(-11.0, 1.5)
        self.assertAlmostEqual(math.hypot(*up), 1.0, places=5)
        np.testing.assert_allclose(level_matrix(tuple(up)) @ np.array([0.0, 1.0, 0.0]), up, atol=1e-5)
        self.assertIsNone(camera_up(None, None))
        self.assertIsNone(camera_up(0.0, 0.0))  # what cameras write when they measured nothing


class PanoramaxSearchTests(unittest.TestCase):
    def test_a_full_answer_splits_the_area(self):
        calls = []

        def answer(url, params, service):
            west, south, east, north = map(float, params["bbox"].split(","))
            calls.append(params)
            inside = [item(n, lon=2.349 + n * 0.001, lat=48.825 + (n % 4) * 0.001) for n in range(8)]
            return {"features": [i for i in inside if west <= i["geometry"]["coordinates"][0] <= east and south <= i["geometry"]["coordinates"][1] <= north][:3]}

        with patch.object(panoramax, "request_json", answer), patch.object(panoramax, "SEARCH_LIMIT", 3), patch.object(panoramax, "status"):
            result = PanoramaxSource().search(BOX, None, 1_600_000_000_000)
        self.assertEqual(len(result.images), 8)
        self.assertFalse(result.truncated)
        self.assertEqual(calls[0]["filter"], "field_of_view=360")
        self.assertEqual(calls[0]["datetime"], "2020-09-13T12:26:40Z/..")

    def test_an_area_too_dense_to_split_is_reported(self):
        with patch.object(panoramax, "request_json", lambda *a, **k: {"features": [item()]}), patch.object(panoramax, "SEARCH_LIMIT", 1), \
                patch.object(panoramax, "MAX_SPLITS", 1), patch.object(panoramax, "status"):
            self.assertTrue(PanoramaxSource().search(BOX).truncated)

    def test_one_instance_can_be_searched_when_the_federation_is_down(self):
        def instance(url, params, service):
            if "filter" in params:
                raise RuntimeError("Panoramax API returned HTTP 400: Unsupported filter parameter")
            flat = item(2, **{"pers:interior_orientation": {"field_of_view": 95}})
            here = item(1)
            here["links"] = [link for link in here["links"] if link["rel"] != "via"]
            return {"features": [here, flat]}

        with patch.object(panoramax, "request_json", instance), patch.object(panoramax, "status"):
            images = PanoramaxSource("https://panoramax.openstreetmap.fr/api").search(BOX).images
        self.assertEqual([image["_instance"] for image in images], ["panoramax.openstreetmap.fr"])

        def down(url, params, service):
            raise RuntimeError("Panoramax API request failed after retries: HTTP Error 500")

        with patch.object(panoramax, "request_json", down), patch.object(panoramax, "status"), self.assertRaisesRegex(RuntimeError, "--panoramax-url"):
            PanoramaxSource().search(BOX)

    def test_sizes(self):
        image = image_from_item(item())
        self.assertEqual(PanoramaxSource().download_url(image, "auto")[0], "hd")
        self.assertEqual(PanoramaxSource().download_url(image, "2048")[0], "sd")
        with self.assertRaises(ValueError):
            PanoramaxSource().download_url(image, "256")


def shot(number, source, lon, captured_s, sequence="s", instance=None):
    return {"id": f"{source}-{number}", "is_pano": True, "_source": source, "_instance": instance, "sequence": sequence,
            "captured_at": captured_s * 1000, "geometry": {"type": "Point", "coordinates": [lon, 48.826]}}


class DuplicateTests(unittest.TestCase):
    def test_the_same_drive_on_both_platforms_with_shifted_clocks(self):
        mapillary = [shot(n, "mapillary", 2.35 + n * 1e-4, 7273 + 2 * n) for n in range(6)]
        panoramax_drive = [shot(n, "panoramax", 2.35 + n * 1e-4, 2 * n, "other") for n in range(6)]
        kept, dropped = drop_duplicates(mapillary + panoramax_drive)
        self.assertEqual((len(kept), dropped), (6, 6))
        self.assertEqual({image["_source"] for image in kept}, {"mapillary"})  # the first source named wins
        self.assertEqual({image["_source"] for image in drop_duplicates(panoramax_drive + mapillary)[0]}, {"panoramax"})

    def test_other_photos_from_the_same_places_stay(self):
        first = [shot(n, "mapillary", 2.35 + n * 1e-4, 2 * n) for n in range(6)]
        again = [shot(n, "panoramax", 2.35 + n * 1e-4, 4000 + 9 * n * n, "later") for n in range(6)]
        self.assertEqual(drop_duplicates(first + again)[1], 0)
        # Photos of one platform are never each other's duplicates.
        self.assertEqual(drop_duplicates(first + first)[1], 0)

    def test_two_instances_of_one_platform_can_repeat_a_photo(self):
        pair = [shot(1, "panoramax", 2.35, 10, instance="ign"), shot(2, "panoramax", 2.35, 10, "b", instance="osm-fr")]
        self.assertEqual(drop_duplicates(pair)[1], 1)


class HeadingEstimateTests(unittest.TestCase):
    def test_travel_direction_fills_only_what_is_missing_and_is_marked(self):
        images = [shot(n, "panoramax", 2.35 + n * 1e-4, n) for n in range(3)] + [shot(9, "panoramax", 2.36, 99, "alone")]
        images[1]["computed_compass_angle"] = 12.0
        self.assertEqual(estimate_headings(images), 2)
        self.assertAlmostEqual(images[0]["computed_compass_angle"], 90.0, places=3)
        self.assertEqual(images[2]["_heading_source"], "estimated_from_sequence")
        self.assertEqual(images[1]["computed_compass_angle"], 12.0)
        self.assertNotIn("computed_compass_angle", images[3])


class AttributionTests(unittest.TestCase):
    def test_each_platform_is_credited_with_its_license(self):
        old = {"id": "1", "creator": {"username": "ana"}, "source_page": "https://m", "license": "CC BY-SA 4.0 (Mapillary image license; ...)"}
        new = {"id": "2", "source": "panoramax", "instance": "ign", "license": "etalab-2.0", "creator": {"username": "bo"}, "source_page": "https://p"}
        self.assertEqual(imagery_credit([old]), "Mapillary contributors, CC BY-SA 4.0")  # manifests from before sources existed
        self.assertEqual(imagery_credit([old, new, new]), "Mapillary contributors, CC BY-SA 4.0; Panoramax contributors (ign), etalab-2.0")
        text = attribution_text([old, new])
        self.assertIn("- Image 1 by ana: https://m (CC BY-SA 4.0)", text)
        self.assertIn("- Image 2 by bo on Panoramax (ign): https://p (etalab-2.0)", text)
        self.assertNotIn("Panoramax", attribution_text([old]))
        self.assertNotIn("Mapillary", attribution_text([new]))


class DownloadTests(unittest.TestCase):
    def test_both_sources_in_one_dataset(self):
        def fetch(token, tile, fields, pages):
            return [{"id": str(n), "is_pano": True, "captured_at": 1_686_061_260_000 + 7_273_000 + n * 1000, "sequence": "m", "computed_compass_angle": 5.0,
                     "geometry": {"type": "Point", "coordinates": [2.35 + n * 3e-4, 48.826]}, "computed_geometry": {"type": "Point", "coordinates": [2.35 + n * 3e-4, 48.82601]},
                     "thumb_original_url": "https://img.test/m.jpg", "width": 5760, "height": 2880, "creator": {"username": "ana"}} for n in range(1, 5)]

        answer = {"features": [item(n, lon=2.35 + n * 3e-4) for n in range(1, 5)] + [item(7, lat=48.829, exif=None, azimuth=None)]}

        def fake(url, destination, overwrite):
            destination.write_bytes(b"jpeg")
            return True, {"width": 5760, "height": 2880, "sha256": "a"}

        with tempfile.TemporaryDirectory() as directory:
            argv = ["prog", "--source", "mapillary,panoramax", "--bbox", "2.348,48.824,2.358,48.830", "--output", directory, "--access-token", "t"]
            messages = []
            with patch.object(sys, "argv", argv), patch.object(download, "fetch_images", fetch), patch.object(download, "download_with_retries", fake), \
                    patch.object(panoramax, "request_json", lambda *a, **k: answer), patch.object(panoramax, "status"), patch.object(download, "status", messages.append):
                self.assertEqual(download.main(), 0)
            manifest = json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([record["source"] for record in manifest["images"]].count("mapillary"), 4)
        self.assertEqual(len(manifest["images"]), 5)
        self.assertEqual(manifest["query"]["duplicates_across_sources"], 4)
        self.assertEqual({record["position_source"] for record in manifest["images"]}, {"platform_computed", "original_gps"})
        self.assertTrue(any("1 panoramas have no heading" in message for message in messages))

    def test_panoramax_needs_no_token(self):
        self.assertEqual(download.open_source("panoramax", None).name, "panoramax")
        with self.assertRaises(ValueError):
            download.open_source("mapillary", None)


class ViewerTests(unittest.TestCase):
    def test_search_and_download(self):
        answer = {"features": [item(1), item(2, lon=2.351)]}
        wanted = answer["features"][1]["id"].replace("-", "")
        with tempfile.TemporaryDirectory() as directory, patch.object(panoramax, "request_json", lambda *a, **k: answer), patch.object(panoramax, "status"), \
                patch("city_analyser.local_viewer.download_image", return_value=(True, {"width": 5760, "height": 2880, "sha256": "a"})):
            found = search_panoramax_panoramas(BOX)
            self.assertEqual(found["panoramas_found"], 2)
            self.assertEqual(found["panoramas"][0]["heading"], 76.0)
            result = download_panoramax_panoramas(Path(directory), BOX, "paris", [wanted], "auto")
            self.assertEqual(result, {"dataset_id": "paris", "downloaded": 1, "missing": 0})
            manifest = json.loads((Path(directory) / "paris" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["query"]["provider"], "Panoramax STAC API")
        self.assertEqual(manifest["images"][0]["id"], wanted)

    def test_ids_are_checked_against_their_source(self):
        payload = {"bbox": [2.35, 48.82, 2.36, 48.83], "dataset_id": "paris", "image_ids": ["../../etc/passwd"]}
        for source in ("mapillary", "panoramax"):
            with self.assertRaises(ValueError):
                parse_mapillary_download(payload, source)
        self.assertEqual(parse_mapillary_download({**payload, "image_ids": [item()["id"].replace("-", "")]}, "panoramax")[2], [item()["id"].replace("-", "")])
        with self.assertRaises(ValueError):
            parse_mapillary_download({**payload, "image_ids": [item()["id"].replace("-", "")], "image_size": "256"}, "panoramax")


if __name__ == "__main__":
    unittest.main()
