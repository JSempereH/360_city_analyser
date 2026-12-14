"""Builders shared by the geometry tests."""

from city_analyser.osm_footprints import _feature_from_osm


def osm_square(identifier, west, south, east, north, height="12"):
    """A rectangular OSM building way, parsed like the analysis parses Overpass output."""
    feature = _feature_from_osm({
        "type": "way", "id": identifier, "tags": {"building": "yes", "height": height},
        "geometry": [
            {"lon": west, "lat": south}, {"lon": east, "lat": south},
            {"lon": east, "lat": north}, {"lon": west, "lat": north},
        ],
    })
    assert feature is not None
    return feature
