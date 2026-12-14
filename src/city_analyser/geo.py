"""The Earth radius and great-circle distance shared by analysis, downloads and footprint corrections."""

from __future__ import annotations

import math

# Mean Earth radius (IUGG); the viewer's JavaScript modules use the same value.
EARTH_RADIUS_M = 6_371_008.8


def distance_meters(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Haversine distance between two ``(longitude, latitude)`` points in degrees."""
    first_longitude, first_latitude = (math.radians(value) for value in first)
    second_longitude, second_latitude = (math.radians(value) for value in second)
    latitude_delta = second_latitude - first_latitude
    longitude_delta = second_longitude - first_longitude
    a = math.sin(latitude_delta / 2) ** 2 + math.cos(first_latitude) * math.cos(second_latitude) * math.sin(longitude_delta / 2) ** 2
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
