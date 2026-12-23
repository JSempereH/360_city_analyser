"""Camera poses corrected drive by drive, kept apart from the manifest.

``city-analyser-sequence-pose`` writes ``sequence-pose.json``. Only the image-to-footprint association reads it
(``building_analysis.associate_panorama``): the map, navigation, the building index and the exports keep the manifest's
position. A correction counts only while the file is enabled and the manifest still holds the pose it was solved from.

The analysis fingerprint and the run ledger include the correction of a panorama when it has one, and are unchanged
when it has none, so datasets without corrections keep their analyses.
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

FILE_NAME = "sequence-pose.json"
VERSION = 1


class PoseCorrection(NamedTuple):
    latitude: float
    longitude: float
    heading_degrees: float


def corrections_path(data_root: Path, dataset_id: str) -> Path:
    return data_root / dataset_id / FILE_NAME


def recorded_pose(image: dict[str, Any]) -> dict[str, Any] | None:
    """The manifest pose a correction starts from, or ``None`` when the panorama has no position or heading."""
    geometry = image.get("selected_geometry") or image.get("computed_geometry") or image.get("geometry") or {}
    coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
    values = [*(coordinates[:2] if isinstance(coordinates, list) else ()), image.get("computed_compass_angle_deg")]
    if len(values) != 3 or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        return None
    return {"coordinates": [values[0], values[1]], "heading_deg": values[2]}


@lru_cache(maxsize=8)
def _enabled_poses(path: str, _version: tuple[int, int, int]) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        # Falling back to the recorded poses would mix two geometries in one dataset without a word.
        raise ValueError(f"{path} cannot be read: {error}") from error
    if not isinstance(payload, dict) or payload.get("version") != VERSION:
        raise ValueError(f"{path} is not a version {VERSION} pose file; run city-analyser-sequence-pose again")
    return payload.get("poses", {}) if payload.get("enabled") is True else {}


def pose_correction(data_root: Path, dataset_id: str, image: dict[str, Any]) -> PoseCorrection | None:
    path = corrections_path(data_root, dataset_id)
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    entry = _enabled_poses(str(path.resolve()), (status.st_ino, status.st_size, status.st_mtime_ns)).get(str(image.get("id")))
    if entry is None or entry["recorded"] != recorded_pose(image):
        return None
    longitude, latitude = entry["coordinates"]
    return PoseCorrection(float(latitude), float(longitude), float(entry["heading_deg"]))


def image_fingerprint(settings: str, correction: PoseCorrection | None) -> str:
    """The ledger's settings fingerprint for one panorama; it is ``settings`` itself without a correction."""
    return settings if correction is None else hashlib.sha256(f"{settings}:{json.dumps(correction)}".encode("ascii")).hexdigest()
