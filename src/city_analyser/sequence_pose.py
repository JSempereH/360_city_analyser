"""Correct the position and heading of a drive as a whole, from the roof lines it saw (experimental, off by default).

    city-analyser-analyze my-city                      # first pass: masks (models run once, their outputs stay cached)
    city-analyser-sequence-pose my-city                # proposes corrections in sequence-pose.json, disabled
    city-analyser-sequence-pose my-city --enable       # the association may use them; --disable goes back
    city-analyser-analyze my-city                      # second pass: only the association of the moved panoramas

``pose_search`` moves each panorama alone on a coarse grid, and one street view often fits two poses equally well. GPS
error changes slowly along a drive, so here ``WINDOW`` consecutive panoramas share one correction (east, north,
heading). The manifest is never written.

The observation is the elevation of the roof line per azimuth, or 0 where the image shows open sky. The expectation
comes from the footprints and a height per building. A building whose height nobody recorded has no expected roof line:
its azimuths are left out, never filled with a default.

A window is corrected only when all of this holds, and its decision records the first reason that failed:

* enough panoramas see enough roof line of buildings with a known height;
* the fit improves by ``MIN_GAIN``, is good in itself (``MAX_COST_DEG``) and the optimum is inside the search range;
* the two halves of the azimuths, solved separately, land on the same correction;
* no overlapping window asks for a clearly different one.

A panorama outside every corrected window keeps its recorded pose.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .wall_rendering import CAMERA_HEIGHT_M

WINDOW = 12
MIN_FRAMES = 4
AZIMUTHS = 180
RADIUS_M = 60.0
COST_CAP_DEG = 8.0
MIN_GAIN = 0.1
# A better fit is not a good one. Set on synthetic drives (docs/global-enrichment.md): above it, drives placed on the
# wrong streets start to pass the other checks.
MAX_COST_DEG = 4.5
MIN_OBSERVED = 20
# Consecutive panoramas farther apart than this do not share a GPS error.
MAX_GAP_M = 50.0
# The halves are alternating blocks of this many azimuth sectors, so both see every side of the street.
HALF_BLOCK = 10
MAX_HALF_DISAGREEMENT_M = 2.5
MAX_HALF_DISAGREEMENT_DEG = 3.0
MAX_NEIGHBOR_DISAGREEMENT_M = 4.0
# An unrecorded height can only matter where a building this tall would rise above the known roofs.
TALLEST_UNKNOWN_M = 40.0
# (reach in meters, positions per axis, reach in degrees), coarse to fine.
STAGES = ((7.5, 7, 6.0), (2.5, 5, 1.5), (0.8, 5, 0.5))
# A correction this close to the farthest one the stages can reach is a failed search, not a measurement.
LIMIT_M = 10.0
LIMIT_DEG = 7.5


@dataclass(frozen=True)
class Walls:
    """Wall segments in local meters (east, north) with their building's roof height above the street, NaN if unknown."""

    start: np.ndarray
    end: np.ndarray
    height: np.ndarray

    @classmethod
    def of(cls, polygons: Sequence[Any], heights: Sequence[float | None]) -> Walls:
        starts, ends, tops = [np.empty((0, 2))], [np.empty((0, 2))], [np.empty(0)]
        for polygon, height in zip(polygons, heights):
            for part in getattr(polygon, "geoms", [polygon]):
                ring = np.asarray(part.exterior.coords)[:, :2]
                starts.append(ring[:-1])
                ends.append(ring[1:])
                tops.append(np.full(len(ring) - 1, math.nan if height is None else float(height)))
        return cls(np.vstack(starts), np.vstack(ends), np.concatenate(tops))

    def near(self, point: np.ndarray, radius: float) -> Walls:
        middle, half = (self.start + self.end) / 2, np.hypot(*(self.end - self.start).T) / 2
        keep = np.hypot(*(middle - point).T) - half < radius
        return Walls(self.start[keep], self.end[keep], self.height[keep])


def _hits(walls: Walls, positions: np.ndarray, azimuths_deg: np.ndarray) -> np.ndarray:
    """Distance from every position to every wall along every azimuth, infinite where the ray misses."""
    angle = np.radians(azimuths_deg)
    east, north = np.sin(angle), np.cos(angle)
    edge = walls.end - walls.start
    to_start = walls.start[None] - positions[:, None]  # position, wall, axis
    cross = east[None] * edge[:, 1:] - north[None] * edge[:, :1]  # wall, azimuth
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (to_start[..., 0] * edge[:, 1] - to_start[..., 1] * edge[:, 0])[..., None] / cross[None]
        along = (to_start[..., :1] * north - to_start[..., 1:] * east) / cross[None]
        hit = (distance > 0.5) & (distance < RADIUS_M) & (along >= 0) & (along <= 1)
    return np.where(hit, distance, np.inf)


def roof_profile(walls: Walls, positions: np.ndarray, azimuths_deg: np.ndarray, camera_m: float) -> np.ndarray:
    """Expected roof-line elevation for every position (rows) and azimuth (columns), in degrees.

    0 where there is no building, NaN where a building of unknown height may form the roof line.
    """
    if not len(walls.height):
        return np.zeros((len(positions), len(azimuths_deg)))
    distance = _hits(walls, positions, azimuths_deg)
    unknown = np.isnan(walls.height)
    tangent = ((np.where(unknown, camera_m, walls.height) - camera_m)[None, :, None] / distance).max(axis=1).clip(min=0)
    if unknown.any():
        possible = (TALLEST_UNKNOWN_M - camera_m) / distance[:, unknown].min(axis=1)
        tangent = np.where(possible > tangent, np.nan, tangent)
    return np.degrees(np.arctan(tangent))


def _window_costs(
    walls: Sequence[Walls], frames: np.ndarray, observed: np.ndarray, relative: np.ndarray, offsets: np.ndarray, turns: np.ndarray,
    camera_m: float, parts: np.ndarray,
) -> np.ndarray:
    """Mean truncated error (degrees) per part of the azimuths (first axis), offset and turn over a window."""
    total, count = np.zeros((len(parts), len(offsets), len(turns))), np.zeros(len(parts))
    step = 360 / len(relative)
    for near, (east, north, heading), profile in zip(walls, frames, observed):
        seen = np.isfinite(profile)
        if not seen.any():
            continue
        expected = roof_profile(near, offsets + (east, north), heading + relative, camera_m)
        for index, turn in enumerate(turns):  # turning the camera slides the same profile
            low = math.floor(turn / step)
            part = turn / step - low
            turned = (1 - part) * np.roll(expected, -low, axis=1) + part * np.roll(expected, -low - 1, axis=1)
            error = np.minimum(np.abs(turned - np.where(seen, profile, 0)), COST_CAP_DEG)
            # The same azimuths are compared for every candidate. One that brings an unknown roof into view is
            # neither rewarded nor charged in full for it.
            error = np.where(np.isnan(error), COST_CAP_DEG / 2, error)
            total[:, :, index] += (parts & seen).astype(float) @ error.T
        count += (parts & seen).sum(axis=1)
    return total / np.maximum(count, 1)[:, None, None]


def _solve_window(walls: Sequence[Walls], frames: np.ndarray, observed: np.ndarray, relative: np.ndarray, camera_m: float) -> tuple[np.ndarray, dict[str, Any]]:
    """The window's correction and its decision (``reason`` is ``accepted`` or the first check that failed)."""
    observed = observed.copy()
    for near, frame, profile in zip(walls, frames, observed):
        # Azimuths whose roof has no recorded height at the recorded pose are left out for every candidate.
        profile[np.isnan(roof_profile(near, frame[None, :2], frame[2] + relative, camera_m)[0])] = np.nan
        if np.isfinite(profile).sum() < MIN_OBSERVED:
            profile[:] = np.nan
    usable = int(np.isfinite(observed).any(axis=1).sum())
    decision: dict[str, Any] = {"usable_frames": usable}
    if usable < MIN_FRAMES:
        return np.zeros(3), {**decision, "reason": "too_little_known_roof_line"}
    first_half = (np.arange(len(relative)) // HALF_BLOCK) % 2 == 0
    parts = np.stack((np.ones(len(relative), dtype=bool), first_half, ~first_half))
    start = _window_costs(walls, frames, observed, relative, np.zeros((1, 2)), np.zeros(1), camera_m, parts)[:, 0, 0]
    best, cost = np.zeros((3, 3)), start.copy()
    for stage, (reach, count, turn) in enumerate(STAGES):
        axis = np.linspace(-reach, reach, count)
        grid = np.array([(x, y) for x in axis for y in axis])
        # Every part searches the same grid first, so its expected profiles are computed once.
        for group in ([0, 1, 2],) if stage == 0 else ([0], [1], [2]):
            offsets, turns = best[group[0], :2] + grid, best[group[0], 2] + np.linspace(-turn, turn, 9)
            costs = _window_costs(walls, frames, observed, relative, offsets, turns, camera_m, parts[group])
            for part, values in zip(group, costs):
                row, column = np.unravel_index(int(np.argmin(values)), values.shape)
                if values[row, column] < cost[part]:
                    best[part], cost[part] = (*offsets[row], turns[column]), values[row, column]
    apart_m, apart_deg = float(np.hypot(*(best[1] - best[2])[:2])), float(abs(best[1, 2] - best[2, 2]))
    if start[0] <= 0 or (start[0] - cost[0]) / start[0] < MIN_GAIN:
        reason = "insufficient_gain"
    elif cost[0] > MAX_COST_DEG:
        reason = "low_absolute_fit"
    elif np.abs(best[0, :2]).max() >= LIMIT_M or abs(best[0, 2]) >= LIMIT_DEG:
        reason = "at_search_limit"
    elif apart_m > MAX_HALF_DISAGREEMENT_M or apart_deg > MAX_HALF_DISAGREEMENT_DEG:
        reason = "halves_disagree"
    else:
        reason = "accepted"
    return best[0], {**decision, "cost_before_deg": round(float(start[0]), 3), "cost_after_deg": round(float(cost[0]), 3),
                     "move": [round(float(value), 2) for value in best[0]], "halves_apart_m": round(apart_m, 2),
                     "halves_apart_deg": round(apart_deg, 2), "reason": reason}


def correct_sequence(walls: Walls, frames: np.ndarray, observed: np.ndarray, camera_m: float = CAMERA_HEIGHT_M) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Corrected ``(east, north, heading)`` per frame and what was decided in each window.

    ``observed`` holds one roof-line elevation (degrees) per frame and equal sectors clockwise from the left edge of
    the leveled panorama; NaN where a tree, a vehicle or the image border hides it.
    """
    frames = np.asarray(frames, dtype=float)
    relative = ((np.arange(observed.shape[1]) + 0.5) / observed.shape[1] - 0.5) * 360
    cuts = np.flatnonzero(np.hypot(*np.diff(frames[:, :2], axis=0).T) > MAX_GAP_M) + 1
    windows = [(first, min(first + WINDOW, stop)) for begin, stop in zip([0, *cuts], [*cuts, len(frames)])
               for first in range(begin, max(begin, stop - MIN_FRAMES) + 1, WINDOW // 2)]
    moves, decisions = [], []
    for first, stop in windows:
        near = [walls.near(frame[:2], RADIUS_M + STAGES[0][0]) for frame in frames[first:stop]]
        move, decision = _solve_window(near, frames[first:stop], observed[first:stop], relative, camera_m)
        moves.append(move)
        decisions.append({"frames": [int(first), int(stop) - 1], **decision})
    accepted = [index for index, item in enumerate(decisions) if item["reason"] == "accepted"]
    for one in accepted:
        for other in accepted:
            overlap = one < other and windows[other][0] < windows[one][1] and windows[one][0] < windows[other][1]
            if overlap and np.hypot(*(moves[one] - moves[other])[:2]) > MAX_NEIGHBOR_DISAGREEMENT_M:
                decisions[one]["reason"] = decisions[other]["reason"] = "neighbors_disagree"
    weight, total = np.zeros(len(frames)), np.zeros((len(frames), 3))
    for (first, stop), move, decision in zip(windows, moves, decisions):
        if decision["reason"] == "accepted":  # each frame leans on the window it is most central to
            share = np.minimum(np.arange(1, stop - first + 1), np.arange(stop - first, 0, -1))
            weight[first:stop] += share
            total[first:stop] += share[:, None] * move
    corrected = frames + total / np.maximum(weight, 1)[:, None]
    corrected[weight > 0, 2] %= 360
    return corrected, decisions


def observed_profile(
    instances: np.ndarray, camera_up: tuple[float, float, float] | None, building: np.ndarray | None = None, vegetation: np.ndarray | None = None,
) -> np.ndarray:
    """Roof-line elevation (degrees) per leveled azimuth sector, from the building instances found in the image.

    The instances do not depend on the pose, so correcting a dataset twice gives the same result. With the semantic
    masks, a roof under a tree is NaN and a column with neither building nor tree above the horizon is open sky (0);
    without them, columns without an instance are NaN.
    """
    from .panorama_geometry import level_matrix, pixel_directions

    height, width = instances.shape
    columns = ((np.arange(4 * AZIMUTHS) + 0.5) / (4 * AZIMUTHS) * width).astype(int)
    mask = instances[:, columns] > 0
    found = mask.any(axis=0)
    tops = np.where(found, mask.argmax(axis=0), height // 2)
    directions = pixel_directions(tops, columns, width, height) @ level_matrix(camera_up)
    elevation = np.degrees(np.arcsin(np.clip(directions[:, 1], -1, 1)))
    azimuth = np.degrees(np.arctan2(directions[:, 0], directions[:, 2]))
    values = np.where(found & (tops > 0) & (elevation > 0) & (elevation < 78), elevation, np.nan)
    if building is not None and vegetation is not None:
        rows, across = (np.arange(height) * vegetation.shape[0] // height), columns * vegetation.shape[1] // width
        above = np.arange(height)[:, None] < tops
        tree = (vegetation[np.ix_(rows, across)] & above).any(axis=0)
        unnamed = (building[np.ix_(rows, across)] & above).any(axis=0)
        values = np.where(found, np.where(tree, np.nan, values), np.where(tree | unnamed, np.nan, 0.0))
    # A tilted camera's columns are not azimuths: every sector takes the column whose roof point is nearest to it.
    centers = ((np.arange(AZIMUTHS) + 0.5) / AZIMUTHS - 0.5) * 360
    return values[np.abs((azimuth[None] - centers[:, None] + 180) % 360 - 180).argmin(axis=1)]


def known_height(properties: Mapping[str, Any], given: float | None) -> tuple[float | None, str]:
    """A roof height and its source; ``None`` when neither ``--heights`` nor OSM has one."""
    from .osm_footprints import building_height, building_height_source

    if given is not None:
        return given, "given"
    source = building_height_source(dict(properties))
    return (None, "unknown") if source == "default" else (building_height(dict(properties)), f"osm_{source}")


def read_heights(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in payload.values()
    ):
        raise ValueError(f"{path} must be a JSON object of OSM ids to positive heights in meters")
    return {key: float(value) for key, value in payload.items()}


def _semantic_masks(data_root: Path, model_root: Path, image_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """The first pass's building and vegetation masks, if its model outputs are still cached. No model runs here."""
    from .analysis_cache import file_sha256
    from .semantic_segmentation import confident, semantic_stage_identity
    from .stage_cache import load_stage, stage_key

    stored = load_stage(data_root, "semantic", stage_key("semantic", semantic_stage_identity(model_root, file_sha256(image_path))))
    return (confident(stored["building"]), confident(stored["vegetation"])) if stored is not None else None


def solve_dataset(data_root: Path, dataset_id: str, heights: Mapping[str, float], camera_m: float, model_root: Path) -> dict[str, Any]:
    """The content of ``sequence-pose.json``, disabled. Reads the manifest and the analyses and changes neither."""
    from PIL import Image
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform

    from .building_analysis import instance_path, load_analysis
    from .datasets import dataset_manifest
    from .osm_footprints import nearby_buildings
    from .pose_corrections import VERSION, recorded_pose
    from .wall_rendering import camera_up_vector

    drives: dict[str, list[tuple[dict[str, Any], dict[str, Any], np.ndarray]]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    open_sky = 0
    for image in dataset_manifest(data_root, dataset_id)["images"]:
        image_id, pose = str(image["id"]), recorded_pose(image)
        path = instance_path(data_root, dataset_id, image_id)
        if not image.get("sequence_id") or pose is None:
            skipped["no_sequence_or_pose"] += 1
        elif load_analysis(data_root, dataset_id, image_id, image) is None or not path.is_file():
            skipped["no_current_analysis"] += 1
        else:
            with Image.open(path) as source:
                instances = np.asarray(source)
            masks = _semantic_masks(data_root, model_root, data_root / dataset_id / str(image["local_file"]))
            open_sky += masks is not None
            drives[str(image["sequence_id"])].append((image, pose, observed_profile(instances, camera_up_vector(image.get("camera_up")), *(masks or ()))))
    poses, sequences, sources = {}, {}, Counter()
    for sequence, items in drives.items():
        if len(items) < MIN_FRAMES:
            skipped["short_sequence"] += len(items)
            continue
        items.sort(key=lambda item: (item[0].get("captured_at_ms") or 0, str(item[0]["id"])))
        longitude, latitude = items[0][1]["coordinates"]
        local = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m", always_xy=True)
        features = {feature["properties"]["osm_id"]: feature for _, pose, _ in items for feature in nearby_buildings(pose["coordinates"][1], pose["coordinates"][0])}
        known = [known_height(feature["properties"], heights.get(key)) for key, feature in features.items()]
        sources.update(source for _, source in known)
        walls = Walls.of([transform(local.transform, shape(feature["geometry"])) for feature in features.values()], [height for height, _ in known])
        frames = np.array([(*local.transform(*pose["coordinates"]), pose["heading_deg"]) for _, pose, _ in items])
        corrected, decisions = correct_sequence(walls, frames, np.stack([profile for _, _, profile in items]), camera_m)
        for (image, pose, _), before, after in zip(items, frames, corrected):
            if np.array_equal(before, after):
                continue
            east, north = local.transform(after[0], after[1], direction="INVERSE")
            poses[str(image["id"])] = {"coordinates": [round(east, 8), round(north, 8)], "heading_deg": round(float(after[2]), 3), "recorded": pose}
        sequences[sequence] = {"image_ids": [str(image["id"]) for image, _, _ in items], "windows": decisions}
    return {"version": VERSION, "enabled": False, "experimental": True, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "camera_height_m": camera_m, "building_heights": dict(sources), "panoramas_with_semantic_masks": open_sky,
            "panoramas_skipped": dict(skipped), "poses": poses, "sequences": sequences}


def main() -> None:
    from .analysis_cache import atomic_write_json
    from .pose_corrections import corrections_path

    parser = argparse.ArgumentParser(description="Propose GPS and heading corrections drive by drive from the roof lines (experimental; the manifest is never changed).")
    parser.add_argument("dataset")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model-root", type=Path, default=Path("models"), help="where the first pass kept its models (identifies its cached masks)")
    parser.add_argument("--heights", type=Path, help="JSON {osm id: meters}, e.g. satellite heights; otherwise OSM tags. Buildings with neither are left out")
    parser.add_argument("--camera-m", type=float, default=CAMERA_HEIGHT_M, help="camera height above the street (default: the analysis's, %(default)s)")
    switch = parser.add_mutually_exclusive_group()
    switch.add_argument("--enable", action="store_true", help="let the next analysis use the stored corrections, without solving again")
    switch.add_argument("--disable", action="store_true", help="go back to the recorded poses; the corrections stay in the file")
    args = parser.parse_args()
    path = corrections_path(args.data_root, args.dataset)
    try:
        if args.enable or args.disable:
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["enabled"] = args.enable
        else:
            payload = solve_dataset(args.data_root, args.dataset, read_heights(args.heights) if args.heights else {}, args.camera_m, args.model_root)
        atomic_write_json(path, payload)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    reasons = Counter(window["reason"] for sequence in payload["sequences"].values() for window in sequence["windows"])
    print(f"{path}: {'enabled' if payload['enabled'] else 'disabled'}, {len(payload['poses'])} panoramas with a correction; "
          f"windows: {dict(reasons)}; building heights: {payload['building_heights']}; panoramas skipped: {payload['panoramas_skipped']}")


if __name__ == "__main__":
    main()
