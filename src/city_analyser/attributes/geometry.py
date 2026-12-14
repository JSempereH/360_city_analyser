"""Deterministic building measurements from the analysis geometry: height, storey height and storeys, with no model.

The analysis already knows, for every panorama, which pixels show each building
(its mask), where its walls should be (its OSM footprint seen from the refined
pose) and how the camera is tilted. That is a single-view metrology problem
(CBHE, Statistics Canada's BHEDC), solved here per panorama column:

* **Ground-line height.** A facade column meets the street at depression
  ``b`` below the true horizon and ends at elevation ``t`` above it. On flat
  ground the wall is at ``d = h_c / tan(b)``, so the roof line is
  ``H = h_c * (1 + tan(t) / tan(b))``. The ratio needs no GPS: only the camera
  height ``h_c``, which is estimated once per panorama as the median of
  ``d_osm * tan(b)`` over every building's columns (pose errors in different
  directions largely cancel in that median).
* **Pose check.** ``d_osm / d_ground`` per view is reported: far from 1 means
  the refined pose or the footprint is off, which the OSM-distance height
  ``h_c + d_osm * tan(t)`` would turn directly into a height error.
* **Storey height.** The wall plane is known, so the panorama is resampled onto
  it as a metric orthophoto. Window heads, sills and slab bands repeat once per
  storey; the autocorrelation of the vertical profile of horizontal edges peaks
  at the storey height. Plain signal processing, no detector.
* **Storeys.** One ground storey plus upper storeys of a default height under
  the measured roof line (minus a parapet).

Measured on 84 buildings with cadastral storeys (Madrid and Valencia, 2048 px
Mapillary panoramas, October 2026): 39 % within one storey, MAE 2.2 storeys.
That is below the vision-language model on the same data, so the card prefers
a model answer and this provider fills floors only when no model ran. See
docs/deterministic-attributes.md. Nothing here reads reference data; the
cadastre only scores the result.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .. import facade_geometry
from ..building_analysis import ANALYSIS_VERSION, panorama_analysis_files
from ..footprint_corrections import footprints_sha256
from ..multi_view_analysis import panorama_coordinates
from ..osm_footprints import nearby_buildings
from ..panorama_geometry import level_elevations, level_matrix, perspective_tile
from ..wall_rendering import (
    CAMERA_HEIGHT_M,
    camera_up_vector,
    leveled,
    render_scene_owners,
)
from .models import BuildingAttributes, NumericPrediction, Prediction, abstain_numeric

PROVIDER = "image-geometry"
SOURCE = "image_geometry"
WINDOW_SOURCE = "window_rows"
GEOMETRY_VERSION = 1

CAMERA_HEIGHT_RANGE_M = (1.2, 3.0)
MIN_CAMERA_COLUMNS = 30
# A column counts when its facade meets the street clearly below the horizon and its top is not cut by the instance views.
MIN_DEPRESSION_DEGREES = 3.0
CENSORED_ELEVATION_DEGREES = 78.0  # the instance views (building_instances) see up to about 83 degrees
MIN_COLUMNS = 12
MIN_DISTANCE_M, MAX_DISTANCE_M = 2.0, 60.0
# Views whose heights disagree by more than this (relative standard error) make the building abstain.
MAX_RELATIVE_SPREAD = 0.3

# Storey model. A ground storey is taller than the rest (shops, porticoes, a mezzanine).
GROUND_STOREY_M = 4.0
DEFAULT_STOREY_M = 3.2
PARAPET_M = 1.0
STOREY_RANGE_M = (2.6, 4.6)
ORTHO_STEP_M = 0.1
MIN_PERIOD_PEAK = 0.25  # normalized autocorrelation a periodic facade must reach
MIN_ORTHO_HEIGHT_M = 7.0  # two upper storeys at least
MAX_FLOORS = 60


@dataclass(frozen=True)
class FacadeColumns:
    """The measurable columns of one building in one panorama: top and base elevations (radians) and OSM wall distance."""

    top: np.ndarray
    base: np.ndarray
    distance: np.ndarray


def facade_columns(
    mask: np.ndarray, instances: np.ndarray | None, wall_distance: np.ndarray, level: np.ndarray, roof_rows: dict[int, int] | None = None,
) -> FacadeColumns | None:
    """Columns whose roof line comes from a visual instance (elsewhere the mask top is the OSM height, not a
    measurement), whose base is clearly below the horizon and whose top is not cut by the instance views."""
    height, width = mask.shape
    columns = np.flatnonzero(mask.any(axis=0))
    if len(columns) < MIN_COLUMNS:
        return None
    tops = mask[:, columns].argmax(axis=0)
    if roof_rows:
        # A depth step lowers the top where a farther building continues the mask upward.
        tops = np.maximum(tops, np.array([roof_rows.get(int(column), 0) for column in columns]))
    bases = height - 1 - mask[::-1, columns].argmax(axis=0)
    distance = wall_distance[columns]
    usable = np.isfinite(distance) & (distance >= MIN_DISTANCE_M) & (distance <= MAX_DISTANCE_M) & (tops > 0)
    if instances is not None:
        usable &= instances[tops, columns] > 0
    top = level_elevations(tops, columns, width, height, level)
    base = level_elevations(bases, columns, width, height, level)
    usable &= (base < -math.radians(MIN_DEPRESSION_DEGREES)) & (top < math.radians(CENSORED_ELEVATION_DEGREES))
    if usable.sum() < MIN_COLUMNS:
        return None
    return FacadeColumns(top[usable], base[usable], distance[usable])


def camera_height(columns: list[FacadeColumns]) -> tuple[float, bool]:
    """The panorama's camera height (median of ``d_osm * tan(b)`` over all columns) and whether it was measured."""
    samples = np.concatenate([item.distance * np.tan(-item.base) for item in columns]) if columns else np.zeros(0)
    if len(samples) < MIN_CAMERA_COLUMNS:
        return CAMERA_HEIGHT_M, False  # the analysis default, when too few ground-line columns estimate this panorama's own
    return float(np.clip(np.median(samples), *CAMERA_HEIGHT_RANGE_M)), True


@dataclass(frozen=True)
class ViewHeight:
    image_id: str
    height_m: float
    sigma_m: float
    columns: int
    camera_height_m: float
    camera_height_measured: bool
    osm_distance_m: float
    # d_osm / d_ground: 1 when the refined pose and footprint agree with the ground line.
    pose_distance_ratio: float
    osm_height_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id, "height_m": round(self.height_m, 2), "sigma_m": round(self.sigma_m, 2), "columns": self.columns,
            "camera_height_m": round(self.camera_height_m, 2), "camera_height_measured": self.camera_height_measured,
            "osm_distance_m": round(self.osm_distance_m, 1), "pose_distance_ratio": round(self.pose_distance_ratio, 2),
            "osm_height_m": round(self.osm_height_m, 1),
        }


def view_height(image_id: str, item: FacadeColumns, camera_m: float, measured: bool) -> ViewHeight:
    """Ground-line height of one building in one view, with its error from the camera height and the column scatter."""
    ratio = np.tan(item.top) / np.tan(-item.base)
    heights = camera_m * (1 + ratio)
    value = float(np.median(heights))
    # Columns share one camera height and one mask, so their count does not shrink the error.
    scatter = float(np.percentile(heights, 75) - np.percentile(heights, 25)) / 1.35
    camera_sigma = (0.15 if measured else 0.35) * value  # relative: H scales with h_c
    ground_distance = float(np.median(camera_m / np.tan(-item.base)))
    osm_distance = float(np.median(item.distance))
    return ViewHeight(
        image_id, value, math.hypot(scatter, camera_sigma), len(heights), camera_m, measured, osm_distance,
        osm_distance / ground_distance if ground_distance > 0 else math.inf,
        float(np.median(camera_m + item.distance * np.tan(item.top))),
    )


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def fuse_heights(views: list[ViewHeight]) -> tuple[float, float] | None:
    """Inverse-variance weighted median and its standard error over views, widened when views disagree."""
    if not views:
        return None
    values = np.array([view.height_m for view in views])
    weights = 1 / np.array([view.sigma_m for view in views]) ** 2
    value = weighted_median(values, weights)
    standard = math.sqrt(1 / weights.sum())
    if len(views) > 1:
        standard = max(standard, math.sqrt(float(np.sum(weights * (values - value) ** 2) / weights.sum())))
    return value, standard


def wall_orthophoto(
    image: np.ndarray, mask: np.ndarray, start: np.ndarray, end: np.ndarray, heading_degrees: float, level: np.ndarray,
    top_m: float, camera_m: float, step_m: float = ORTHO_STEP_M,
) -> tuple[np.ndarray, np.ndarray]:
    """The panorama resampled onto one vertical wall: rows are meters above the street (top first), columns meters along it.

    ``start`` and ``end`` are the wall's ends in camera-centered east/north meters. ``image`` may have any resolution
    (gray or RGB; the full-resolution panorama gives the sharpest facade) and ``mask`` the analysis resolution. Returns
    the sampled image and whether each sample falls on the building's own mask (trees, cars and neighbors do not).
    """
    length = float(np.hypot(*(end - start)))
    along = np.arange(step_m / 2, length, step_m)
    up = np.arange(top_m, 0, -step_m)
    if not len(along) or not len(up):
        return np.zeros((0, 0) + image.shape[2:], dtype=image.dtype), np.zeros((0, 0), dtype=bool)
    points = start + (end - start) * (along / length)[:, None]
    east, north = points[:, 0][None, :], points[:, 1][None, :]
    azimuth = np.arctan2(east, north) - math.radians(heading_degrees)
    elevation = np.arctan2(up[:, None] - camera_m, np.hypot(east, north))
    level_direction = np.stack(np.broadcast_arrays(
        np.sin(azimuth) * np.cos(elevation), np.sin(elevation), np.cos(azimuth) * np.cos(elevation),
    ), axis=-1)
    raw = level_direction @ level.T  # panorama frame: L d
    u = (np.arctan2(raw[..., 0], raw[..., 2]) / (2 * math.pi) + 0.5) % 1.0
    v = np.clip(0.5 - np.arcsin(np.clip(raw[..., 1], -1, 1)) / math.pi, 0.0, 1.0 - 1e-9)

    def sample(values: np.ndarray) -> np.ndarray:
        rows, columns = values.shape[:2]
        return values[(v * rows).astype(np.int64), (u * columns).astype(np.int64) % columns]

    return sample(image), sample(mask)


def storey_period(ortho: np.ndarray, valid: np.ndarray, step_m: float = ORTHO_STEP_M) -> tuple[float, float] | None:
    """Storey height (meters) and peak strength from the vertical periodicity of horizontal edges, or None.

    The profile is the mean absolute vertical gradient of each orthophoto row over the building's own pixels;
    the ground storey is left out because shop fronts break its rhythm.
    """
    if ortho.shape[0] < 3 or not valid.any():
        return None
    gradient = np.abs(np.diff(ortho.astype(np.float32), axis=0))
    both = valid[1:] & valid[:-1]
    counts = both.sum(axis=1)
    rows_m = np.arange(len(counts))[::-1] * step_m  # height of each gradient row above the street, top first
    keep = (counts >= max(5, 0.3 * ortho.shape[1])) & (rows_m >= GROUND_STOREY_M)
    if keep.sum() * step_m < MIN_ORTHO_HEIGHT_M:
        return None
    profile = np.where(both, gradient, 0).sum(axis=1)[keep] / counts[keep]
    profile = profile - profile.mean()
    if not np.any(profile):
        return None
    correlation = np.correlate(profile, profile, mode="full")[len(profile) - 1:]
    # Normalize each lag by its overlap, so long lags are not penalized for having fewer samples.
    correlation = correlation / correlation[0] * len(profile) / (len(profile) - np.arange(len(profile)))
    low, high = (round(value / step_m) for value in STOREY_RANGE_M)
    high = min(high, len(correlation) - 2)
    if high <= low:
        return None
    lag = int(np.argmax(correlation[low:high + 1])) + low
    peak = float(correlation[lag])
    if peak < MIN_PERIOD_PEAK or lag in (low, high):
        return None  # no clear rhythm, or the peak is at the edge of the range (a harmonic or a ramp)
    before, after = correlation[lag - 1], correlation[lag + 1]
    curvature = before - 2 * peak + after
    offset = 0.5 * (before - after) / curvature if curvature < 0 else 0.0  # sub-sample peak by a parabola
    return (lag + offset) * step_m, peak


# Window rows (window_storeys): detections on a metric orthophoto, so every size is in meters.
WINDOW_STEP_M = 0.05
WINDOW_HEIGHT_RANGE_M = (0.6, 3.6)
WINDOW_WIDTH_RANGE_M = (0.3, 4.0)
WINDOW_MAX_IMAGE_SHARE = 0.08  # boxes around a whole facade or a group are not windows
WINDOW_ROW_GAP_M = 1.0  # centers closer than this in height belong to one row
WINDOW_MIN_BOXES = 3
FIRST_ROW_CENTER_M = 1.8  # center of ground-storey openings above the street
DOOR_MAX_BOTTOM_M = 1.0  # a door whose bottom is higher opens onto a balcony
ROW_BANDWIDTH_M = 0.35
ROW_MIN_DENSITY = 0.9  # at least about one opening per row
ROW_MAX_GAP_STOREYS = 2.5  # rows farther apart (two storeys missed) belong to another surface, e.g. a building behind
# A rectified facade shows rows of several windows; fewer supported rows mean a skewed wall (pose error) or clutter.
ROW_MIN_SUPPORTED = 3
ROW_SUPPORT_WINDOWS = 2
ROW_SUPPORT_M = 0.6
WINDOW_ABOVE_MASK_M = 7.0  # two storeys above the mask top: the mask is often cut low, the sky above holds nothing
# The orthophoto reaches what the panorama can show, not the measured height: a roof line measured low (a mask cut
# by a tree or by the instance view) must not cut the upper storeys off the image the detector sees.
WINDOW_MAX_ELEVATION_DEGREES = 72.0
WINDOW_MAX_TOP_M = 45.0
# Detection runs on overlapping horizontal strips, each enlarged by the detector's resize, so upper storeys are seen
# at the size of lower ones. The overlap exceeds the tallest opening, so every opening is whole in one strip.
WINDOW_STRIP_M = 9.0
WINDOW_STRIP_OVERLAP_M = 4.0
WINDOW_NMS_IOU = 0.5


def window_detections(
    detections: list[tuple[tuple[float, float, float, float], str, float]], image_size: tuple[int, int], top_m: float,
    step_m: float = WINDOW_STEP_M,
) -> list[dict[str, Any]]:
    """Detections ``((x0, y0, x1, y1), label, score)`` in orthophoto pixels as metric openings, implausible ones removed.

    Kept: windows of a window's size, and doors that reach the street (they mark the ground storey). Boxes around a
    whole facade or a group of windows are dropped by their share of the image.
    """
    width, height = image_size
    openings = []
    for (x0, y0, x1, y1), label, score in detections:
        box_width, box_height = (x1 - x0) * step_m, (y1 - y0) * step_m
        bottom = top_m - y1 * step_m
        if (x1 - x0) * (y1 - y0) > WINDOW_MAX_IMAGE_SHARE * width * height:
            continue
        if not WINDOW_HEIGHT_RANGE_M[0] <= box_height <= WINDOW_HEIGHT_RANGE_M[1] or not WINDOW_WIDTH_RANGE_M[0] <= box_width <= WINDOW_WIDTH_RANGE_M[1]:
            continue
        kind = "door" if "door" in label else "window"
        if kind == "door" and bottom > DOOR_MAX_BOTTOM_M:
            kind = "window"  # a balcony door is a window of its storey
        openings.append({"kind": kind, "center_m": round(top_m - (y0 + y1) / 2 * step_m, 2), "height_m": round(box_height, 2),
                         "width_m": round(box_width, 2), "score": round(float(score), 3)})
    return openings


def opening_rows(centers: list[float], method: str = "kde") -> list[float]:
    """Heights of the rows of openings: peaks of a Gaussian kernel density of their centers (``kde``, after the
    Facade2Floorcount pipeline) or groups separated by gaps of ``WINDOW_ROW_GAP_M`` (``gap``)."""
    if not centers:
        return []
    ordered = sorted(centers)
    if method == "gap":
        rows: list[list[float]] = [[ordered[0]]]
        for center in ordered[1:]:
            if center - rows[-1][-1] > WINDOW_ROW_GAP_M:
                rows.append([center])
            else:
                rows[-1].append(center)
        return [float(np.median(row)) for row in rows]
    from scipy.signal import find_peaks

    grid = np.arange(ordered[0] - 1.0, ordered[-1] + 1.0, 0.05)
    density = np.exp(-0.5 * ((grid[:, None] - np.array(ordered)[None, :]) / ROW_BANDWIDTH_M) ** 2).sum(axis=1)
    peaks, _ = find_peaks(density, height=ROW_MIN_DENSITY, distance=max(1, round(STOREY_RANGE_M[0] * 0.8 / 0.05)))
    return [float(grid[peak]) for peak in peaks]


def window_storeys(openings: list[dict[str, Any]], method: str = "kde") -> dict[str, Any] | None:
    """Storeys from metric openings (``window_detections``), or None when the rhythm is unclear.

    The storey height is the median gap between consecutive rows, which survives missed windows and missed rows;
    the storeys are the rows spanned from the lowest to the highest, plus the storeys below the lowest row when no
    ground-storey opening was found (shop fronts are often not detected).
    """
    if sum(opening["kind"] == "window" for opening in openings) < WINDOW_MIN_BOXES:
        return None
    levels = opening_rows([opening["center_m"] for opening in openings], method)
    gaps = [upper - lower for lower, upper in zip(levels, levels[1:]) if STOREY_RANGE_M[0] <= upper - lower <= STOREY_RANGE_M[1] + 0.4]
    if not gaps:
        return None
    period = float(np.median(gaps))
    # The longest run of rows without a gap of more than ROW_MAX_GAP_STOREYS storeys: the facade itself.
    runs: list[list[float]] = [[levels[0]]]
    for level in levels[1:]:
        if level - runs[-1][-1] > ROW_MAX_GAP_STOREYS * period:
            runs.append([level])
        else:
            runs[-1].append(level)
    levels = max(runs, key=lambda run: (len(run), -run[0]))
    windows = [opening["center_m"] for opening in openings if opening["kind"] == "window"]
    supported = sum(sum(abs(center - level) < ROW_SUPPORT_M for center in windows) >= ROW_SUPPORT_WINDOWS for level in levels)
    if supported < ROW_MIN_SUPPORTED:
        return None
    spanned = round((levels[-1] - levels[0]) / period) + 1
    below = max(0, round((levels[0] - FIRST_ROW_CENTER_M) / period))
    return {"floors": int(min(MAX_FLOORS, spanned + below)), "storey_m": round(period, 2), "rows": [round(level, 2) for level in levels],
            "method": method, "openings": openings}


class WindowDetector:
    """Grounding DINO prompted with "window. door." (the instance stage's detector, already in the model cache)."""

    def __init__(self, model_root: Path, model_id: str = "IDEA-Research/grounding-dino-tiny", threshold: float = 0.25) -> None:
        import torch
        import transformers

        self.torch, self.threshold = torch, threshold
        self.processor = transformers.AutoProcessor.from_pretrained(model_id, cache_dir=Path(model_root))
        self.model = transformers.AutoModelForZeroShotObjectDetection.from_pretrained(model_id, cache_dir=Path(model_root)).eval()
        self.model_id = model_id

    def __call__(self, image: np.ndarray) -> list[tuple[tuple[float, float, float, float], str, float]]:
        picture = Image.fromarray(image.astype(np.uint8))
        inputs = self.processor(images=picture, text="window. door.", return_tensors="pt")
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        detected = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.threshold, text_threshold=self.threshold, target_sizes=[picture.size[::-1]],
        )[0]
        labels = detected.get("text_labels", detected.get("labels"))
        return [
            (tuple(float(value) for value in box), str(label), float(score))
            for box, label, score in zip(detected["boxes"].tolist(), labels, detected["scores"].tolist())
        ]


def orthophoto_top(start: np.ndarray, end: np.ndarray, camera_m: float, height_m: float) -> float:
    """Top of a wall's orthophoto in meters: as high as the panorama shows the wall (WINDOW_MAX_ELEVATION_DEGREES at
    its median distance, capped at WINDOW_MAX_TOP_M), and never below the measured roof line plus two meters."""
    along = np.linspace(0.0, 1.0, 9)[:, None]
    distance = float(np.median(np.hypot(*(start + (end - start) * along).T)))
    reach = camera_m + distance * math.tan(math.radians(WINDOW_MAX_ELEVATION_DEGREES))
    return float(max(height_m + 2.0, min(WINDOW_MAX_TOP_M, reach)))


def _box_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1]) - inter)


def strip_detections(
    detector: Any, image: np.ndarray, step_m: float = WINDOW_STEP_M, strip_m: float = WINDOW_STRIP_M,
    overlap_m: float = WINDOW_STRIP_OVERLAP_M,
) -> list[tuple[tuple[float, float, float, float], str, float]]:
    """``detector`` run on overlapping horizontal strips of ``image``, boxes in image pixels, duplicates suppressed.

    A box touching an inner strip edge is cut by it and dropped: the overlap is taller than any opening, so the
    neighboring strip holds it whole.
    """
    height = image.shape[0]
    strip, overlap = round(strip_m / step_m), round(overlap_m / step_m)
    if height <= strip:
        return detector(image)
    starts = list(range(0, height - strip, strip - overlap)) + [height - strip]
    found = []
    for top in starts:
        bottom = top + strip
        for (x0, y0, x1, y1), label, score in detector(image[top:bottom]):
            if (top > 0 and y0 <= 1) or (bottom < height and y1 >= strip - 1):
                continue
            found.append(((x0, y0 + top, x1, y1 + top), label, score))
    kept: list[tuple[tuple[float, float, float, float], str, float]] = []
    for item in sorted(found, key=lambda item: -item[2]):
        if all(_box_iou(item[0], other[0]) < WINDOW_NMS_IOU for other in kept):
            kept.append(item)
    return kept


# Depth step (depth_roof_rows): a building behind the facade, seen above its roof line, is farther away.
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"  # Apache-2.0
DEPTH_TILE_WIDTH, DEPTH_TILE_HEIGHT = 384, 576
DEPTH_PITCH_DEGREES = 25.0
DEPTH_JUMP = 0.12  # relative drop of disparity between neighboring rows that marks another surface
DEPTH_MIN_RUN = 4  # rows below the step that define the facade's disparity there
DEPTH_MIN_ABOVE_SHARE = 0.08  # the farther part must span this share of the column


class DepthEstimator:
    """Relative inverse depth from Depth Anything V2 Small, for one perspective view at a time."""

    def __init__(self, model_root: Path, model_id: str = DEPTH_MODEL_ID) -> None:
        import torch
        import transformers

        self.torch = torch
        self.processor = transformers.AutoImageProcessor.from_pretrained(model_id, cache_dir=Path(model_root))
        self.model = transformers.AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=Path(model_root)).eval()
        self.model_id = model_id

    def __call__(self, image: np.ndarray) -> np.ndarray:
        inputs = self.processor(images=Image.fromarray(image.astype(np.uint8)), return_tensors="pt")
        with self.torch.inference_mode():
            predicted = self.model(**inputs).predicted_depth
        resized = self.torch.nn.functional.interpolate(predicted[:, None], size=image.shape[:2], mode="bilinear", align_corners=False)
        return resized[0, 0].numpy()


def disparity_cut(disparity: np.ndarray, inside: np.ndarray, cos_elevation: np.ndarray) -> int | None:
    """Row (counted from the top) where a column's own surface ends, or None.

    A vertical wall at horizontal distance ``d`` is ``d / cos(e)`` away at elevation ``e``, so its relative
    disparity follows ``a cos(e) + b`` (the model's output is affine in inverse depth). The fit uses the lowest third of
    the column, which is the facade. Scanning up, the cut is the first row above which almost the whole rest of the
    column (its 90th percentile) is farther than the wall would be: a cable, a lamp or a balcony is a thin band
    after which the facade comes back, and does not cut.
    """
    rows = np.flatnonzero(inside)
    if len(rows) < 3 * DEPTH_MIN_RUN:
        return None
    top, bottom = rows[0], rows[-1]
    lower = rows[rows >= bottom - (bottom - top) // 3]
    design = np.column_stack((cos_elevation[lower], np.ones(len(lower))))
    (slope, offset), *_ = np.linalg.lstsq(design, disparity[lower], rcond=None)
    if slope <= 0:
        return None  # no usable wall profile (the lower third is not one surface)
    residual = (disparity - (slope * cos_elevation + offset)) / (slope * cos_elevation)
    minimum_above = max(DEPTH_MIN_RUN, int(DEPTH_MIN_ABOVE_SHARE * (bottom - top)))
    for row in range(int(lower[0]), top + minimum_above - 1, -1):
        if residual[row - 1] >= -DEPTH_JUMP:
            continue
        above = residual[top:row][inside[top:row]]
        if len(above) >= minimum_above and np.percentile(above, 90) < -DEPTH_JUMP:
            return int(row)
    return None


def depth_roof_rows(picture: np.ndarray, mask: np.ndarray, estimator: DepthEstimator) -> dict[int, int]:
    """``{mask column: mask row}`` of the facade's real top where depth shows another surface above it.

    The building is viewed in a portrait perspective tile pitched up, depth is estimated on the tile, and every tile
    column is cut at its first disparity drop. Walls lean slightly in a tilted capture, which only blurs the cut.
    """

    height, width = mask.shape
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns):
        return {}
    angles = (columns + 0.5) / width * 2 * math.pi - math.pi
    yaw = float(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))
    spread = float(np.degrees(np.max(np.abs(np.angle(np.exp(1j * (angles - yaw)))))))
    field = float(np.clip(2 * spread + 10, 50, 100))
    tile, source_x, source_y = perspective_tile(picture, yaw, math.radians(DEPTH_PITCH_DEGREES), DEPTH_TILE_WIDTH, field, DEPTH_TILE_HEIGHT)
    mask_x = (source_x.astype(np.int64) * width) // picture.shape[1]
    mask_y = (source_y.astype(np.int64) * height) // picture.shape[0]
    inside = mask[mask_y, mask_x]
    if inside.sum() < 100:
        return {}
    disparity = estimator(tile)
    cos_elevation = np.cos((0.5 - (source_y + 0.5) / picture.shape[0]) * math.pi)
    cuts: dict[int, int] = {}
    for tile_column in range(tile.shape[1]):
        row = disparity_cut(disparity[:, tile_column], inside[:, tile_column], cos_elevation[:, tile_column])
        if row is None:
            continue
        column, cut = int(mask_x[row, tile_column]), int(mask_y[row, tile_column])
        cuts[column] = max(cuts.get(column, 0), cut)  # several tile columns can fall on one mask column: keep the lowest top
    return cuts


def floors_from_height(height_m: float, storey_m: float = DEFAULT_STOREY_M) -> int:
    """Storeys above ground under a roof line ``height_m`` high: one ground storey, then upper storeys of ``storey_m``."""
    upper = (height_m - PARAPET_M - GROUND_STOREY_M) / storey_m
    return int(min(MAX_FLOORS, max(1, 1 + round(upper))))


def _load_png(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        return np.asarray(source)


def panorama_measurements(
    dataset_dir: Path, image: dict[str, Any], analysis: dict[str, Any], windows: WindowDetector | None = None,
    depth: DepthEstimator | None = None,
) -> dict[str, dict[str, Any]]:
    """``{osm_id: {"height": ViewHeight, "storey": (meters, peak) | None, "windows": dict | None}}`` for the clean views
    of one panorama; window rows only with a ``windows`` detector."""

    image_id = str(analysis["image_id"])
    records = {ordinal: record for ordinal, record in analysis.get("building_ids", {}).items()
               if (record.get("mask_quality") or {}).get("ok", True)}
    if not records:
        return {}
    analysis_dir = dataset_dir / "analysis"
    ids = _load_png(analysis_dir / f"{image_id}-ids.png").astype(np.int32)
    instances_path = analysis_dir / f"{image_id}-instances.png"
    instances = _load_png(instances_path) if instances_path.is_file() else None
    height, width = ids.shape
    pose = analysis["refined_pose"]
    latitude, longitude, heading = float(pose["latitude"]), float(pose["longitude"]), float(pose["heading_degrees"])
    camera_up = camera_up_vector(analysis.get("camera_up"))
    level = level_matrix(camera_up)
    # The walls the analysis rendered (wall_rendering.render_facade_owners), with the scene kept for the orthophotos.
    # The footprints must be the ones the analysis used (the cell for the recorded GPS position, as analysis loads them).
    recorded = panorama_coordinates(image)
    features = nearby_buildings(recorded[1], recorded[0]) if recorded is not None else []
    if recorded is None or footprints_sha256(features) != analysis.get("footprints_sha256"):
        raise ValueError("the cached footprints differ from the analysis' (run city-analyser-osm verify)")
    scene = facade_geometry.build_scene(features, latitude, longitude)
    facades = facade_geometry.visible_facades(scene)
    owners, wall_depth, candidates, _ = render_scene_owners(scene, facades, heading, width, height)
    owners, wall_depth = leveled((owners, wall_depth), camera_up)
    rendered = {str(feature["properties"]["osm_id"]): index for index, feature in enumerate(candidates, start=1)}
    picture = None
    local_file = image.get("local_file")
    if isinstance(local_file, str) and (dataset_dir / local_file).is_file():
        with Image.open(dataset_dir / local_file) as source:
            picture = np.asarray(source.convert("RGB"))  # full resolution: the orthophotos resample it directly
    found: dict[str, tuple[np.ndarray, FacadeColumns]] = {}
    for ordinal, record in records.items():
        number = rendered.get(record["osm_id"])
        if number is None:
            continue
        mask = ids == int(ordinal)
        roof_rows = depth_roof_rows(picture, mask, depth) if depth is not None and picture is not None else None
        item = facade_columns(mask, instances, np.where(owners == number, wall_depth, np.inf).min(axis=0), level, roof_rows)
        if item is not None:
            found[record["osm_id"]] = (mask, item)
    if not found:
        return {}
    camera_m, measured = camera_height([item for _, item in found.values()])
    results: dict[str, dict[str, Any]] = {}
    for osm_id, (mask, item) in found.items():
        view = view_height(image_id, item, camera_m, measured)
        storey, rows = None, None
        walls = [facade for facade in facades if str(scene.features[facade.feature_index]["properties"]["osm_id"]) == osm_id]
        if picture is not None and walls:
            # The building's longest visible wall interval carries the clearest rhythm.
            wall = max(walls, key=lambda facade: float(np.hypot(*(facade.end - facade.start))))
            top_m = orthophoto_top(wall.start, wall.end, camera_m, view.height_m)
            ortho, own = wall_orthophoto(picture, mask, wall.start, wall.end, heading, level, top_m, camera_m, WINDOW_STEP_M)
            if ortho.size:
                storey = storey_period(ortho.mean(axis=2), own, WINDOW_STEP_M)
                mask_rows = np.flatnonzero(own.any(axis=1))
                if windows is not None and len(mask_rows):
                    # Pixels off the building's mask are darkened, not removed: windows straddle mask edges, and the
                    # mask top is often lower than the real roof line. Sky far above the mask is not searched.
                    first = max(0, int(mask_rows[0]) - round(WINDOW_ABOVE_MASK_M / WINDOW_STEP_M))
                    shown = np.where(own[first:, :, None], ortho[first:], ortho[first:] // 2)
                    crop_top_m = top_m - first * WINDOW_STEP_M
                    openings = window_detections(strip_detections(windows, shown), (shown.shape[1], shown.shape[0]), crop_top_m)
                    rows = window_storeys(openings) or {"floors": None, "openings": openings}
        results[osm_id] = {"height": view, "storey": storey, "windows": rows}
    return results


def dataset_measurements(
    dataset_dir: Path, manifest: dict[str, Any], log: Any = print, windows: WindowDetector | None = None,
    depth: DepthEstimator | None = None,
) -> dict[str, dict[str, list[Any]]]:
    """``{osm_id: {"heights": [ViewHeight], "storeys": [(image_id, meters, peak)], "windows": [(image_id, rows)]}}``
    over every current analysis."""

    images = {str(image["id"]): image for image in manifest.get("images", []) if isinstance(image, dict) and "id" in image}
    buildings: dict[str, dict[str, list[Any]]] = {}
    for path in panorama_analysis_files(dataset_dir):
        analysis = json.loads(path.read_text(encoding="utf-8"))
        if analysis.get("version") != ANALYSIS_VERSION or str(analysis.get("image_id")) not in images:
            continue
        try:
            measured = panorama_measurements(dataset_dir, images[str(analysis["image_id"])], analysis, windows, depth)
        except (OSError, KeyError, ValueError) as error:
            log(f"  {path.stem}: skipped ({type(error).__name__}: {error})")
            continue
        for osm_id, result in measured.items():
            entry = buildings.setdefault(osm_id, {"heights": [], "storeys": [], "windows": []})
            entry["heights"].append(result["height"])
            if result["storey"] is not None:
                entry["storeys"].append((str(analysis["image_id"]), *result["storey"]))
            if result.get("windows") is not None:
                entry["windows"].append((str(analysis["image_id"]), result["windows"]))
    return buildings


def building_geometry(
    building_id: str, heights: list[ViewHeight], storeys: list[tuple[str, float, float]],
    windows: list[tuple[str, dict[str, Any]]] | None = None,
) -> BuildingAttributes:
    """Height, storey height and storeys of one building from its views, abstaining with a reason when unsure.

    Storeys come from window rows when any view has them (the median over views), otherwise from the height.
    """
    evidence = [view.to_dict() for view in sorted(heights, key=lambda view: view.sigma_m)]
    fused = fuse_heights(heights)
    predictions: dict[str, Prediction] = {}
    if fused is None:
        reason = "no clean view shows both the roof line and the base of the facade"
        predictions["height_m"] = abstain_numeric("height_m", SOURCE, reason)
        predictions["floors"] = abstain_numeric("floors", SOURCE, reason)
    else:
        value, sigma = fused
        if sigma > MAX_RELATIVE_SPREAD * value:
            reason = f"views disagree: {value:.1f} m +/- {sigma:.1f} m"
            predictions["height_m"] = NumericPrediction("height_m", round(value, 1), round(sigma, 1), SOURCE, True, reason)
            predictions["floors"] = abstain_numeric("floors", SOURCE, reason)
        else:
            predictions["height_m"] = NumericPrediction("height_m", round(value, 1), round(sigma, 1), SOURCE)
            floors = floors_from_height(value)
            low, high = floors_from_height(value - sigma), floors_from_height(value + sigma)
            predictions["floors"] = NumericPrediction("floors", float(floors), float(max(floors - low, high - floors)), SOURCE)
    window_floors = [rows["floors"] for _, rows in windows or [] if rows.get("floors") is not None]
    if window_floors:
        floors = float(np.median(window_floors))
        predictions["floors"] = NumericPrediction("floors", float(round(floors)), float(max(abs(value - floors) for value in window_floors)), WINDOW_SOURCE)
    periods = [period for _, period, _ in storeys]
    predictions["storey_height_m"] = (
        NumericPrediction("storey_height_m", round(float(np.median(periods)), 2), round(float(np.std(periods)), 2) if len(periods) > 1 else None, SOURCE)
        if periods else abstain_numeric("storey_height_m", SOURCE, "no view shows a regular rhythm of storeys")
    )
    run = {
        "geometry_version": GEOMETRY_VERSION, "ground_storey_m": GROUND_STOREY_M, "default_storey_m": DEFAULT_STOREY_M, "parapet_m": PARAPET_M,
        "storey_periods": [{"image_id": image_id, "storey_m": round(period, 2), "peak": round(peak, 3)} for image_id, period, peak in storeys],
        "window_rows": [{"image_id": image_id, **rows} for image_id, rows in windows or []],
    }
    return BuildingAttributes(building_id, PROVIDER, predictions, evidence=evidence, run=run)
