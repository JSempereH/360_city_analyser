"""OSM-guided building segmentation for local equirectangular panoramas.

The optional ML dependencies are loaded only when an analysis job starts, so the
viewer and dataset tools remain usable on a machine without PyTorch installed.
"""

from __future__ import annotations

import importlib
import io
import json
import math
import os
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image

from .analysis_cache import (
    analysis_cache_matches,
    analysis_input_sha256,
    atomic_write_bytes,
    file_sha256,
    sfm_input_sha256,
)
from .building_instances import (
    instance_coverage,
    instance_settings,
    load_instance_models,
    segment_instances,
)
from .footprint_corrections import footprints_sha256
from .image_quality import panorama_quality, quality_thresholds
from .osm_footprints import (
    building_height,
    building_height_source,
    facade_bottom_height,
    facade_render_height,
    heights_hidden,
    nearby_buildings,
)
from .pose_corrections import pose_correction
from .pose_search import refine_camera_pose
from .semantic_segmentation import (
    ANALYSIS_MAX_WIDTH,
    HORIZONTAL_YAWS,
    MASK2FORMER_SCORES_VERSION,
    PERSPECTIVE_FOV_DEGREES,
    PERSPECTIVE_PITCHES_DEG,
    cached_model_revision,
    confident,
    inference_device,
    load_analysis_panorama,
    load_segmentation_model,
    may_use_mask2former,
    require_torch,
    segmentation_minimum_confidence,
    segmentation_model_spec,
    semantic_confidences,
    semantic_stage_identity,
)
from .stage_cache import load_stage, save_stage, stage_key
from .wall_rendering import CAMERA_HEIGHT_M, camera_up_vector, render_facade_owners

MODEL_VERSION = "mask2former-mapillary-high-segformer-confidence-fusion-osm-multipolygons"
ANALYSIS_VERSION = 33
# Footprint diagnostics (heuristic thresholds, see docs/footprint-corrections.md).
# Evidence regions smaller than this share of the panorama are not reported.
FOOTPRINT_DIAGNOSTIC_MIN_SHARE = 0.005
UNSUPPORTED_FOOTPRINT_MAX_BUILDING_SHARE = 0.1
UNSUPPORTED_FOOTPRINT_MAX_VEGETATION_SHARE = 0.5
# Pose corrections shorter than this are GPS noise, not a footprint hint.
POSE_OFFSET_DIAGNOSTIC_MIN_M = 1.0
# Model-stage outputs are cached separately from the analysis artifacts (see
# stage_cache). Bump these only when a stage's own output changes.
INSTANCE_STAGE_VERSION = 1
# Projection-only pieces of mask smaller than this share of the panorama are speckle; holes as small are closed.
FALLBACK_MIN_PIECE_SHARE = 0.0002
# An instance names one footprint only when most of it lies on projected
# facades and one footprint clearly dominates those pixels.
INSTANCE_MIN_PROJECTED_SHARE = 0.3
INSTANCE_MIN_OWNER_SHARE = 0.6
# Narrower facade slivers inside a detected building are merged into a neighbor.
INSTANCE_MIN_FACADE_DEGREES = 2.0
# A dominant footprint still leaves the instance to be split by columns when another footprint wins a continuous
# run this wide and holds this share of the projected votes: the detector saw two attached facades as one.
INSTANCE_SEAM_MIN_DEGREES = 3.0
INSTANCE_SEAM_MIN_SHARE = 0.15


def _sfm_depth_samples_from_payload(payload: object, image_id: str) -> list[dict[str, float]]:
    if (
        not isinstance(payload, dict) or payload.get("version") != 3
        or str(payload.get("image_id")) != image_id
    ):
        return []
    samples = payload.get("depth_samples")
    if not isinstance(samples, list):
        return []
    valid = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        try:
            u, v, distance = float(sample["u"]), float(sample["v"]), float(sample["distance_m"])
            track_length = int(sample["track_length"])
            reprojection_error = float(sample["reprojection_error_px"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            0 <= u < 1 and 0 <= v < 1 and math.isfinite(distance) and distance > 0
            and track_length >= 2 and math.isfinite(reprojection_error) and 0 <= reprojection_error <= 8
        ):
            valid.append({"u": u, "v": v, "distance_m": distance, "track_length": track_length, "reprojection_error_px": reprojection_error})
    return valid


def _sfm_depth_samples(data_root: Path, dataset_id: str, image_id: str) -> list[dict[str, float]]:
    """Load sparse metric depths written by the compatible SfM refinement cache."""
    from .sfm_refinement import (
        load_sfm_refinement,  # here: sfm_refinement imports this module
    )

    return _sfm_depth_samples_from_payload(load_sfm_refinement(data_root, dataset_id, image_id), image_id)


def _sfm_depth_conflicts(depth_buffer: Any, samples: list[dict[str, float]]) -> tuple[Any, Any, Any]:
    """Mark sparse 3D points that contradict an OSM facade's expected ray depth."""
    known = np.zeros(depth_buffer.shape, dtype=bool)
    foreground = np.zeros(depth_buffer.shape, dtype=bool)
    background = np.zeros(depth_buffer.shape, dtype=bool)
    height, width = depth_buffer.shape
    for sample in samples:
        x = min(width - 1, int(sample["u"] * width))
        y = min(height - 1, int(sample["v"] * height))
        radius = max(1, round(width / 1024))
        for sample_y in range(max(0, y - radius), min(height, y + radius + 1)):
            for sample_x in range(max(0, x - radius), min(width, x + radius + 1)):
                horizontal_depth = float(depth_buffer[sample_y, sample_x])
                if not math.isfinite(horizontal_depth):
                    continue
                elevation = (0.5 - (sample_y + 0.5) / height) * math.pi
                expected_distance = horizontal_depth / max(math.cos(elevation), 0.1)
                tolerance = max(3.0, expected_distance * 0.2)
                known[sample_y, sample_x] = True
                if sample["distance_m"] < expected_distance - tolerance:
                    foreground[sample_y, sample_x] = True
                elif sample["distance_m"] > expected_distance + tolerance:
                    background[sample_y, sample_x] = True
    return known, foreground, background


def _absorb_narrow_runs(column_owner: Any, columns: Any, minimum: int) -> None:
    """Give facade slivers narrower than ``minimum`` columns to a wider neighbor.

    A footprint that projects onto a handful of columns inside a detected
    building is usually pose or OSM noise, not a separate visible facade.
    """
    if len(columns) < 2:
        return
    values = column_owner[columns]
    breaks = np.flatnonzero((np.diff(values) != 0) | (np.diff(columns) != 1)) + 1
    runs = [list(run) for run in np.split(np.arange(len(columns)), breaks)]
    changed = True
    while changed and len(runs) > 1:
        changed = False
        widths = [len(run) for run in runs]
        index = int(np.argmin(widths))
        if widths[index] >= minimum:
            break
        neighbors = [candidate for candidate in (index - 1, index + 1) if 0 <= candidate < len(runs)]
        target = max(neighbors, key=lambda candidate: widths[candidate])
        values[runs[index]] = values[runs[target][0]]
        runs[target] = sorted(runs[target] + runs[index])
        del runs[index]
        changed = True
    column_owner[columns] = values


def _drop_fallback_slivers(labels: Any, outside_instances: Any, evidence: Any, bins: int) -> Any:
    """Remove projection-only labels that cover only a sliver of columns.

    Outside detected instances the labels come from projected footprints alone;
    a footprint showing through a few columns there is typically a pose error
    or a sky/semantic false positive rather than a visible facade.
    """
    fallback = outside_instances & evidence & (labels > 0)
    if not fallback.any():
        return labels
    width = labels.shape[1]
    minimum = max(1, round(width * INSTANCE_MIN_FACADE_DEGREES / 360))
    rows, columns = np.nonzero(fallback)
    present = np.zeros((bins, width), dtype=bool)
    present[labels[rows, columns], columns] = True
    narrow = present.sum(axis=1) < minimum
    narrow[0] = False
    if not narrow.any():
        return labels
    cleaned = labels.copy()
    cleaned[outside_instances & narrow[labels]] = 0
    return cleaned


def _clean_fallback(labels: Any, evidence: Any, outside_instances: Any) -> Any:
    """Building evidence without speckle where only the projected footprints name the pixels.

    Outside detected instances the semantic mask decides the extent, and it is
    noisy: loose blobs and pinholes that make a mask look mottled. Pieces smaller
    than ``FALLBACK_MIN_PIECE_SHARE`` of the panorama are dropped there and holes
    as small are closed; instance (SAM) pixels are left exactly as they are.
    """
    from scipy import ndimage

    minimum = FALLBACK_MIN_PIECE_SHARE * labels.size
    named = outside_instances & (labels > 0)
    fallback = named & evidence
    if not fallback.any():
        return evidence
    pieces = ndimage.label(fallback)[0]
    small = np.bincount(pieces.ravel()) < minimum
    small[0] = False
    kept = fallback & ~small[pieces]
    # Holes are the 4-connected pieces of the complement that do not touch the image border: the same pixels as
    # binary_fill_holes(kept) & ~kept, found with one labeling instead of an iterative dilation.
    holes, count = ndimage.label(~kept)
    closable = np.bincount(holes.ravel(), minlength=count + 1) < minimum
    closable[np.unique(np.concatenate((holes[0], holes[-1], holes[:, 0], holes[:, -1])))] = False
    closable[0] = False
    return (evidence & ~(fallback & small[pieces])) | (closable[holes] & named)


def _instance_labels(instance_map: Any, evidence: Any, owners: Any, bins: int) -> tuple[Any, list[dict[str, Any]]]:
    """Name every visual instance's pixels with OSM ordinals.

    The instance mask decides a building's extent (roof line, sky, trees); the
    projected footprints only name it:

    * ``whole``: one footprint dominates the instance, which takes its name.
    * ``columns``: the detector merged attached facades (a block of row
      houses is one "building" to it). Walls are vertical, so facade seams
      are panorama columns: each column takes the footprint projected most
      in it and the label spans the instance's full height.
    * ``abstain``: the instance mostly lies where no footprint projects.
    """
    from scipy import ndimage

    width = owners.shape[1]
    labels = np.zeros_like(owners)
    count = int(instance_map.max()) + 1
    votes = np.bincount(
        instance_map[evidence].astype(np.int64) * bins + owners[evidence], minlength=count * bins,
    ).reshape(count, bins)
    minimum_run = max(1, round(width * INSTANCE_MIN_FACADE_DEGREES / 360))
    # Each instance is examined inside its bounding box only, not over the whole panorama.
    boxes = ndimage.find_objects(instance_map, max_label=count - 1)

    def column_owners(mask: Any, box: tuple[slice, slice]) -> tuple[Any, Any]:
        """Each column of the instance named by the footprint projected most in it (walls are vertical).

        ``mask`` is the instance inside ``box``; the columns returned are panorama columns.
        """
        local_owners = owners[box]
        rows, columns = np.nonzero(mask & evidence[box] & (local_owners > 0))
        column_votes = np.zeros((width, bins), dtype=np.int64)
        np.add.at(column_votes, (columns + box[1].start, local_owners[rows, columns]), 1)
        voted = np.flatnonzero(column_votes.sum(axis=1))
        column_owner = column_votes.argmax(axis=1)
        # Columns without projected votes take the nearest voted column.
        instance_columns = np.flatnonzero(mask.any(axis=0)) + box[1].start
        position = np.clip(np.searchsorted(voted, instance_columns), 1, len(voted) - 1) if len(voted) > 1 else np.zeros(len(instance_columns), dtype=np.int64)
        if len(voted) > 1:
            left, right = voted[position - 1], voted[position]
            position = np.where(instance_columns - left <= right - instance_columns, position - 1, position)
        column_owner[instance_columns] = column_owner[voted[position]]
        _absorb_narrow_runs(column_owner, instance_columns, minimum_run)
        return column_owner, instance_columns

    details = []
    for label in range(1, count):
        total = int(votes[label].sum())
        projected = int(votes[label, 1:].sum())
        if not total:
            continue
        best = int(np.argmax(votes[label, 1:])) + 1 if projected else 0
        share = float(votes[label, best] / projected) if projected else 0.0
        box = boxes[label - 1]
        mask = instance_map[box] == label
        owned = column_owners(mask, box) if projected >= INSTANCE_MIN_PROJECTED_SHARE * total else None
        if owned is None:
            mode, ordinals = "abstain", []
        elif share >= INSTANCE_MIN_OWNER_SHARE and not _second_facade(owned, best, votes[label], projected, width):
            mode, ordinals = "whole", [best]
            labels[box][mask] = best
        else:
            mode = "columns"
            column_owner, instance_columns = owned
            mask_rows, mask_columns = np.nonzero(mask)
            labels[box][mask_rows, mask_columns] = column_owner[mask_columns + box[1].start]
            ordinals = sorted(int(value) for value in np.unique(column_owner[instance_columns]) if value)
        details.append({
            "instance": label, "evidence_pixels": total, "mode": mode,
            "projected_share": round(projected / total, 3), "owner_share": round(share, 3), "ordinals": ordinals,
        })
    return labels, details


def _second_facade(owned: tuple[Any, Any], best: int, votes: Any, projected: int, width: int) -> bool:
    """Whether a footprint other than ``best`` wins a continuous run of the instance's columns at least
    ``INSTANCE_SEAM_MIN_DEGREES`` wide while holding ``INSTANCE_SEAM_MIN_SHARE`` of its projected votes."""
    column_owner, columns = owned
    if len(columns) < 2:
        return False
    values = column_owner[columns]
    breaks = np.flatnonzero((np.diff(values) != 0) | (np.diff(columns) != 1)) + 1
    minimum = max(1, round(width * INSTANCE_SEAM_MIN_DEGREES / 360))
    for run in np.split(np.arange(len(columns)), breaks):
        owner = int(values[run[0]])
        if owner and owner != best and len(run) >= minimum and votes[owner] >= INSTANCE_SEAM_MIN_SHARE * projected:
            return True
    return False


def _continue_upward(labels: Any, evidence: Any, owners: Any, open_space: Any) -> Any:
    """Extend each label up its column through unclaimed building pixels.

    OSM heights are often too low, and every view stops at some elevation, so
    a facade's top floors can be left unlabeled although the semantic mask
    sees them. A pixel inherits the label below it only when it is building
    evidence, no projected footprint claims it, and ``open_space`` allows it.
    """
    continued = labels.copy()
    allowed = evidence & (continued == 0) & (owners == 0) & open_space
    for row in range(continued.shape[0] - 2, -1, -1):
        take = allowed[row] & (continued[row + 1] > 0)
        if take.any():
            continued[row, take] = continued[row + 1, take]
    return continued if np.any(continued != labels) else labels


def _assign_buildings_detailed(
    buildings: Any, vegetation: Any, features: list[dict[str, Any]], camera_latitude: float, camera_longitude: float, heading_degrees: float,
    sfm_depth_samples: list[dict[str, float]] | None = None, instance_map: Any = None, instance_coverage: Any = None,
    diagnostics: list[dict[str, Any]] | None = None, camera_up: tuple[float, float, float] | None = None,
    projection: dict[str, Any] | None = None,
) -> tuple[Any, Any, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Name building pixels with footprints; append footprint diagnostics to ``diagnostics`` and put the projected
    walls (``owners``, ``depth``) in ``projection`` if given."""
    height, width = buildings.shape
    owners, depth_buffer, candidate_features, facade_counts = render_facade_owners(
        features, camera_latitude, camera_longitude, heading_degrees, width, height, camera_up,
    )
    if projection is not None:
        projection.update(owners=owners, depth=depth_buffer)
    depth_known, foreground_conflicts, background_conflicts = _sfm_depth_conflicts(depth_buffer, sfm_depth_samples or [])
    conflicts = foreground_conflicts | background_conflicts
    bins = len(candidate_features) + 1
    selected_mask = buildings & ~conflicts
    # Image-derived instances decide where one building ends and the next
    # begins; the projected footprints only name them. Pixels outside any
    # linked instance fall back to the projection, but never onto a building
    # an instance already delimits, which would re-introduce the pose error.
    labels = owners
    instance_details: list[dict[str, Any]] = []
    if instance_map is not None and instance_map.any():
        instance_labels, instance_details = _instance_labels(instance_map, selected_mask, owners, bins)
        delimited = np.zeros(bins, dtype=bool)
        delimited[np.unique(instance_labels)] = True
        delimited[0] = False
        labels = np.where(instance_map > 0, instance_labels, np.where(delimited[owners], 0, owners)).astype(owners.dtype)
        labels = _drop_fallback_slivers(labels, instance_map == 0, selected_mask, bins)
    # Inside the instance views SAM already decided where each facade ends;
    # continuation only fills what those views could not see.
    open_space = ~instance_coverage if instance_map is not None and instance_coverage is not None else np.ones_like(buildings)
    labels = _continue_upward(labels, selected_mask, owners, open_space)
    selected_mask = _clean_fallback(labels, selected_mask, instance_map == 0 if instance_map is not None else np.ones_like(buildings))
    flat_owners, flat_labels = owners.ravel(), labels.ravel()

    def counts(values: Any, mask: Any) -> Any:
        return np.bincount(values[mask.ravel()], minlength=bins)

    available_counts = np.bincount(flat_owners, minlength=bins)
    # Complete only tree-occluded portions of an otherwise visible facade.
    # Unknown and building-class pixels remain excluded to avoid selecting a
    # facade hidden behind another building or a non-modelled obstruction.
    completion_mask = vegetation & ~background_conflicts
    claimed_counts = counts(flat_labels, selected_mask)
    # Coverage of the projected facade by direct evidence carrying its label.
    agreeing_counts = counts(flat_labels, selected_mask & (labels == owners))
    inferred_counts = counts(flat_owners, completion_mask)
    known_counts = counts(flat_owners, depth_known)
    conflict_counts = counts(flat_owners, conflicts)
    accepted = np.zeros(bins, dtype=bool)
    metadata = {}
    if diagnostics is not None:
        evidence_counts = counts(flat_owners, selected_mask)
        vegetation_counts = counts(flat_owners, vegetation)
        minimum_pixels = FOOTPRINT_DIAGNOSTIC_MIN_SHARE * height * width
    for ordinal, feature in enumerate(candidate_features, start=1):
        available = int(available_counts[ordinal])
        claimed = int(claimed_counts[ordinal])
        if diagnostics is not None and available >= minimum_pixels:
            building_share = int(evidence_counts[ordinal]) / available
            vegetation_share = int(vegetation_counts[ordinal]) / available
            # A large, unoccluded projected facade with almost no building in
            # the image: the footprint is misplaced, demolished or not a building.
            if building_share < UNSUPPORTED_FOOTPRINT_MAX_BUILDING_SHARE and vegetation_share < UNSUPPORTED_FOOTPRINT_MAX_VEGETATION_SHARE:
                diagnostics.append({
                    "type": "unsupported_footprint", "osm_id": str(feature["properties"]["osm_id"]),
                    "projected_pixels": available, "building_share": round(building_share, 3), "vegetation_share": round(vegetation_share, 3),
                })
        if not available or claimed < max(16, int(available * 0.025)):
            continue
        accepted[ordinal] = True
        osm_id = str(feature["properties"]["osm_id"])
        metadata[str(ordinal)] = {
            "osm_id": osm_id,
            "footprint_source": str(feature["properties"].get("footprint_source", "osm")),
            "alternative_footprint_id": feature["properties"].get("alternative_footprint_id"),
            "osm_version": feature["properties"].get("osm_version"),
            "osm_timestamp": feature["properties"].get("osm_timestamp"),
            # Reviewed local geometry correction applied on top of this OSM version, if any.
            "footprint_correction": feature["properties"].get("footprint_correction"),
            # The viewer map and raycast must use the exact OSM geometry that produced this mask.
            "footprint_geometry": feature["geometry"],
            "facades": facade_counts[osm_id],
            "pixels": claimed,
            "inferred_pixels": int(inferred_counts[ordinal]),
            "confidence": round(int(agreeing_counts[ordinal]) / max(available, 1), 3),
            "height_m": building_height(feature.get("properties", {})),
            "height_source": building_height_source(feature.get("properties", {})),
            "render_height_m": facade_render_height(feature.get("properties", {})),
            "min_height_m": facade_bottom_height(feature.get("properties", {})),
            "sfm_depth_samples": int(known_counts[ordinal]),
            "sfm_depth_conflicts": int(conflict_counts[ordinal]),
        }
        if instance_details:
            metadata[str(ordinal)]["visual_instances"] = [detail["instance"] for detail in instance_details if ordinal in detail["ordinals"]]
    zero = np.zeros((), dtype=np.uint16)
    assignments = np.where(accepted[labels] & selected_mask, labels, zero)
    vegetation_assignments = np.where(accepted[owners] & completion_mask, owners, zero)
    for detail in instance_details:
        detail["osm_ids"] = [metadata[str(ordinal)]["osm_id"] for ordinal in detail.pop("ordinals") if accepted[ordinal]]
    return assignments, vegetation_assignments, metadata, instance_details


def _bearing_range(columns: Any, width: int, heading_degrees: float) -> list[float]:
    """Compass bearings ``[from, to]`` (clockwise) spanned by panorama columns."""
    angles = np.unique((np.asarray(columns) + 0.5) / width * 360.0)
    if len(angles) == 0:
        return []
    # The span is the complement of the widest empty gap around the circle.
    gaps = np.diff(np.append(angles, angles[0] + 360.0))
    widest = int(np.argmax(gaps))
    start, end = angles[(widest + 1) % len(angles)], angles[widest]
    # Column 0.5 * width faces the recorded heading.
    return [round(float((heading_degrees - 180.0 + start) % 360.0), 1), round(float((heading_degrees - 180.0 + end) % 360.0), 1)]


def _instance_diagnostics(instance_map: Any, instance_links: list[dict[str, Any]], heading_degrees: float) -> list[dict[str, Any]]:
    """Visual instances that the footprints fail to explain."""
    height, width = instance_map.shape
    minimum_pixels = FOOTPRINT_DIAGNOSTIC_MIN_SHARE * height * width
    diagnostics = []
    whole_by_footprint: dict[str, list[dict[str, Any]]] = {}
    for link in instance_links:
        if link["evidence_pixels"] < minimum_pixels:
            continue
        columns = np.flatnonzero((instance_map == link["instance"]).any(axis=0))
        bearings = _bearing_range(columns, width, heading_degrees)
        if link["mode"] == "abstain":
            # A building in the image with no footprint projecting onto it.
            diagnostics.append({
                "type": "unexplained_instance", "instance": link["instance"], "evidence_pixels": link["evidence_pixels"],
                "projected_share": link["projected_share"], "bearings": bearings,
            })
        elif link["mode"] == "whole" and len(link["osm_ids"]) == 1:
            whole_by_footprint.setdefault(link["osm_ids"][0], []).append({"instance": link["instance"], "bearings": bearings})
    for osm_id, instances in sorted(whole_by_footprint.items()):
        if len(instances) >= 2:
            # Separate buildings in the image named by one footprint: often a
            # block mapped as a single polygon without its party walls.
            diagnostics.append({"type": "merged_footprint", "osm_id": osm_id, "instances": instances})
    return diagnostics


def _pose_diagnostic(inputs: Any, refined_pose: dict[str, Any]) -> dict[str, Any] | None:
    """How far pose refinement moved the camera, when it is more than GPS noise."""
    pyproj = importlib.import_module("pyproj")
    azimuth, _, distance = pyproj.Geod(ellps="WGS84").inv(
        inputs.longitude, inputs.latitude, float(refined_pose["longitude"]), float(refined_pose["latitude"]),
    )
    if distance < POSE_OFFSET_DIAGNOSTIC_MIN_M:
        return None
    heading_delta = (float(refined_pose["heading_degrees"]) - inputs.heading + 180.0) % 360.0 - 180.0
    return {
        "type": "pose_offset",
        "east_m": round(distance * math.sin(math.radians(azimuth)), 2),
        "north_m": round(distance * math.cos(math.radians(azimuth)), 2),
        "heading_delta_deg": round(heading_delta, 2),
        "gps_repair_m": refined_pose.get("gps_repair_m", 0.0),
        "pose_accepted": bool(refined_pose.get("accepted")),
    }


def preload_models(model_root: Path) -> dict[str, Any]:
    """Load every model the current configuration uses, e.g. at worker start-up."""
    torch = require_torch()
    device = inference_device(torch)
    model_id, architecture = segmentation_model_spec(torch)
    revision = os.environ.get("BUILDING_ANALYSIS_MODEL_REVISION", "").strip() or None
    load_segmentation_model(model_id, architecture, str(model_root.resolve()), str(device), revision)
    settings = instance_settings()
    if settings.enabled:
        load_instance_models(settings.detector, settings.segmenter, str(model_root.resolve()), str(device))
    return {"device": str(device), "segmentation_model": model_id, "instances": settings.as_configuration()}


def panorama_analysis_files(dataset_dir: Path) -> list[Path]:
    """The per-panorama analysis metadata (``<image id>.json``) of a dataset, sorted; not the SfM
    (``-sfm.json``) or multi-view (``-nearby.json``) files that share the folder."""
    return sorted(path for path in (dataset_dir / "analysis").glob("*.json") if "-" not in path.stem)


def analysis_paths(data_root: Path, dataset_id: str, image_id: str) -> tuple[Path, Path]:
    directory = data_root / dataset_id / "analysis"
    return directory / f"{image_id}.json", directory / f"{image_id}-ids.png"


def facade_path(data_root: Path, dataset_id: str, image_id: str) -> Path:
    return data_root / dataset_id / "analysis" / f"{image_id}-facades.png"


def instance_path(data_root: Path, dataset_id: str, image_id: str) -> Path:
    return data_root / dataset_id / "analysis" / f"{image_id}-instances.png"


def analysis_configuration() -> dict[str, Any]:
    requested_model = os.environ.get("BUILDING_ANALYSIS_MODEL", "auto").strip()
    return {
        "analysis_version": ANALYSIS_VERSION,
        "model_version": MODEL_VERSION,
        # Only where Mask2Former can run, so SegFormer analyses stay current.
        **({"mask2former_scores_version": MASK2FORMER_SCORES_VERSION} if may_use_mask2former(requested_model) else {}),
        "requested_model": requested_model,
        "requested_model_revision": os.environ.get("BUILDING_ANALYSIS_MODEL_REVISION", "").strip() or None,
        "tile_size": os.environ.get("BUILDING_ANALYSIS_TILE_SIZE", "").strip(),
        "minimum_confidence": os.environ.get("BUILDING_ANALYSIS_MIN_CONFIDENCE", "0.30").strip(),
        "camera_height_m": CAMERA_HEIGHT_M,
        "perspective_yaws": len(HORIZONTAL_YAWS),
        "perspective_pitch_degrees": list(PERSPECTIVE_PITCHES_DEG),
        "perspective_fov_degrees": PERSPECTIVE_FOV_DEGREES,
        "instances": instance_settings().as_configuration(),
        "quality_thresholds": quality_thresholds(),
        # Only when set, so analyses made before the setting existed stay current.
        **({"osm_heights": "hidden"} if heights_hidden() else {}),
    }


def _dataset_image(data_root: Path, dataset_id: str, image_id: str) -> dict[str, Any] | None:
    try:
        manifest = json.loads((data_root / dataset_id / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    images = manifest.get("images") if isinstance(manifest, dict) else None
    if not isinstance(images, list):
        return None
    return next((image for image in images if isinstance(image, dict) and str(image.get("id")) == image_id), None)


def publish_analysis_artifacts(
    data_root: Path, dataset_id: str, image_id: str, metadata: dict[str, Any], id_mask: bytes, facade_mask: bytes,
    instance_mask: bytes | None = None,
) -> dict[str, Any]:
    import hashlib

    published = dict(metadata)
    published["artifact_sha256"] = {
        "id_mask": hashlib.sha256(id_mask).hexdigest(),
        "facade_mask": hashlib.sha256(facade_mask).hexdigest(),
    }
    metadata_path, id_path = analysis_paths(data_root, dataset_id, image_id)
    atomic_write_bytes(id_path, id_mask)
    atomic_write_bytes(facade_path(data_root, dataset_id, image_id), facade_mask)
    if instance_mask is not None:
        published["artifact_sha256"]["instance_mask"] = hashlib.sha256(instance_mask).hexdigest()
        atomic_write_bytes(instance_path(data_root, dataset_id, image_id), instance_mask)
    atomic_write_bytes(metadata_path, (json.dumps(published, indent=2) + "\n").encode("utf-8"))
    return published


def _analysis_artifacts_match(
    payload: dict[str, Any], id_path: Path, facade_mask_path: Path, instance_mask_path: Path | None = None,
) -> bool:
    width, height = payload.get("width"), payload.get("height")
    hashes = payload.get("artifact_sha256")
    if not isinstance(width, int) or not isinstance(height, int) or not isinstance(hashes, dict):
        return False
    masks = {"id_mask": id_path, "facade_mask": facade_mask_path}
    if "instance_mask" in hashes:
        if instance_mask_path is None:
            return False
        masks["instance_mask"] = instance_mask_path
    try:
        if any(not path.is_file() or hashes.get(name) != file_sha256(path) for name, path in masks.items()):
            return False
        for path in masks.values():
            with Image.open(path) as source:
                if source.size != (width, height):
                    return False
                source.verify()
    except (OSError, SyntaxError):
        return False
    return True


def load_analysis(data_root: Path, dataset_id: str, image_id: str, image: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The current analysis of one panorama, or ``None``.

    Pass the manifest record as ``image`` when looping over a dataset: without
    it every call re-reads and parses the whole manifest, which makes a loop
    over N panoramas quadratic.
    """
    metadata_path, id_path = analysis_paths(data_root, dataset_id, image_id)
    facade_mask_path = facade_path(data_root, dataset_id, image_id)
    if not metadata_path.is_file() or not id_path.is_file() or not facade_mask_path.is_file():
        return None
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    image = image if image is not None else _dataset_image(data_root, dataset_id, image_id)
    if not isinstance(payload, dict) or image is None:
        return None
    try:
        input_sha256 = analysis_input_sha256(data_root, dataset_id, image, analysis_configuration())
    except (OSError, ValueError):
        return None
    return payload if (
        analysis_cache_matches(payload, data_root, dataset_id, image_id, ANALYSIS_VERSION, input_sha256)
        and _analysis_artifacts_match(payload, id_path, facade_mask_path, instance_path(data_root, dataset_id, image_id))
    ) else None


class PanoramaInputs(NamedTuple):
    image_id: str
    image_path: Path
    latitude: float
    longitude: float
    heading: float
    camera_up: tuple[float, float, float] | None = None


class Perception(NamedTuple):
    """Model-stage outputs for one panorama, computed or read from the stage cache."""

    building_confidence: Any
    vegetation_confidence: Any
    model_id: str
    model_revision: str | None
    device: str
    instance_map: Any | None
    detected_instances: list[dict[str, Any]]


def perception_configuration() -> dict[str, Any]:
    """The settings the model stages depend on; a remote perception worker must match them exactly.

    Association settings (``ANALYSIS_VERSION``, the minimum confidence) are
    applied after perception, so changing them never needs another model run.
    """
    configuration = analysis_configuration()
    return {
        name: configuration[name]
        for name in (
            "model_version", "mask2former_scores_version", "requested_model", "requested_model_revision", "tile_size",
            "perspective_yaws", "perspective_pitch_degrees", "perspective_fov_degrees", "instances",
        )
        if name in configuration
    }


def perception_to_arrays(perception: Perception) -> dict[str, Any]:
    """Flat arrays for ``np.savez`` that ``perception_from_arrays`` restores."""
    arrays = {
        "building": perception.building_confidence, "vegetation": perception.vegetation_confidence,
        "model": np.array(perception.model_id), "revision": np.array(perception.model_revision or ""),
        "device": np.array(perception.device),
        "details": np.array(json.dumps(perception.detected_instances)),
    }
    if perception.instance_map is not None:
        arrays["instance_map"] = perception.instance_map
    return arrays


def perception_from_arrays(arrays: Any) -> Perception:
    return Perception(
        arrays["building"], arrays["vegetation"], str(arrays["model"]), str(arrays["revision"]) or None, str(arrays["device"]),
        arrays["instance_map"] if "instance_map" in arrays else None, json.loads(str(arrays["details"])),
    )


def panorama_inputs(data_root: Path, dataset_id: str, image: dict[str, Any]) -> PanoramaInputs:
    """Validate a manifest image record and return what analysis needs from it."""
    image_id = str(image["id"])
    geometry = image.get("selected_geometry") or image.get("computed_geometry") or image.get("geometry") or {}
    coordinates = geometry.get("coordinates") if isinstance(geometry, dict) else None
    if not isinstance(coordinates, list) or len(coordinates) < 2:
        raise ValueError("The panorama has no coordinates.")
    local_file = image.get("local_file")
    if not isinstance(local_file, str):
        raise ValueError("The panorama has no local image file.")
    image_path = (data_root / dataset_id / local_file).resolve()
    if not image_path.is_file() or not image_path.is_relative_to((data_root / dataset_id).resolve()):
        raise ValueError("The panorama image is unavailable.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in coordinates[:2]):
        raise ValueError("The panorama coordinates are invalid.")
    try:
        longitude, latitude = float(coordinates[0]), float(coordinates[1])
        raw_heading = image["computed_compass_angle_deg"]
        if isinstance(raw_heading, bool):
            raise ValueError
        heading = float(raw_heading)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("The panorama has no valid compass heading.") from error
    if not math.isfinite(longitude) or not math.isfinite(latitude) or not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
        raise ValueError("The panorama coordinates are invalid.")
    if not math.isfinite(heading):
        raise ValueError("The panorama has no valid compass heading.")
    return PanoramaInputs(image_id, image_path, latitude, longitude, heading % 360.0, camera_up_vector(image.get("camera_up")))


def perceive_panorama(data_root: Path, model_root: Path, image_path: Path, progress: Callable[[str], None]) -> Perception:
    """Run (or reuse) the semantic and instance model stages for one panorama.

    On a full stage-cache hit neither PyTorch nor Transformers is imported:
    together they hold about 500 MB for the life of the process.
    """
    panorama_sha256 = file_sha256(image_path)
    decoded: list[Any] = []

    def panorama() -> Any:
        # Decoded at most once, and not at all when every stage is cached.
        if not decoded:
            decoded.append(load_analysis_panorama(image_path))
        return decoded[0]

    semantic_key = stage_key("semantic", semantic_stage_identity(model_root, panorama_sha256))
    semantic = load_stage(data_root, "semantic", semantic_key)
    if semantic is None:
        building, vegetation, device, model_id, model_revision = semantic_confidences(panorama(), model_root, progress)
        save_stage(
            data_root, "semantic", semantic_key, building=building, vegetation=vegetation,
            model=np.array(model_id), revision=np.array(model_revision or ""), device=np.array(device),
        )
    else:
        progress("Reusing cached semantic segmentation...")
        building, vegetation = semantic["building"], semantic["vegetation"]
        model_id, model_revision, device = str(semantic["model"]), str(semantic["revision"]) or None, str(semantic["device"])
    settings = instance_settings()
    instance_map, detected_instances = None, []
    if settings.enabled:
        instance_key = stage_key("instances", {
            "version": INSTANCE_STAGE_VERSION,
            "panorama_sha256": panorama_sha256,
            "analysis_width": ANALYSIS_MAX_WIDTH,
            "settings": settings.as_configuration(),
            "detector_revision": cached_model_revision(settings.detector, model_root, None),
            "segmenter_revision": cached_model_revision(settings.segmenter, model_root, None),
        })
        instances = load_stage(data_root, "instances", instance_key)
        if instances is None:
            torch = require_torch()
            instance_map, detected_instances = segment_instances(panorama(), model_root, inference_device(torch), settings, progress)
            save_stage(data_root, "instances", instance_key, instance_map=instance_map, details=np.array(json.dumps(detected_instances)))
        else:
            progress("Reusing cached building instances...")
            instance_map, detected_instances = instances["instance_map"], json.loads(str(instances["details"]))
    return Perception(building, vegetation, model_id, model_revision, device, instance_map, detected_instances)


def associate_panorama(
    data_root: Path,
    dataset_id: str,
    image: dict[str, Any],
    inputs: PanoramaInputs,
    perception: Perception,
    features: list[dict[str, Any]],
    progress: Callable[[str], None],
    sfm_refinement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Refine the pose, name the perceived buildings with OSM footprints and publish the artifacts."""
    image_id = inputs.image_id
    if sfm_refinement is None:
        from .sfm_refinement import (  # here: sfm_refinement imports this module
            load_sfm_refinement,
            sfm_path,
        )

        if load_sfm_refinement(data_root, dataset_id, image_id) is None:
            sfm_path(data_root, dataset_id, image_id).unlink(missing_ok=True)
    input_sha256 = analysis_input_sha256(data_root, dataset_id, image, analysis_configuration())
    buildings, vegetation = confident(perception.building_confidence), confident(perception.vegetation_confidence)
    instance_map = perception.instance_map
    coverage = None
    if instance_map is not None:
        coverage = instance_coverage(instance_settings(), instance_map.shape[1], instance_map.shape[0])
    progress("Refining camera pose against projected building facades...")
    # Detected instances exclude sky and trees the semantic mask can confuse
    # with facades, which makes a cleaner target for the pose search.
    pose_target = buildings & (instance_map > 0) if instance_map is not None and instance_map.any() else buildings
    correction = pose_correction(data_root, dataset_id, image)
    start = correction or (inputs.latitude, inputs.longitude, inputs.heading)
    refined_pose = refine_camera_pose(pose_target, features, *start, inputs.camera_up)
    if correction is not None:
        refined_pose["sequence_correction"] = correction._asdict()
    progress("Associating building masks with OpenStreetMap footprints...")
    diagnostics: list[dict[str, Any]] = []
    projection: dict[str, Any] = {}
    assignments, facade_assignments, building_ids, instance_links = _assign_buildings_detailed(
        buildings, vegetation, features,
        float(refined_pose["latitude"]), float(refined_pose["longitude"]), float(refined_pose["heading_degrees"]),
        _sfm_depth_samples_from_payload(sfm_refinement, image_id) if sfm_refinement is not None
        else _sfm_depth_samples(data_root, dataset_id, image_id),
        instance_map, coverage, diagnostics, inputs.camera_up, projection,
    )
    # How far each building's mask agrees with its projected walls: the views a model should not read are flagged
    # here, with a reason, and left out of the crops (city_analyser.mask_quality).
    from .mask_quality import (  # here: mask_quality imports this module
        camera_inside_footprint,
        score_views,
    )

    inside = camera_inside_footprint(features, float(refined_pose["latitude"]), float(refined_pose["longitude"]))
    for ordinal, quality in score_views(assignments, facade_assignments, projection["owners"], projection["depth"], building_ids, inside).items():
        building_ids[ordinal]["mask_quality"] = quality
    if instance_map is not None:
        diagnostics.extend(_instance_diagnostics(instance_map, instance_links, float(refined_pose["heading_degrees"])))
    pose_diagnostic = _pose_diagnostic(inputs, refined_pose)
    if pose_diagnostic is not None:
        diagnostics.append(pose_diagnostic)
    links_by_instance = {link["instance"]: link for link in instance_links}
    visual_instances = [{**detected, **links_by_instance.get(detected["instance"], {"osm_ids": []})} for detected in perception.detected_instances]
    id_mask, facade_mask = mask_png(assignments), mask_png(facade_assignments)
    instance_mask = mask_png(instance_map) if instance_map is not None else None
    metadata = {
        "version": ANALYSIS_VERSION,
        "image_id": image_id,
        "width": int(assignments.shape[1]),
        "height": int(assignments.shape[0]),
        "model": perception.model_id,
        "model_revision": perception.model_revision,
        "model_version": MODEL_VERSION,
        "analysis_configuration": analysis_configuration(),
        "segmentation_minimum_confidence": segmentation_minimum_confidence(),
        "device": perception.device,
        "input_sha256": input_sha256,
        "sfm_input_sha256": sfm_input_sha256(data_root, dataset_id, image_id),
        "image_quality": panorama_quality(inputs.image_path, data_root),
        "heading_degrees": inputs.heading,
        # The tilt the projection was leveled with: anything that re-renders the walls must use the same.
        "camera_up": list(inputs.camera_up) if inputs.camera_up is not None else None,
        "refined_pose": refined_pose,
        "footprint_sources": {
            "osm_candidates": len(features),
            "corrected": sorted(str(feature["properties"]["osm_id"]) for feature in features if feature["properties"].get("footprint_correction")),
        },
        "footprints_sha256": footprints_sha256(features),
        "building_ids": building_ids,
        "visual_instances": visual_instances,
        "footprint_diagnostics": diagnostics,
    }
    metadata = publish_analysis_artifacts(
        data_root, dataset_id, image_id, metadata, id_mask, facade_mask, instance_mask,
    )
    progress(f"Analysis complete: {len(building_ids)} buildings matched.")
    return metadata


def analyze_panorama(
    data_root: Path,
    model_root: Path,
    dataset_id: str,
    image: dict[str, Any],
    progress: Callable[[str], None],
    sfm_refinement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inputs = panorama_inputs(data_root, dataset_id, image)
    # Footprints come from the network on a cache miss; fetch them while the
    # models run instead of after them.
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="osm-footprints")
    try:
        pending_features = pool.submit(nearby_buildings, inputs.latitude, inputs.longitude)
        perception = perceive_panorama(data_root, model_root, inputs.image_path, progress)
        progress("Loading nearby OpenStreetMap building footprints...")
        features = pending_features.result()
    finally:
        # A failed segmentation must not wait for a slow footprint server.
        pool.shutdown(wait=False, cancel_futures=True)
    return associate_panorama(data_root, dataset_id, image, inputs, perception, features, progress, sfm_refinement)


@lru_cache(maxsize=8)
def _decoded_mask(path: str, sha256: str) -> Any:
    """Decoded uint16 mask; ``sha256`` is the digest load_analysis just validated."""
    with Image.open(path) as source:
        values = np.asarray(source)
    values.setflags(write=False)
    return values


def _validated_mask(data_root: Path, dataset_id: str, image_id: str, metadata: dict[str, Any], inferred: bool) -> Any:
    _, id_path = analysis_paths(data_root, dataset_id, image_id)
    path = facade_path(data_root, dataset_id, image_id) if inferred else id_path
    return _decoded_mask(str(path), str(metadata["artifact_sha256"]["facade_mask" if inferred else "id_mask"]))


def mask_png(values: Any, dtype: str = "uint16", compress_level: int = 6) -> bytes:
    """Encode a label mask as a lossless grayscale PNG.

    Masks are long runs of one label, so run-length deflate is about 30% faster than Pillow's default and
    slightly smaller; decoding is unchanged.
    """
    output = io.BytesIO()
    Image.fromarray(values.astype(dtype)).save(output, format="PNG", compress_level=compress_level, compress_type=zlib.Z_RLE)
    return output.getvalue()


@lru_cache(maxsize=64)
def _encoded_building_mask(path: str, sha256: str, ordinal: int | None) -> bytes:
    values = _decoded_mask(path, sha256)
    # Served to the browser only; fast compression keeps selection responsive.
    return mask_png(np.where(values > 0 if ordinal is None else values == ordinal, 255, 0), "uint8", compress_level=1)


@lru_cache(maxsize=16)
def _encoded_instance_overlay(path: str, sha256: str) -> bytes:
    """RGBA overlay with one stable color per visual instance (transparent elsewhere)."""
    labels = _decoded_mask(path, sha256).astype(np.int64)
    # Golden-angle hues keep neighboring labels visually distinct.
    hues = (np.arange(int(labels.max()) + 1) * 137.508) % 360
    palette = np.zeros((len(hues), 4), dtype=np.uint8)
    for index, hue in enumerate(hues[1:], start=1):
        sector, fraction = divmod(hue / 60.0, 1.0)
        rising, falling = int(255 * fraction), int(255 * (1 - fraction))
        palette[index, :3] = [(255, rising, 0), (falling, 255, 0), (0, 255, rising), (0, falling, 255), (rising, 0, 255), (255, 0, falling)][int(sector) % 6]
        palette[index, 3] = 255
    output = io.BytesIO()
    Image.fromarray(palette[labels]).save(output, format="PNG", compress_level=1)
    return output.getvalue()


def instance_overlay(data_root: Path, dataset_id: str, image_id: str) -> bytes | None:
    metadata = load_analysis(data_root, dataset_id, image_id)
    digest = (metadata or {}).get("artifact_sha256", {}).get("instance_mask")
    if not digest:
        return None
    return _encoded_instance_overlay(str(instance_path(data_root, dataset_id, image_id)), str(digest))


def building_mask(data_root: Path, dataset_id: str, image_id: str, osm_id: str, inferred: bool = False) -> bytes | None:
    metadata = load_analysis(data_root, dataset_id, image_id)
    if not metadata:
        return None
    ordinal = next((int(key) for key, item in metadata.get("building_ids", {}).items() if item.get("osm_id") == osm_id), None)
    if osm_id and ordinal is None:
        return None
    _, id_path = analysis_paths(data_root, dataset_id, image_id)
    path = facade_path(data_root, dataset_id, image_id) if inferred else id_path
    return _encoded_building_mask(str(path), str(metadata["artifact_sha256"]["facade_mask" if inferred else "id_mask"]), ordinal)


def pick_building(data_root: Path, dataset_id: str, image_id: str, u: float, v: float) -> dict[str, Any] | None:
    metadata = load_analysis(data_root, dataset_id, image_id)
    if not metadata or not 0 <= u < 1 or not 0 <= v < 1:
        return None
    values = _validated_mask(data_root, dataset_id, image_id, metadata, inferred=False)
    height, width = values.shape
    row, column = min(height - 1, int(v * height)), min(width - 1, int(u * width))
    building = metadata.get("building_ids", {}).get(str(int(values[row, column])))
    instance_sha256 = metadata["artifact_sha256"].get("instance_mask")
    if building is None or instance_sha256 is None:
        return building
    instance = int(_decoded_mask(str(instance_path(data_root, dataset_id, image_id)), str(instance_sha256))[row, column])
    return {**building, "visual_instance": instance or None}
