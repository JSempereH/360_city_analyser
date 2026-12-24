"""Check a dataset's headings and tilts against the photos themselves.

    uv run python -m evaluation.panorama_angles paris-panoramax --pairs 24

Two measurements that use no metadata but the uploaded GPS:

* Tilt: vertical building edges all lie on planes through world up, so the direction most of them
  share is the camera's up vector. It is compared with ``camera_up`` for each sign of pitch and roll.
* Heading: SIFT matches between two consecutive photos give the direction of travel inside the first
  one; the GPS gives it on the map, over a longer straight stretch so that its noise weighs less.
  Their difference is the heading of the image center.

Both are noisy (a few degrees, and the heading inherits the GPS): read medians, not single photos.
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from city_analyser.datasets import dataset_manifest
from city_analyser.geo import distance_meters

SIZE = (2048, 1024)
EDGE_TOLERANCE = math.sin(math.radians(1.2))
EPIPOLAR_TOLERANCE = 0.006
MATCH_RATIO = 0.8
BASELINE_M = (1.5, 6.0)  # facades at the roadside look too different from farther apart
STRETCH = 3  # photos before and after that give the direction of travel on the map
MAX_BEND_DEG = 8.0
MIN_MATCHES, MIN_IN_FRONT = 80, 0.9


def wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def bearings(u: Any, v: Any, width: int, height: int) -> Any:
    """Unit directions of pixels: x right, y up, z toward the image center."""
    longitude, latitude = (u / width - 0.5) * 2 * np.pi, (0.5 - v / height) * np.pi
    return np.stack([np.cos(latitude) * np.sin(longitude), np.sin(latitude), np.cos(latitude) * np.cos(longitude)], -1)


def load(path: Path) -> Any:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize(SIZE, Image.Resampling.LANCZOS), dtype=np.float32)


def measured_up(gray: Any) -> Any:
    """World up in the panorama's frame, from the planes of its near-vertical edges."""
    height, width = gray.shape
    down, right = np.gradient(gray)
    strength = np.hypot(right, down)
    top, bottom = int(height * 0.25), int(height * 0.62)
    rows, columns = np.nonzero(strength > np.quantile(strength[top:bottom], 0.93))
    keep = (rows > top) & (rows < bottom) & (np.abs(right[rows, columns]) > 1.5 * np.abs(down[rows, columns]))
    rows, columns = rows[keep], columns[keep]
    if len(rows) > 20_000:
        chosen = np.random.default_rng(0).choice(len(rows), 20_000, replace=False)
        rows, columns = rows[chosen], columns[chosen]
    gx, gy, norm = right[rows, columns], down[rows, columns], strength[rows, columns]
    here = bearings(columns + 0.5, rows + 0.5, width, height)
    normals = np.cross(here, bearings(columns + 0.5 - gy / norm, rows + 0.5 + gx / norm, width, height) - here)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    lean = np.tan(np.radians(np.arange(-25.0, 25.1, 1.0)))
    x, z = np.meshgrid(lean, lean)
    candidates = np.stack([x, np.ones_like(x), z], -1).reshape(-1, 3)
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
    up = candidates[(np.abs(normals @ candidates.T) < EDGE_TOLERANCE).sum(0).argmax()]
    for _ in range(8):
        chosen = normals[np.abs(normals @ up) < EDGE_TOLERANCE]
        vectors = np.linalg.eigh(chosen.T @ chosen)[1]
        up = vectors[:, 0] * np.sign(vectors[1, 0])
    return up


def _sift(gray: Any) -> tuple[Any, Any]:
    import pycolmap

    keypoints, descriptors = pycolmap.Sift().extract(gray / 255.0)
    above = keypoints[:, 1] < gray.shape[0] * 0.68  # the operator and the camera pole move with the camera
    descriptors = np.asarray(descriptors, dtype=np.float32)[above]
    return keypoints[above, :2], descriptors / np.linalg.norm(descriptors, axis=1, keepdims=True)


def travel_bearing(first: Any, second: Any, trials: int = 1200) -> float | None:
    """Where the camera moves to, in degrees clockwise from the first image's center, or None without a clear answer."""
    height, width = first.shape
    (points, descriptors), (other_points, other_descriptors) = _sift(first), _sift(second)
    similarity = descriptors @ other_descriptors.T
    best = similarity.argmax(1)
    index = np.arange(len(best))
    top = similarity[index, best]
    mutual = similarity.argmax(0)[best] == index
    similarity[index, best] = -1
    distinct = np.arccos(np.clip(top, -1, 1)) < MATCH_RATIO * np.arccos(np.clip(similarity.max(1), -1, 1))
    keep = mutual & distinct
    if keep.sum() < MIN_MATCHES:
        return None
    a = bearings(points[keep, 0], points[keep, 1], width, height)
    b = bearings(other_points[best[keep], 0], other_points[best[keep], 1], width, height)
    system = (b[:, :, None] * a[:, None, :]).reshape(len(a), 9)

    def near(essential: Any) -> Any:
        planes = a @ essential.T
        return np.abs((b * planes).sum(1)) / np.maximum(np.linalg.norm(planes, axis=1), 1e-9) < EPIPOLAR_TOLERANCE

    rng = np.random.default_rng(0)
    guesses = (np.linalg.svd(system[rng.choice(len(a), 8, replace=False)])[2][-1].reshape(3, 3) for _ in range(trials))
    essential = max(guesses, key=lambda guess: int(near(guess).sum()))
    for _ in range(5):
        essential = np.linalg.svd(system[near(essential)], full_matrices=False)[2][-1].reshape(3, 3)
    inside = near(essential)
    if inside.sum() < MIN_MATCHES:
        return None
    left, _, right = np.linalg.svd(essential)
    left, right = left * np.sign(np.linalg.det(left)), right * np.sign(np.linalg.det(right))
    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    options = []
    for rotation in (left @ quarter @ right, left @ quarter.T @ right):
        for translation in (left[:, 2], -left[:, 2]):
            turned = a[inside] @ rotation.T
            depth_a = -(np.cross(b[inside], turned) * np.cross(b[inside], translation)).sum(1)
            depth_b = (np.cross(turned, b[inside]) * np.cross(turned, translation)).sum(1)
            options.append((float(((depth_a > 0) & (depth_b > 0)).mean()), -rotation.T @ translation))
    in_front, direction = max(options, key=lambda option: option[0])
    return math.degrees(math.atan2(direction[0], direction[2])) if in_front >= MIN_IN_FRONT else None


def _map_bearing(first: list[float], second: list[float]) -> float:
    return math.degrees(math.atan2((second[0] - first[0]) * math.cos(math.radians(first[1])), second[1] - first[1]))


def consecutive(images: list[dict[str, Any]], wanted: int) -> list[tuple[dict[str, Any], dict[str, Any], float]]:
    """Neighboring photos on straight stretches, with the direction of travel on the map."""
    drives: dict[str, list[dict[str, Any]]] = {}
    for image in images:
        if image.get("sequence_id") and image.get("local_file") and image.get("geometry"):
            drives.setdefault(str(image["sequence_id"]), []).append(image)
    found = []
    for drive in drives.values():
        drive.sort(key=lambda image: (image.get("captured_at_ms") or 0, str(image["id"])))
        points = [image["geometry"]["coordinates"] for image in drive]
        for index in range(STRETCH, len(drive) - STRETCH - 1):
            before, after = _map_bearing(points[index - STRETCH], points[index]), _map_bearing(points[index + 1], points[index + 1 + STRETCH])
            if (BASELINE_M[0] <= distance_meters(tuple(points[index][:2]), tuple(points[index + 1][:2])) <= BASELINE_M[1]
                    and distance_meters(tuple(points[index - STRETCH][:2]), tuple(points[index + 1 + STRETCH][:2])) >= 10 and abs(wrap(before - after)) <= MAX_BEND_DEG):
                found.append((drive[index], drive[index + 1], _map_bearing(points[index - STRETCH], points[index + 1 + STRETCH])))
    return [found[round(position)] for position in np.linspace(0, len(found) - 1, min(wanted, len(found)))] if found else []


def check(job: tuple[Path, dict[str, Any], dict[str, Any], float]) -> dict[str, Any]:
    directory, first, second, on_map = job
    gray = load(directory / first["local_file"])
    travel = travel_bearing(gray, load(directory / second["local_file"]))
    heading = first.get("computed_compass_angle_deg")
    return {
        "up": measured_up(gray).tolist(), "recorded_up": first.get("camera_up"), "id": first["id"],
        "heading_error": wrap(heading - on_map + travel)
        if travel is not None and heading is not None else None,
    }


def summary(rows: list[dict[str, Any]]) -> list[str]:
    lines = []
    tilted = [row for row in rows if row["recorded_up"]]
    if tilted:
        def residual(x: float, z: float) -> float:
            return median(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(row["up"], [x * row["recorded_up"][0], row["recorded_up"][1], z * row["recorded_up"][2]])))))) for row in tilted)

        lines.append(f"tilt, {len(tilted)} photos: median difference {residual(1, 1):.1f} deg as recorded, {residual(-1, 1):.1f} with roll reversed, "
                     f"{residual(1, -1):.1f} with pitch reversed, {median(math.degrees(math.acos(min(1.0, row['up'][1]))) for row in tilted):.1f} if ignored")
    errors = [row["heading_error"] for row in rows if row["heading_error"] is not None]
    if errors:
        lines.append(f"heading, {len(errors)} of {len(rows)} pairs measurable: recorded minus measured, median {median(errors):+.1f} deg, median size {median(map(abs, errors)):.1f} deg")
    return lines or ["nothing could be measured"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    images = consecutive(dataset_manifest(args.data_root, args.dataset)["images"], args.pairs)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, [(args.data_root / args.dataset, *pair) for pair in images]))
    print("\n".join(summary(rows)))


if __name__ == "__main__":
    main()
