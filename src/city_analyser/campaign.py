"""city-analyser-campaign: measure a neighborhood from its panoramas and score the result against independent references.

One file under ``campaigns/`` names the area, the photos, the references and the
runs. ``plan`` uses the network but downloads no photo and loads no model: it
finds the panoramas, freezes the OSM footprints of one date, matches the
register and chooses the few photos worth analyzing. ``run`` does the rest and
resumes where it stopped. ``status`` says how far it is and ``report`` scores it.

What keeps the scores honest:

- the 360 photos are the only input of an estimate. OSM gives the footprint and
  its name; its heights and storeys are hidden from the analysis;
- the register decides which buildings can be scored and nothing else;
- city blocks are divided once into development and test, before any answer
  exists. ``report`` shows development; ``report --test`` opens the test blocks
  and writes down when, and with which settings;
- photos never leave the computer unless the file says ``external_models = true``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import statistics
import sys
import threading
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from shapely.geometry import shape

from .analysis_cache import atomic_write_json, canonical_json_sha256
from .attributes.choice import PROTOCOLS
from .batch_analysis import (
    _release_gpu_memory,
    analyze_dataset,
    install_stop_handlers,
)
from .building_index import panorama_visibility
from .city_blocks import city_blocks
from .datasets import DATASET_ID, dataset_manifest
from .download_models import damaged_weights
from .experiments.config import ExperimentConfig, RunConfig, parse_runs
from .experiments.runner import analysis_settings, experiment_dir, run_experiment
from .groundtruth import SOURCES, catastro, helsinki
from .mapillary_street_download import (
    MAPILLARY_IMAGE_SIZES,
    PanoramaSelector,
    download_with_retries,
    fetch_image,
    load_dotenv,
    open_source,
    parse_date,
    tile_bbox,
    write_manifest,
)
from .multi_view_analysis import panorama_coordinates
from .osm_footprints import (
    fetch_osm_cells,
    nearby_buildings,
    osm_cell,
    read_osm_cell,
)
from .osm_snapshot import ISO_DATE, snapshot_features

PLAN_VERSION = 1
STAGES = ("download", "analysis", "references", "models", "report")
REGISTERS = {"catastro": catastro, "helsinki": helsinki}
# The one storey count each register is scored with, fixed before any result (comparison.PRIMARY_REFERENCE).
PRIMARY_FLOORS = {"catastro": "cadastre_street", "helsinki": "register_storeys"}
# Listed panoramas are cheap; this only stops a runaway area.
MAX_CANDIDATES = 40_000
# Bytes per pixel of the original JPEGs: the lowest and highest median of three downloaded datasets (Madrid, Paris twice).
BYTES_PER_PIXEL = (0.085, 0.18)
# Seconds per panorama of the whole analysis on a Colab T4, as measured for the Madrid notebook.
T4_SECONDS = (10, 25)
# Public Overpass servers are often busy for a minute or two. Tests set the pause to 0.
OSM_ATTEMPTS = 6
OSM_PAUSE_S = 20.0
# A view wider than this shows no more of the building, only more of it at once.
FULL_VIEW_DEG = 60.0
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@dataclass(frozen=True)
class CampaignConfig:
    name: str
    dataset: str
    bbox: tuple[float, float, float, float]
    osm_date: str
    runs: tuple[RunConfig, ...]
    path: Path | None = None
    captured_after: str | None = None
    min_spacing_m: float = 5.0
    image_size: str = "original"
    max_images: int = 400
    max_distance_m: float = 50.0
    min_aov_deg: float = 10.0
    max_aov_deg: float = 120.0
    per_building: int = 3
    sources: tuple[str, ...] = ()
    primary_floors: str | None = None
    development_share: float = 0.3
    bootstrap: int = 2000
    seed: int = 0
    external_models: bool = False
    analysis: dict[str, str] = field(default_factory=dict)

    @property
    def register(self) -> str | None:
        return next((source for source in self.sources if source in REGISTERS), None)

    def plan_settings(self) -> dict[str, Any]:
        """What the choice of buildings and photos depends on. The runs are not part of it."""
        return {"plan_version": PLAN_VERSION, "bbox": list(self.bbox), "osm_date": self.osm_date, "captured_after": self.captured_after,
                "min_spacing_m": self.min_spacing_m, "max_images": self.max_images, "max_distance_m": self.max_distance_m,
                "min_aov_deg": self.min_aov_deg, "max_aov_deg": self.max_aov_deg, "per_building": self.per_building,
                "sources": list(self.sources), "primary_floors": self.primary_floors}

    def split_settings(self) -> dict[str, Any]:
        return {"development_share": self.development_share, "seed": self.seed}


_TABLES: dict[str, dict[str, type | tuple[type, ...]]] = {
    "": {"name": str, "dataset": str, "bbox": list, "osm_date": str, "external_models": bool, "download": dict, "views": dict, "references": dict,
         "evaluation": dict, "analysis": dict, "runs": list},
    "download": {"captured_after": str, "min_spacing_m": (int, float), "image_size": str, "max_images": int},
    "views": {"max_distance_m": (int, float), "min_aov_deg": (int, float), "max_aov_deg": (int, float), "per_building": int, "crop": str},
    "references": {"sources": list, "primary_floors": str},
    "evaluation": {"development_share": (int, float), "bootstrap": int, "seed": int},
}


def load_campaign(path: Path) -> CampaignConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    for table, known in _TABLES.items():
        for key, value in (raw if not table else raw.get(table, {})).items():
            label = f"[{table}] {key}" if table else key
            if key not in known:
                raise ValueError(f"{path}: unknown setting {label}")
            if not isinstance(value, known[key]) or (isinstance(value, bool) and known[key] is not bool):
                raise ValueError(f"{path}: {label} has the wrong type")
    missing = [key for key in ("name", "dataset", "bbox", "osm_date", "runs") if key not in raw]
    if missing:
        raise ValueError(f"{path}: a campaign needs {', '.join(missing)}")
    if not DATASET_ID.fullmatch(raw["name"]) or not DATASET_ID.fullmatch(raw["dataset"]):
        raise ValueError(f"{path}: name and dataset must be letters, digits, dots, dashes or underscores")
    bbox = tuple(float(value) for value in raw["bbox"])
    if len(bbox) != 4 or not (-180 <= bbox[0] < bbox[2] <= 180 and -90 <= bbox[1] < bbox[3] <= 90):
        raise ValueError(f"{path}: bbox is min_lon, min_lat, max_lon, max_lat")
    if not ISO_DATE.fullmatch(raw["osm_date"]):
        raise ValueError(f"{path}: osm_date is a UTC date and time such as 2026-12-01T00:00:00Z")
    download, views, references, evaluation = (raw.get(name, {}) for name in ("download", "views", "references", "evaluation"))
    if download.get("captured_after"):
        try:
            parse_date(download["captured_after"])
        except argparse.ArgumentTypeError as error:
            raise ValueError(f"{path}: [download] captured_after: {error}") from error
    if download.get("image_size", "original") not in ("auto", *MAPILLARY_IMAGE_SIZES):
        raise ValueError(f"{path}: [download] image_size is one of auto, {', '.join(MAPILLARY_IMAGE_SIZES)}")
    sources = tuple(references.get("sources", ()))
    unknown = [source for source in sources if source not in SOURCES]
    if unknown:
        raise ValueError(f"{path}: unknown references {', '.join(map(str, unknown))} (known: {', '.join(SOURCES)})")
    registers = [source for source in sources if source in REGISTERS]
    if len(registers) != 1:
        raise ValueError(f"{path}: [references] sources needs exactly one register ({', '.join(REGISTERS)})")
    primary = references.get("primary_floors", PRIMARY_FLOORS[registers[0]])
    if primary != PRIMARY_FLOORS[registers[0]]:
        raise ValueError(f"{path}: primary_floors for {registers[0]} is {PRIMARY_FLOORS[registers[0]]}: it was fixed before any result")
    # The crop of [views] is the default of every model run.
    runs = parse_runs(path, [{**({"crop": views["crop"]} if "crop" in views and item.get("kind") == "vlm" else {}), **item} for item in raw["runs"]])
    external = bool(raw.get("external_models", False))
    for run in runs:
        if run.kind not in ("geometry", "vlm"):
            raise ValueError(f"{path}: run {run.id}: a campaign scores what the photos say, so its runs are geometry or vlm")
        if run.kind == "geometry" and not run.hide_osm_heights:
            raise ValueError(f"{path}: run {run.id} needs hide_osm_heights = true: a measurement that saw the OSM heights cannot be scored")
        if run.kind == "vlm" and (run.capture_context or run.regional_guidance):
            raise ValueError(f"{path}: run {run.id} needs capture_context = false and regional_guidance = false: a scored prompt has no place or date")
        if run.kind == "vlm" and run.backend == "openai" and urlsplit(run.url or "").hostname not in LOCAL_HOSTS and not external:
            raise ValueError(f"{path}: run {run.id} would send photos to {urlsplit(run.url or '').hostname or 'a server without a URL'}. "
                             "Use a model on this computer, or set external_models = true")
    analysis = {str(key): str(value) for key, value in raw.get("analysis", {}).items()}
    wrong = [key for key in analysis if not key.startswith("BUILDING_ANALYSIS_")]
    if wrong:
        raise ValueError(f"{path}: [analysis] takes BUILDING_ANALYSIS_* settings, not {', '.join(wrong)}")
    config = CampaignConfig(
        raw["name"], raw["dataset"], bbox, raw["osm_date"], runs, path, sources=sources, primary_floors=primary, external_models=external,  # type: ignore[arg-type]
        analysis={**analysis, "BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS": "1"},
        **{key: value for key, value in download.items()}, **{key: value for key, value in views.items() if key != "crop"}, **evaluation,
    )
    if config.max_images < 1 or config.per_building < 1 or config.min_spacing_m < 0 or config.bootstrap < 100 or not 0 < config.development_share < 1 \
            or not 0 <= config.min_aov_deg < config.max_aov_deg or config.max_distance_m <= 0:
        raise ValueError(f"{path}: a number is out of range (max_images, per_building, min_spacing_m, bootstrap, development_share, angles or distance)")
    return config


def campaign_dir(data_root: Path, config: CampaignConfig) -> Path:
    return data_root / config.dataset / "campaigns" / config.name


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _token() -> str | None:
    load_dotenv()
    return os.environ.get("MAPILLARY_ACCESS_TOKEN")


# ---- plan ------------------------------------------------------------------------------------------------------------------


def find_candidates(config: CampaignConfig, log: Callable[[str], None]) -> tuple[list[dict[str, Any]], int]:
    """Records of the panoramas worth considering (no photo is downloaded), and how many the platform listed."""
    source = open_source("mapillary", _token())
    after = int(parse_date(config.captured_after).timestamp() * 1000) if config.captured_after else 0
    selector = PanoramaSelector(None, None, config.min_spacing_m, MAX_CANDIDATES, after, 0)
    seen = 0
    records = []
    tiles = tile_bbox(config.bbox)
    for number, tile in enumerate(tiles, start=1):
        log(f"Searching Mapillary, tile {number} of {len(tiles)}...")
        found = source.search(tile, None, after, 0).images
        seen += len(found)
        records += [source.record(image, None) for image in selector.add(found)]
    # Without a heading the analysis cannot place the walls.
    return [record for record in records if record.get("computed_compass_angle_deg") is not None], seen


def freeze_footprints(config: CampaignConfig, records: list[dict[str, Any]], log: Callable[[str], None]) -> None:
    """The OSM footprints around every candidate, as they were on ``osm_date``."""
    wanted, other = set(), {}
    for record in records:
        longitude, latitude = panorama_coordinates(record)  # type: ignore[misc]
        cell = osm_cell(latitude, longitude)
        cached = read_osm_cell(*cell)
        if cached and cached.get("frozen") and cached.get("date") == config.osm_date:
            continue
        if cached and cached.get("frozen"):
            other[cell] = cached.get("date") or cached.get("fetched_at")
        wanted.add(cell)
    if other:
        raise ValueError(f"{len(other)} OSM cells are frozen as of {', '.join(sorted({str(value) for value in other.values()}))}, not {config.osm_date}. "
                         "Another dataset may depend on them: use that date, or another BUILDING_ANALYSIS_OSM_CACHE_DIR for this campaign")
    if wanted:
        log(f"Reading the OSM buildings of {len(wanted)} cells as of {config.osm_date}...")
        for attempt in range(1, OSM_ATTEMPTS + 1):
            try:
                log(f"  {fetch_osm_cells(wanted, config.osm_date)} footprints")
                return
            except RuntimeError as error:
                if attempt == OSM_ATTEMPTS:
                    raise
                log(f"  Attempt {attempt} failed ({str(error)[:200]})")
                time.sleep(OSM_PAUSE_S * attempt)


def index_views(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """``{building: views}`` from the geometry alone: which candidate sees which building, how wide and from how far."""
    views: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        longitude, latitude = panorama_coordinates(record)  # type: ignore[misc]
        for osm_id, seen in panorama_visibility(nearby_buildings(latitude, longitude), latitude, longitude).items():
            views.setdefault(osm_id, []).append({"image": record["id"], "aov_deg": seen["aov_deg"], "distance_m": seen["distance_m"]})
    return views


def usable_views(config: CampaignConfig, views: list[dict[str, Any]], years: dict[str, int], built: float | None) -> list[dict[str, Any]]:
    """Views inside the limits, taken in a year after the building was finished."""
    return [view for view in views if config.min_aov_deg <= view["aov_deg"] <= config.max_aov_deg and view["distance_m"] <= config.max_distance_m
            and (built is None or years[view["image"]] > built)]


def choose_images(usable: dict[str, list[dict[str, Any]]], per_building: int, max_images: int) -> dict[str, list[str]]:
    """``{building: photos}``: up to ``per_building`` for each, reusing photos that show several buildings, at most ``max_images`` in all.

    Greedy: each step takes the photo that adds the most width of view over the buildings still short of photos.
    A building without a photo comes first, so a tight limit costs second views before it costs buildings.
    """
    seen_by: dict[str, dict[str, float]] = {}
    for building, views in usable.items():
        for view in views:
            seen_by.setdefault(view["image"], {})[building] = min(view["aov_deg"], FULL_VIEW_DEG)
    chosen: dict[str, list[str]] = {building: [] for building in usable}
    taken: set[str] = set()
    for wanted in range(1, per_building + 1):
        while len(taken) < max_images:
            gains = {image: sum(width for building, width in shown.items() if len(chosen[building]) < wanted) for image, shown in seen_by.items() if image not in taken}
            best = max(gains, key=lambda image: (gains[image], image), default=None)
            if best is None or gains[best] <= 0:
                break
            taken.add(best)
            for building in seen_by[best]:
                chosen[building].append(best)
    return {building: images for building, images in chosen.items() if images}


def write_split(folder: Path, config: CampaignConfig, blocks: dict[str, str], scored: list[str]) -> dict[str, Any]:
    """Whole blocks to development or test, written once. The same file is returned from then on, whatever the settings ask later."""
    path = folder / "split.json"
    split = read_json(path)
    if split is not None:
        if split["settings"] != config.split_settings():
            raise ValueError(f"{path} was made with {split['settings']}: the split is fixed once, so restore those [evaluation] settings")
    else:
        split = {"settings": config.split_settings(), "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "blocks": {}}
    known: dict[str, str] = split["blocks"]
    new = sorted({blocks[building] for building in scored} - set(known))
    if new:
        sizes = Counter(blocks[building] for building in scored)
        random.Random(f"{config.seed}/{len(known)}").shuffle(new)
        total = sum(sizes[block] for block in {*new, *known})
        development = sum(sizes[block] for block, part in known.items() if part == "development")
        for block in new:
            known[block] = "development" if development < config.development_share * total else "test"
            development += sizes[block] if known[block] == "development" else 0
        atomic_write_json(path, split)
    return split


def make_plan(data_root: Path, config: CampaignConfig, *, refresh: bool = False, log: Callable[[str], None] = print) -> dict[str, Any]:
    folder = campaign_dir(data_root, config)
    settings = canonical_json_sha256(config.plan_settings())
    plan = read_json(folder / "plan.json")
    if plan and plan.get("settings_sha256") == settings and not refresh:
        return plan
    records, listed = find_candidates(config, log)
    if not records:
        raise ValueError("no usable panorama in the area: check bbox and captured_after")
    # A folder with a manifest, so the reference readers find where the panoramas are.
    atomic_write_json(folder / "candidates" / "manifest.json", {"query": config.plan_settings(), "images": records})
    freeze_footprints(config, records, log)
    features, missing = snapshot_features(records)
    if missing:
        raise RuntimeError(f"{len(missing)} OSM cells could not be read")
    west, south, east, north = config.bbox
    inside = {}
    for osm_id, feature in features.items():
        center = shape(feature["geometry"]).centroid
        if west <= center.x <= east and south <= center.y <= north:
            inside[osm_id] = (center.x, center.y)
    register = REGISTERS[config.register]  # type: ignore[index]
    reference = register.build_reference(folder, "candidates", data_root / ".groundtruth", log=log, footprints={osm_id: feature["geometry"] for osm_id, feature in features.items()})
    matched = reference["buildings"]
    log(f"Looking at which of {len(records)} panoramas shows which building...")
    views = index_views(records)
    years = {record["id"]: datetime.fromtimestamp(record["captured_at_ms"] / 1000, UTC).year for record in records}
    usable = {}
    for osm_id in inside:
        kept = usable_views(config, views.get(osm_id, []), years, (matched.get(osm_id) or {}).get("construction_year"))
        if kept:
            usable[osm_id] = kept
    scored = sorted(osm_id for osm_id in usable if (matched.get(osm_id) or {}).get("floors") is not None)
    chosen = choose_images({osm_id: usable[osm_id] for osm_id in scored}, config.per_building, config.max_images)
    blocks = city_blocks(list(features.values()))
    split = write_split(folder, config, blocks, sorted(chosen)) if chosen else {"blocks": {}}
    by_id = {record["id"]: record for record in records}
    images = sorted({image for names in chosen.values() for image in names})
    sizes = Counter(f"{by_id[image].get('original_width')}x{by_id[image].get('original_height')}" for image in images)
    pixels = sum((by_id[image].get("original_width") or 0) * (by_id[image].get("original_height") or 0) for image in images)
    plan = {
        "campaign": config.name, "settings": config.plan_settings(), "settings_sha256": settings, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "panoramas": {"listed": listed, "considered": len(records), "by_year": dict(sorted(Counter(str(year) for year in years.values()).items())),
                      "chosen": len(images), "sizes": dict(sizes.most_common())},
        "buildings_in_area": len(inside), "buildings_seen": sum(osm_id in views for osm_id in inside), "buildings_with_usable_view": len(usable),
        "references": {"register": config.register, "matched_in_area": sum(osm_id in matched for osm_id in inside),
                       "scored": {name: sum((matched.get(osm_id) or {}).get(name) is not None for osm_id in chosen) for name in ("floors", "construction_year", "building_type", "surface_material")},
                       "with_register_warning": sum(bool(matched[osm_id].get("note")) for osm_id in chosen)},
        "disk_gb": [round(pixels * rate / 1e9, 2) for rate in BYTES_PER_PIXEL], "analysis_hours_t4": [round(len(images) * seconds / 3600, 2) for seconds in T4_SECONDS],
        "model_questions": {run.id: sum(len(names) for names in chosen.values()) * len(PROTOCOLS.get(run.protocol, ("",))) for run in config.runs if run.kind == "vlm"},
        "images": images,
        "buildings": {osm_id: {"block": blocks[osm_id], "part": split["blocks"][blocks[osm_id]], "images": chosen[osm_id], "place": list(inside[osm_id]),
                               "distance_m": min(view["distance_m"] for view in usable[osm_id] if view["image"] in chosen[osm_id])} for osm_id in sorted(chosen)},
    }
    atomic_write_json(folder / "plan.json", plan)
    return plan


def print_plan(plan: dict[str, Any]) -> None:
    panoramas, references = plan["panoramas"], plan["references"]
    parts = Counter(building["part"] for building in plan["buildings"].values())
    blocks = {part: len({building["block"] for building in plan["buildings"].values() if building["part"] == part}) for part in parts}
    low, high = plan["disk_gb"]
    print(f"Panoramas: {panoramas['listed']} listed, {panoramas['considered']} considered after spacing, {panoramas['chosen']} chosen")
    print(f"  years {panoramas['by_year']}; sizes of the chosen {panoramas['sizes']}")
    print(f"Buildings: {plan['buildings_in_area']} in the area, {plan['buildings_seen']} seen from some panorama, {plan['buildings_with_usable_view']} with a usable view")
    print(f"References: {references['register']} matches {references['matched_in_area']}; to be scored: " + ", ".join(f"{name} {count}" for name, count in references["scored"].items()))
    print(f"  the register warns about {references['with_register_warning']} of them")
    print("Split: " + ", ".join(f"{part} {count} buildings in {blocks[part]} blocks" for part, count in sorted(parts.items())))
    print(f"Disk: about {low:g} to {high:g} GB of photos. Analysis: about {plan['analysis_hours_t4'][0]:g} to {plan['analysis_hours_t4'][1]:g} h on a T4 GPU (10 to 25 s per panorama)")
    print("Questions to the models: " + (", ".join(f"{run} {count}" for run, count in plan["model_questions"].items()) or "none") + " (time not known until the first ones run)")


# ---- run -------------------------------------------------------------------------------------------------------------------


def chosen_buildings(plan: dict[str, Any], limit: int | None, seed: int) -> list[str]:
    """Every planned building, or ``limit`` of the development blocks: a trial never spends the test blocks."""
    if limit is None:
        return sorted(plan["buildings"])
    names = sorted(osm_id for osm_id, building in plan["buildings"].items() if building["part"] == "development")
    random.Random(f"trial/{seed}").shuffle(names)
    return sorted(names[:limit])


def download_images(data_root: Path, config: CampaignConfig, wanted: list[str], log: Callable[[str], None], workers: int = 8) -> int:
    """The chosen photos that are not on disk yet, and the dataset's manifest. Returns how many are missing afterwards."""
    dataset_dir = data_root / config.dataset
    records = {record["id"]: record for record in dataset_manifest(campaign_dir(data_root, config), "candidates")["images"]}
    manifest = read_json(dataset_dir / "manifest.json") or {"images": []}
    have = {record["id"]: record for record in manifest["images"] if record.get("local_file") and (dataset_dir / record["local_file"]).is_file()}
    pending = [image for image in wanted if image not in have]
    if not pending:
        return 0
    token = _token()
    source = open_source("mapillary", token)

    def fetch(image_id: str) -> dict[str, Any] | None:
        try:
            # The addresses listed with the search expire, so each photo is asked for again.
            image = fetch_image(token or "", image_id, source.fields)
            address = source.download_url(image, config.image_size)
            if address is None:
                return None
            image["_download_image_field"], image["_selected_geometry"] = address[0], records[image_id]["selected_geometry"]
            name = f"images/pano-{image_id}.jpg"
            (dataset_dir / "images").mkdir(parents=True, exist_ok=True)
            _, details = download_with_retries(address[1], dataset_dir / name, False)
            # Position and heading stay those the plan chose the views with.
            return {**source.record(image, name, details), **{key: records[image_id][key] for key in ("selected_geometry", "computed_geometry", "computed_compass_angle_deg")}}
        except (HTTPError, URLError, RuntimeError, TimeoutError, ConnectionError, ValueError) as error:
            log(f"  {image_id}: {error}")
            return None

    def save() -> None:
        write_manifest(dataset_dir, [have[key] for key in sorted(have)], {"provider": source.provider, "campaign": config.name, "bbox_wgs84": list(config.bbox),
                                                                         "captured_after": config.captured_after, "preferred_image_size": config.image_size})

    log(f"Downloading {len(pending)} panoramas...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, record in enumerate(pool.map(fetch, pending), start=1):
            if record is not None:
                have[record["id"]] = record
            if number % 50 == 0:
                save()
                log(f"  {number}/{len(pending)}")
    save()
    return sum(image not in have for image in wanted)


@contextmanager
def _stoppable() -> Iterator[threading.Event]:
    """Ctrl+C (or Colab's time limit) lets the panorama being analyzed finish. Afterwards it stops the program again, as usual."""
    stop = threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield stop
        return
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    install_stop_handlers(stop)
    try:
        yield stop
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def experiment_config(config: CampaignConfig, buildings: list[str]) -> ExperimentConfig:
    return ExperimentConfig(config.name, config.dataset, config.sources, config.runs, "all", None, tuple(buildings), config.per_building, config.path, dict(config.analysis))


def run_folders(data_root: Path, config: CampaignConfig, controls: bool = False) -> dict[str, Path]:
    """The folder of every run that has answers; ``controls`` picks the control runs instead."""
    root = experiment_dir(data_root, experiment_config(config, []))
    return {run.id: root / run.id for run in config.runs if bool(run.control) == controls and (root / run.id / "run.json").is_file()}


MIN_CHECKED_PHOTOS = 5  # fewer photos may honestly show no outlined building


def check_weights(model_root: Path, config: CampaignConfig) -> None:
    """Stop when a file of the analysis models is damaged. The models of the runs are left out: they take minutes to read."""
    damaged = damaged_weights(model_root, skip=[run.model for run in config.runs if run.model])
    if damaged:
        raise RuntimeError(
            "damaged model files: " + ", ".join(str(path) for path in damaged)
            + ". Delete them, with the file each one links to, and run the command again to download them. Analyses made with them are not valid either."
        )


def check_instances(data_root: Path, config: CampaignConfig, images: list[str]) -> None:
    """Stop when no photo of several shows a single building: a model that does not work, not an empty street."""
    analyses = [read_json(data_root / config.dataset / "analysis" / f"{image}.json") for image in images]
    settings = [analysis for analysis in analyses if analysis and analysis["analysis_configuration"]["instances"]["enabled"]]
    if len(settings) >= MIN_CHECKED_PHOTOS and not any(analysis["visual_instances"] for analysis in settings):
        raise RuntimeError(f"no building was outlined in any of {len(settings)} photos, so the detector or the segmenter is not working; the results would mean nothing")


def run_campaign(
    data_root: Path, config: CampaignConfig, *, model_root: Path = Path("models"), limit: int | None = None, stages: set[str] | None = None,
    only_runs: set[str] | None = None, log: Callable[[str], None] = print,
) -> dict[str, Any]:
    stages = set(STAGES) if stages is None else stages
    unknown = {*(stages - set(STAGES)), *((only_runs or set()) - {run.id for run in config.runs})}
    if unknown:
        raise ValueError(f"unknown stages or runs: {', '.join(sorted(unknown))}")
    folder = campaign_dir(data_root, config)
    with analysis_settings(config.analysis):
        plan = make_plan(data_root, config, log=log)
    buildings = chosen_buildings(plan, limit, config.seed)
    if not buildings:
        # Before any photo or model: nothing could be scored.
        raise ValueError(f"no building has both a usable view and a {config.primary_floors} value, so nothing could be scored; see city-analyser-campaign plan")
    images = sorted({image for building in buildings for image in plan["buildings"][building]["images"]})
    state = read_json(folder / "state.json") or {"stages": {}}

    def done(stage: str, started: float, **facts: Any) -> None:
        state["stages"][stage] = {"finished_at": datetime.now(UTC).isoformat(timespec="seconds"), "seconds": round(time.perf_counter() - started, 1), "buildings": len(buildings), **facts}
        atomic_write_json(folder / "state.json", state)

    with analysis_settings(config.analysis):
        if "download" in stages:
            started = time.perf_counter()
            missing = download_images(data_root, config, images, log)
            done("download", started, panoramas=len(images), missing=missing)
            if missing * 10 > len(images):
                raise RuntimeError(f"{missing} of {len(images)} photos could not be downloaded; run the same command again")
        if "analysis" in stages:
            started = time.perf_counter()
            check_weights(model_root, config)
            with _stoppable() as stop:
                report = analyze_dataset(data_root, model_root, config.dataset, image_ids=images, stop=stop, verify=True)  # a finished photo may have lost its files
            _release_gpu_memory()
            new = len(report["rows"]) - report["failed"]
            done("analysis", started, panoramas=len(images), analyzed_now=new, failed=report["failed"], state=report["state"])
            if report["state"] == "interrupted":
                raise RuntimeError("stopped; the same command goes on from here")
            if report["state"] == "aborted":
                raise RuntimeError(report.get("abort_reason") or "the analysis stopped after repeated failures; see the messages above")
            if new:
                check_weights(model_root, config)  # again: the first analysis is what downloads them
            check_instances(data_root, config, images)
        if "references" in stages:
            started = time.perf_counter()
            # Again, now that the analyses say which walls were photographed (the cadastre needs them) and which footprints they used.
            built = REGISTERS[config.register].build_reference(data_root, config.dataset, data_root / ".groundtruth", log=log)  # type: ignore[index]
            done("references", started, matched=len(built["buildings"]))
        if "models" in stages:
            started = time.perf_counter()
            summaries = run_experiment(data_root, experiment_config(config, buildings), model_root=model_root, only=only_runs, log=log)
            done("models", started, runs={run: summary["statuses"] for run, summary in summaries.items()})
        if "report" in stages:
            from .campaign_report import write_campaign_report

            started = time.perf_counter()
            path = write_campaign_report(data_root, config, plan, buildings if limit is not None else None)
            done("report", started)
            log(f"Report: {path}")
    return state


# ---- status and command line -----------------------------------------------------------------------------------------------


def print_status(data_root: Path, config: CampaignConfig) -> None:
    folder = campaign_dir(data_root, config)
    plan, state = read_json(folder / "plan.json"), read_json(folder / "state.json") or {"stages": {}}
    if plan is None:
        print("Not planned yet: city-analyser-campaign plan writes the plan.")
        return
    if plan["settings_sha256"] != canonical_json_sha256(config.plan_settings()):
        print("The plan was made with other settings; the next plan or run makes it again.")
    manifest = read_json(data_root / config.dataset / "manifest.json") or {"images": []}
    on_disk = {record["id"] for record in manifest["images"] if record.get("local_file")}
    print(f"Planned: {len(plan['buildings'])} buildings, {len(plan['images'])} panoramas ({sum(image in on_disk for image in plan['images'])} downloaded)")
    for stage in STAGES:
        entry = state["stages"].get(stage)
        details = ", ".join(f"{key} {value}" for key, value in (entry or {}).items() if key not in ("finished_at", "runs"))
        print(f"  {stage:11s} " + (f"{entry['finished_at']}  {details}" if entry else "not run"))
    analysis = state["stages"].get("analysis") or {}
    if analysis.get("analyzed_now"):
        each = analysis["seconds"] / analysis["analyzed_now"]
        left = len(plan["images"]) - sum((data_root / config.dataset / "analysis" / f"{image}.json").is_file() for image in plan["images"])
        print(f"  Analysis took {each:.1f} s per panorama; {left} left, about {left * each / 3600:.1f} h at that speed")
    for run in config.runs:
        summary = read_json(experiment_dir(data_root, experiment_config(config, [])) / run.id / "run.json")
        if summary is None:
            print(f"  run {run.id}: not run")
            continue
        asked = [row["seconds"] for row in summary["rows"] if row["status"] == "written" and row["seconds"] > 0]
        left = len(plan["buildings"]) - len(summary["rows"])
        text = f"  run {run.id}: " + ", ".join(f"{status} {count}" for status, count in summary["statuses"].items())
        if asked and run.kind == "vlm":
            # The first building carries the loading of the model, so the median describes the rest.
            each = statistics.median(asked)
            text += f"; {each:.1f} s per building" + (f", about {math.ceil(left * each / 60)} min for the {left} left" if left > 0 else "")
        print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a neighborhood from its 360 photos and score the result against independent references.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("plan", "find photos, footprints and references; no photo downloaded, no model loaded"), ("run", "do everything that is left to do"),
                       ("status", "what is done and what is left"), ("report", "score the runs already done")):
        command = commands.add_parser(name, help=text)
        command.add_argument("config", type=Path, help="campaign file, e.g. campaigns/helsinki-jatkasaari.toml")
        command.add_argument("--data-root", type=Path, default=Path("data"))
        if name == "plan":
            command.add_argument("--refresh", action="store_true", help="look for photos and references again")
        if name == "run":
            command.add_argument("--model-root", type=Path, default=Path("models"))
            command.add_argument("--limit-buildings", type=int, metavar="N", help="a trial of every stage on N buildings of the development blocks")
            command.add_argument("--stages", help=f"comma-separated, from {', '.join(STAGES)} (default: all)")
            command.add_argument("--runs", help="comma-separated run ids for the models stage (default: all)")
        if name == "report":
            command.add_argument("--test", action="store_true", help="open the test blocks; the date and settings are written down")
    args = parser.parse_args()
    try:
        config = load_campaign(args.config)
        if args.command == "plan":
            with analysis_settings(config.analysis):
                print_plan(make_plan(args.data_root, config, refresh=args.refresh))
        elif args.command == "status":
            print_status(args.data_root, config)
        elif args.command == "run":
            if args.limit_buildings is not None and args.limit_buildings < 1:
                raise ValueError("--limit-buildings must be at least 1")
            run_campaign(args.data_root, config, model_root=args.model_root, limit=args.limit_buildings, stages=set(args.stages.split(",")) if args.stages else None,
                         only_runs=set(args.runs.split(",")) if args.runs else None)
        else:
            from .campaign_report import write_campaign_report

            plan = read_json(campaign_dir(args.data_root, config) / "plan.json")
            if plan is None:
                raise ValueError("nothing to report: the campaign has not been planned")
            with analysis_settings(config.analysis):
                print(f"Report: {write_campaign_report(args.data_root, config, plan, None, test=args.test)}")
    except KeyboardInterrupt:
        print("Stopped; the same command goes on from here.", file=sys.stderr)
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
