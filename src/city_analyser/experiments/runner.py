"""Run an experiment's runs into their own folders, resumably, without touching the dataset's attributes.

Each run writes ``data/<dataset>/experiments/<name>/<run>/attributes/...``
(same layout as a dataset, so the card and metrics code read it unchanged) and
``run.json`` with its configuration, versions, code revision, timings and errors.
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import statistics
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from ..analysis_cache import atomic_write_json
from ..attributes.choice import (
    CHOICE_VERSION,
    PROTOCOLS,
    ChoiceProvider,
    choice_fingerprint,
)
from ..attributes.cli import (
    ModelSettings,
    attributes_path,
    load_crops,
    osm_tags,
    read_attributes,
    write_attributes,
)
from ..attributes.geometry import (
    GEOMETRY_VERSION,
    WindowDetector,
    building_geometry,
    dataset_measurements,
)
from ..attributes.prior import osm_prior
from ..attributes.regional import GUIDANCE_VERSION
from ..attributes.taxonomy import TAXONOMY_VERSION
from ..attributes.vlm import (
    PROMPT_VERSION,
    VLMProvider,
    inputs_fingerprint,
    no_clean_view_result,
)
from ..batch_analysis import _release_gpu_memory
from ..building_analysis import ANALYSIS_VERSION, panorama_analysis_files
from ..building_inspection.crops import (
    analyzed_building_ids,
    crops_directory,
    export_building_crops,
    set_aside_views,
)
from ..city_blocks import city_blocks
from ..datasets import dataset_manifest
from ..groundtruth import load_truth
from ..osm_footprints import heights_hidden
from ..osm_snapshot import snapshot_features
from .config import ExperimentConfig, RunConfig


def experiment_dir(data_root: Path, config: ExperimentConfig) -> Path:
    return data_root / config.dataset / "experiments" / config.name


def code_revision() -> str | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit}{'+changes' if dirty else ''}"


# Only a geometry run answers this: without one, a building known only by its height would cost a model call and score nothing.
MEASURED_ONLY = {"height_m"}


def select_buildings(data_root: Path, config: ExperimentConfig) -> list[str]:
    dataset_dir = data_root / config.dataset
    analyzed = analyzed_building_ids(dataset_dir.resolve())
    if config.only is not None:
        analyzed = [building for building in analyzed if building in set(config.only)]
    if config.buildings == "with_truth":
        ignored = set() if any(run.kind == "geometry" for run in config.runs) else MEASURED_ONLY
        with_truth = {building for source in config.truth for building, values in load_truth(dataset_dir, source).items() if set(values) - ignored}
        analyzed = [building for building in analyzed if building in with_truth]
    return analyzed[: config.limit] if config.limit else analyzed


def _run_prior(dataset_dir: Path, run_dir: Path, buildings: list[str], record: Callable[..., None]) -> None:
    manifest = dataset_manifest(dataset_dir.parent, dataset_dir.name)
    for building in buildings:
        started = time.perf_counter()
        tags = osm_tags(dataset_dir.resolve(), manifest, building)
        if tags is None:
            record(building, "no_tags", time.perf_counter() - started)
            continue
        write_attributes(run_dir, osm_prior(building, tags))
        record(building, "written", time.perf_counter() - started)


def _run_saved(dataset_dir: Path, run_dir: Path, run: RunConfig, buildings: list[str], record: Callable[..., None]) -> None:
    for building in buildings:
        source = attributes_path(dataset_dir, building, run.provider or "")
        if not source.is_file():
            record(building, "missing", 0.0)
            continue
        # A snapshot, so the report does not change when the dataset's answers do.
        target = attributes_path(run_dir, building, run.provider or "")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        record(building, "copied", 0.0)


def _run_geometry(dataset_dir: Path, run_dir: Path, run: RunConfig, buildings: list[str], record: Callable[..., None], model_root: Path, log: Callable[[str], None]) -> None:
    analyses = [json.loads(path.read_text(encoding="utf-8")) for path in panorama_analysis_files(dataset_dir)]
    hidden = {(analysis.get("analysis_configuration") or {}).get("osm_heights") == "hidden" for analysis in analyses if analysis.get("version") == ANALYSIS_VERSION}
    if run.hide_osm_heights and (hidden != {True} or not heights_hidden()):
        raise ValueError(f"run {run.id} hides the OSM heights, but the dataset was analyzed with them. "
                         "Set BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS = \"1\" under [analysis] and analyze it again (the model stages are reused)")
    started = time.perf_counter()
    detector = WindowDetector(model_root) if run.windows else None
    measured = dataset_measurements(dataset_dir, dataset_manifest(dataset_dir.parent, dataset_dir.name), log, windows=detector)
    seconds = (time.perf_counter() - started) / max(1, len(buildings))
    for building in buildings:
        entry = measured.get(building, {"heights": [], "storeys": [], "windows": []})
        result = building_geometry(building, entry["heights"], entry["storeys"], entry.get("windows"))
        if hidden == {True}:
            result.run["osm_heights"] = "hidden"
        write_attributes(run_dir, result)
        record(building, "written", seconds)


def donors(buildings: list[str], blocks: dict[str, str], seed: int) -> dict[str, str]:
    """For the donor control: another building per building, always from another block, the same on every run."""
    order = sorted(buildings)
    random.Random(f"donor/{seed}").shuffle(order)
    found = {}
    for index, building in enumerate(order):
        own = blocks.get(building, building)
        other = next((name for name in (*order[index + 1:], *order[:index]) if blocks.get(name, name) != own), None)
        if other is not None:
            found[building] = other
    return found


def _blank(image: bytes) -> bytes:
    with Image.open(io.BytesIO(image)) as source:
        size = source.size
    output = io.BytesIO()
    Image.new("RGB", size, (127, 127, 127)).save(output, format="JPEG", quality=92)
    return output.getvalue()


def _run_vlm(dataset_dir: Path, run_dir: Path, run: RunConfig, buildings: list[str], record: Callable[..., None], model_root: Path, log: Callable[[str], None]) -> None:
    manifest = dataset_manifest(dataset_dir.parent, dataset_dir.name)
    images = {str(image["id"]): image for image in manifest["images"] if isinstance(image, dict) and "id" in image}
    settings = ModelSettings(run.backend, run.model or "", run.url, options=dict(run.options), cache_dir=model_root)
    provider: VLMProvider | ChoiceProvider | None = None
    asked = PROTOCOLS.get(run.protocol)
    lenders: dict[str, str] = {}
    if run.control == "donor":
        with_crops = [building for building in buildings if any(crops_directory(dataset_dir.resolve(), building, run.crop).glob("crop-*.json"))]
        lenders = donors(with_crops, city_blocks(list(snapshot_features(manifest["images"])[0].values())), run.seed)
    for number, building in enumerate(buildings, start=1):
        crops = load_crops(dataset_dir.resolve(), building, images, run.crop)
        if crops and run.control == "donor":
            lender = lenders.get(building)
            crops = [replace(crop, reference={**crop.reference, "control": "donor", "donor": lender}) for crop in load_crops(dataset_dir.resolve(), lender, images, run.crop)] if lender else []
            if not crops:
                record(building, "no_donor", 0.0)
                continue
        elif crops and run.control == "blank":
            crops = [replace(crop, image=_blank(crop.image), reference={**crop.reference, "control": "blank"}) for crop in crops]
        if not crops:
            set_aside = set_aside_views(dataset_dir.resolve(), building, run.crop)
            if set_aside:
                # Every view's mask was flagged: the model is not asked, and the run says so.
                write_attributes(run_dir, no_clean_view_result(building, settings.provider_name, set_aside))
            record(building, "no_clean_view" if set_aside else "no_crops", 0.0)
            continue
        if not run.regional_guidance:
            crops = [replace(crop, region=None) for crop in crops]
        if not run.capture_context:
            crops = [replace(crop, context=None) for crop in crops]
        name = settings.provider_name
        previous = read_attributes(run_dir, building, name)
        if previous and (previous.get("run") or {}).get("inputs_sha256") == (choice_fingerprint(name, crops, asked, run.seed) if asked else inputs_fingerprint(name, crops)):
            record(building, "unchanged", 0.0)
            continue
        if provider is None:
            log(f"  loading {settings.model} ({settings.backend})")
            provider = (ChoiceProvider(settings.client(), name, asked, seed=run.seed, min_views=run.min_views, min_share=run.min_share) if asked
                        else VLMProvider(settings.client(), name, min_views=run.min_views, min_share=run.min_share))
        started = time.perf_counter()
        result = provider.predict(building, crops)
        write_attributes(run_dir, result)
        errors = sum("error" in view for view in result.evidence)
        record(building, "written" if not errors else "written_with_errors", time.perf_counter() - started, views=len(crops), errors=errors)
        log(f"  [{number}/{len(buildings)}] {building}: {len(crops)} views in {time.perf_counter() - started:.1f} s")


@contextmanager
def analysis_settings(settings: dict[str, str]) -> Iterator[None]:
    """The experiment's BUILDING_ANALYSIS_* settings for the length of the run, then the previous ones."""
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


NO_EVIDENCE = ("no analysis of this dataset matches the current BUILDING_ANALYSIS_* settings, so no building has crops or tags. "
               "Set the ones the dataset was analyzed with under [analysis] in the experiment file "
               "(for example BUILDING_ANALYSIS_MODEL = \"balanced\"), or analyze it again with these.")


def run_experiment(
    data_root: Path, config: ExperimentConfig, *, model_root: Path = Path("models"), only: set[str] | None = None, log: Callable[[str], None] = print,
) -> dict[str, Any]:
    with analysis_settings(config.analysis):
        return _run_experiment(data_root, config, model_root=model_root, only=only, log=log)


def _run_experiment(
    data_root: Path, config: ExperimentConfig, *, model_root: Path, only: set[str] | None, log: Callable[[str], None],
) -> dict[str, Any]:
    dataset_dir = data_root / config.dataset
    if not (dataset_dir / "manifest.json").is_file():
        raise ValueError(f"no dataset at {dataset_dir}")
    buildings = select_buildings(data_root, config)
    if not buildings:
        raise ValueError("no building to run: build reference data first (city-analyser-groundtruth) or set buildings = \"all\"")
    for crop_shape in sorted({run.crop for run in config.runs if run.kind == "vlm"}):
        # A building whose views were all set aside has no crop, and keeps none until its analysis changes.
        missing_crops = [building for building in buildings if not any(crops_directory(dataset_dir.resolve(), building, crop_shape).glob("crop-*.json"))]
        if missing_crops:
            log(f"Exporting {crop_shape} crops for {len(missing_crops)} buildings...")
            exported = export_building_crops(data_root, config.dataset, missing_crops, per_building=config.per_building, mask_others=True, shape=crop_shape)
            if len(missing_crops) == len(buildings) and not exported["buildings"]:
                raise ValueError(NO_EVIDENCE)
    summaries = {}
    for run in config.runs:
        if only and run.id not in only:
            continue
        run_dir = experiment_dir(data_root, config) / run.id
        log(f"Run {run.id} ({run.kind}) on {len(buildings)} buildings")
        rows: list[dict[str, Any]] = []

        def record(building: str, status: str, seconds: float, **extra: Any) -> None:
            rows.append({"building": building, "status": status, "seconds": round(seconds, 3), **extra})

        started = datetime.now(UTC).isoformat(timespec="seconds")
        if run.kind == "prior":
            _run_prior(dataset_dir, run_dir, buildings, record)
        elif run.kind == "saved":
            _run_saved(dataset_dir, run_dir, run, buildings, record)
        elif run.kind == "geometry":
            _run_geometry(dataset_dir, run_dir, run, buildings, record, model_root, log)
        else:
            _run_vlm(dataset_dir, run_dir, run, buildings, record, model_root, log)
        timed = [row["seconds"] for row in rows if row["seconds"] > 0]
        summary = {
            "experiment": config.name, "dataset": config.dataset, "run": run.to_dict(), "analysis": config.analysis, "started_at": started,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"), "code_revision": code_revision(),
            "versions": {"prompt": PROMPT_VERSION, "guidance": GUIDANCE_VERSION, "taxonomy": TAXONOMY_VERSION, "analysis": ANALYSIS_VERSION, "choice": CHOICE_VERSION, "geometry": GEOMETRY_VERSION},
            "buildings": len(buildings), "statuses": {status: sum(row["status"] == status for row in rows) for status in sorted({row["status"] for row in rows})},
            "seconds_per_building": {"median": round(statistics.median(timed), 2), "mean": round(statistics.mean(timed), 2)} if timed else None,
            "rows": rows,
        }
        atomic_write_json(run_dir / "run.json", summary)
        _release_gpu_memory()  # the next run may load another model
        summaries[run.id] = summary
        log(f"  {summary['statuses']}")
        if rows and all(row["status"] in {"no_tags", "no_crops", "no_clean_view"} for row in rows) and run.kind != "saved":
            log(f"  Warning: {NO_EVIDENCE}")
    return summaries


def run_predictions(run_dir: Path) -> dict[str, dict[str, Any]]:
    """``{building: predictions}`` written by one run."""
    predictions = {}
    for path in sorted((run_dir / "attributes").rglob("attributes-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        predictions[payload["building"]["id"]] = payload["predictions"]
    return predictions
