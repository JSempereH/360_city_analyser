"""Semantic segmentation of a panorama: building and vegetation confidences from SegFormer or Mask2Former.

The panorama is cut into perspective views (PERSPECTIVE_VIEWS), segmented on the
inference device, and the per-class confidences are projected back to the
panorama. PyTorch and Transformers are imported only when a model runs.
"""

from __future__ import annotations

import importlib
import math
import os
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .panorama_geometry import panorama_to_tile_grid, perspective_tiles_torch

# Panoramas are analyzed at most this wide.
ANALYSIS_MAX_WIDTH = 2048
# B5 materially improves facade boundaries in shadows and vegetation. It fits
# the project's 4 GB NVIDIA GPU at 512 px tiles; CPU uses B0 to stay usable.
GPU_MODEL_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
CPU_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
HIGH_ACCURACY_MODEL_ID = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
# Bump only when this stage's cached output changes (see stage_cache).
SEMANTIC_STAGE_VERSION = 1
# Mask2Former confidences are the winning class's share of the per-class scores (version 2); version 1 stored
# the argmax as 0 or 1, which left BUILDING_ANALYSIS_MIN_CONFIDENCE without effect for that architecture.
MASK2FORMER_SCORES_VERSION = 2
# Mask2FormerImageProcessor.post_process_semantic_segmentation upsamples the mask logits to this size first.
MASK2FORMER_MASK_SIZE = 384
# Semantic confidences are stored as uint8 (255 = 1.0).
CONFIDENCE_SCALE = 255
# Model input resolution when BUILDING_ANALYSIS_TILE_SIZE is unset; these match
# each processor's own training resize so the default compute is unchanged.
SEGFORMER_TILE_SIZE = 512
MASK2FORMER_TILE_SIZE = 384
DEFAULT_SEGMENTATION_BATCH_SIZE = 4
PERSPECTIVE_FOV_DEGREES = 84
PERSPECTIVE_PITCHES_DEG = (0, 45)
HORIZONTAL_YAWS = tuple(step * math.pi / 3 for step in range(6))
# Close facades commonly extend above a horizon-only 84° perspective tile.
# The upward ring overlaps it and covers the upper stories to the zenith.
PERSPECTIVE_VIEWS = tuple((yaw, math.radians(pitch)) for pitch in PERSPECTIVE_PITCHES_DEG for yaw in HORIZONTAL_YAWS)


def require_torch() -> Any:
    """PyTorch, which an extra provides: the one choice uv sync cannot make for this machine."""
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise RuntimeError("Building analysis needs PyTorch: run uv sync --extra cpu (or --extra cu126 with CUDA), then retry.") from error


def inference_device(torch: Any) -> Any:
    """Device for all model stages: BUILDING_ANALYSIS_DEVICE or the best available."""
    configured = os.environ.get("BUILDING_ANALYSIS_DEVICE", "auto").strip().lower()
    if configured == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        return torch.device("mps" if mps is not None and mps.is_available() else "cpu")
    try:
        device = torch.device(configured)
    except RuntimeError as error:
        raise RuntimeError("BUILDING_ANALYSIS_DEVICE must be auto, cpu, cuda, cuda:<index> or mps.") from error
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("BUILDING_ANALYSIS_DEVICE requests CUDA, but PyTorch cannot see a CUDA GPU.")
    return device


def segmentation_model_spec(torch: Any = None) -> tuple[str, str]:
    """Choose an accurate street-scene model when the available GPU can hold it.

    PyTorch is imported only for the automatic choice, which depends on the GPU.
    """
    requested = os.environ.get("BUILDING_ANALYSIS_MODEL", "auto").strip()
    if requested == "high":
        return HIGH_ACCURACY_MODEL_ID, "mask2former"
    if requested == "balanced":
        return GPU_MODEL_ID, "segformer"
    if re.fullmatch(r"b[0-5]", requested):
        return f"nvidia/segformer-{requested}-finetuned-cityscapes-1024-1024", "segformer"
    if requested not in {"", "auto"}:
        return requested, "mask2former" if "mask2former" in requested.lower() else "segformer"
    torch = torch or require_torch()
    device = inference_device(torch)
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 12 * 1024 ** 3:
        return HIGH_ACCURACY_MODEL_ID, "mask2former"
    return (GPU_MODEL_ID, "segformer") if device.type == "cuda" else (CPU_MODEL_ID, "segformer")


def _segmentation_tile_size(architecture: str) -> int:
    """Edge of each perspective tile, which is also the model input resolution."""
    default = MASK2FORMER_TILE_SIZE if architecture == "mask2former" else SEGFORMER_TILE_SIZE
    configured = os.environ.get("BUILDING_ANALYSIS_TILE_SIZE", "").strip()
    if not configured:
        return default
    try:
        tile_size = int(configured)
    except ValueError as error:
        raise RuntimeError("BUILDING_ANALYSIS_TILE_SIZE must be an integer between 256 and 1024.") from error
    if not 256 <= tile_size <= 1024:
        raise RuntimeError("BUILDING_ANALYSIS_TILE_SIZE must be between 256 and 1024.")
    return tile_size


def _segmentation_batch_size() -> int:
    configured = os.environ.get("BUILDING_ANALYSIS_BATCH_SIZE", "").strip()
    if not configured:
        return DEFAULT_SEGMENTATION_BATCH_SIZE
    try:
        batch_size = int(configured)
    except ValueError as error:
        raise RuntimeError(f"BUILDING_ANALYSIS_BATCH_SIZE must be an integer between 1 and {len(PERSPECTIVE_VIEWS)}.") from error
    if not 1 <= batch_size <= len(PERSPECTIVE_VIEWS):
        raise RuntimeError(f"BUILDING_ANALYSIS_BATCH_SIZE must be between 1 and {len(PERSPECTIVE_VIEWS)}.")
    return batch_size


def segmentation_minimum_confidence() -> float:
    configured = os.environ.get("BUILDING_ANALYSIS_MIN_CONFIDENCE", "0.30").strip()
    try:
        confidence = float(configured)
    except ValueError as error:
        raise RuntimeError("BUILDING_ANALYSIS_MIN_CONFIDENCE must be a number between 0 and 1.") from error
    if not 0 < confidence <= 1:
        raise RuntimeError("BUILDING_ANALYSIS_MIN_CONFIDENCE must be between 0 and 1.")
    return confidence


def may_use_mask2former(requested_model: str) -> bool:
    """Whether a BUILDING_ANALYSIS_MODEL value can resolve to Mask2Former (``auto`` does on a GPU of 12 GB or more).

    Decided from the setting alone, so that recording the configuration never imports PyTorch.
    """
    return requested_model in {"", "auto", "high"} or "mask2former" in requested_model.lower()


def _label_id(labels: dict[int, str], category: str) -> int | None:
    return next(
        (key for key, value in labels.items() if value == category or value.endswith((f"--{category}", f"/{category}"))),
        None,
    )


@lru_cache(maxsize=4)
def load_segmentation_model(model_id: str, architecture: str, model_root: str, device_name: str, revision: str | None) -> tuple[Any, Any]:
    torch = require_torch()
    transformers = importlib.import_module("transformers")
    processor = transformers.AutoImageProcessor.from_pretrained(model_id, cache_dir=Path(model_root), revision=revision)
    model_class = transformers.Mask2FormerForUniversalSegmentation if architecture == "mask2former" else transformers.SegformerForSemanticSegmentation
    model = model_class.from_pretrained(model_id, cache_dir=Path(model_root), revision=revision).to(torch.device(device_name)).eval()
    return processor, model


def cached_model_revision(model_id: str, model_root: Path, requested: str | None) -> str | None:
    """Commit a model will load from the local Hugging Face cache, without loading it.

    Stage cache keys need the revision before the model is loaded, so a cache
    hit never loads it. Falls back to the requested revision for weights that
    are not in the cache yet (they resolve on first download).
    """
    if requested and re.fullmatch(r"[0-9a-f]{40}", requested):
        return requested
    reference = model_root / f"models--{model_id.replace('/', '--')}" / "refs" / (requested or "main")
    try:
        return reference.read_text(encoding="utf-8").strip() or requested
    except OSError:
        return requested


def semantic_stage_identity(model_root: Path, panorama_sha256: str) -> dict[str, Any]:
    """Everything the semantic confidences depend on; the minimum confidence is applied later."""
    model_id, architecture = segmentation_model_spec()
    requested_revision = os.environ.get("BUILDING_ANALYSIS_MODEL_REVISION", "").strip() or None
    return {
        "version": SEMANTIC_STAGE_VERSION,
        "panorama_sha256": panorama_sha256,
        "analysis_width": ANALYSIS_MAX_WIDTH,
        "model": model_id,
        "architecture": architecture,
        "revision": cached_model_revision(model_id, model_root, requested_revision),
        "tile_size": _segmentation_tile_size(architecture),
        "views": [[round(yaw, 6), round(pitch, 6)] for yaw, pitch in PERSPECTIVE_VIEWS],
        "field_of_view_degrees": PERSPECTIVE_FOV_DEGREES,
        **({"scores_version": MASK2FORMER_SCORES_VERSION} if architecture == "mask2former" else {}),
    }


def _mask2former_class_scores(torch: Any, output: Any, tile_size: int) -> Any:
    """Per-class semantic scores ``(batch, classes, tile, tile)`` of a Mask2Former output.

    The computation of ``Mask2FormerImageProcessor.post_process_semantic_segmentation``, whose argmax is the label
    map, kept as scores: each class sums its probability over the queries, weighted by their mask probability.
    """
    masks = torch.nn.functional.interpolate(
        output.masks_queries_logits, size=(MASK2FORMER_MASK_SIZE, MASK2FORMER_MASK_SIZE), mode="bilinear", align_corners=False,
    )
    classes = output.class_queries_logits.softmax(dim=-1)[..., :-1]  # without the null class
    scores = torch.einsum("bqc, bqhw -> bchw", classes, masks.sigmoid())
    return torch.nn.functional.interpolate(scores, size=(tile_size, tile_size), mode="bilinear", align_corners=False)


def _tile_scores(
    torch: Any, processor: Any, model: Any, architecture: str, tiles: Any, tile_size: int,
    device: Any, building_label: int, vegetation_label: int,
) -> tuple[Any, Any]:
    """Per-pixel building and vegetation confidence for a batch of [0, 1] RGB tiles, on device."""
    # Tiles are sampled at the model resolution on the device, so only the
    # processor's rescaling and normalization are left to apply.
    pixel_values = tiles * 255
    if getattr(processor, "do_rescale", True):
        pixel_values = pixel_values * processor.rescale_factor
    if getattr(processor, "do_normalize", True):
        mean = torch.tensor(processor.image_mean, device=device, dtype=tiles.dtype)[None, :, None, None]
        std = torch.tensor(processor.image_std, device=device, dtype=tiles.dtype)[None, :, None, None]
        pixel_values = (pixel_values - mean) / std
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        output = model(pixel_values=pixel_values)
        if architecture == "mask2former":
            scores = _mask2former_class_scores(torch, output, tile_size).float()
            labels = scores.argmax(dim=1)
            # The scores do not sum to one (queries overlap): normalized over the classes they are the winner's
            # share, comparable with SegFormer's softmax probability.
            share = scores / scores.sum(dim=1, keepdim=True).clamp_min(1e-6)
            return share[:, building_label] * (labels == building_label), share[:, vegetation_label] * (labels == vegetation_label)
        logits = torch.nn.functional.interpolate(output.logits, size=(tile_size, tile_size), mode="bilinear", align_corners=False)
        labels = logits.argmax(dim=1)
        probabilities = torch.nn.functional.softmax(logits.float(), dim=1)
        # Preserve the semantic winner while using its probability to
        # reject uncertain single-view predictions at overlap seams.
        building = probabilities[:, building_label] * (labels == building_label)
        vegetation = probabilities[:, vegetation_label] * (labels == vegetation_label)
        return building, vegetation


def _panorama_tensor(torch: Any, panorama: Any, device: Any) -> Any:
    """``(1, 3, H, W)`` float panorama in [0, 1] on ``device``."""
    return torch.from_numpy(panorama).to(device).permute(2, 0, 1)[None].float() / 255


def load_analysis_panorama(image_path: Path) -> Any:
    """Validated equirectangular RGB array at the analysis resolution (<= 2048 wide)."""
    with Image.open(image_path) as source:
        source = source.convert("RGB")
        if source.width < 512 or source.height < 256:
            raise ValueError("The panorama resolution is too low for building analysis (minimum 512x256).")
        if not math.isclose(source.width / source.height, 2.0, rel_tol=0.03):
            raise ValueError("The image is not a valid 2:1 equirectangular panorama.")
        analysis_width = min(ANALYSIS_MAX_WIDTH, source.width)
        # A writable array, so torch can share its memory on CPU.
        return np.array(source.resize((analysis_width, analysis_width // 2), Image.Resampling.LANCZOS))


def semantic_confidences(panorama: Any, model_root: Path, progress: Callable[[str], None]) -> tuple[Any, Any, str, str, str | None]:
    """Building and vegetation confidence (uint8, 255 = 1.0) for an analysis-resolution panorama."""
    torch = require_torch()
    device = inference_device(torch)
    model_id, architecture = segmentation_model_spec(torch)
    requested_revision = os.environ.get("BUILDING_ANALYSIS_MODEL_REVISION", "").strip() or None
    progress(f"Loading {model_id} on {device.type.upper()}...")
    processor, model = load_segmentation_model(model_id, architecture, str(model_root.resolve()), str(device), requested_revision)
    labels = {int(key): str(value).lower() for key, value in model.config.id2label.items()}
    building_label = _label_id(labels, "building")
    vegetation_label = _label_id(labels, "vegetation")
    if building_label is None or vegetation_label is None:
        raise RuntimeError("The downloaded model does not include building and vegetation labels.")
    analysis_height, analysis_width = panorama.shape[:2]
    tile_size = _segmentation_tile_size(architecture)
    source = _panorama_tensor(torch, panorama, device)
    # Several overlapping perspective views can reach one equirectangular
    # pixel. Keep their strongest semantic evidence instead of a boolean union.
    building_confidence = torch.zeros((analysis_height, analysis_width), dtype=torch.float32, device=device)
    vegetation_confidence = torch.zeros_like(building_confidence)
    batch_size = _segmentation_batch_size()
    start = 0
    while start < len(PERSPECTIVE_VIEWS):
        stop = min(start + batch_size, len(PERSPECTIVE_VIEWS))
        progress(f"Segmenting perspectives {start + 1}-{stop}/{len(PERSPECTIVE_VIEWS)} on {device.type.upper()}...")
        try:
            tiles = perspective_tiles_torch(torch, source, PERSPECTIVE_VIEWS[start:stop], tile_size, PERSPECTIVE_FOV_DEGREES)
            building, vegetation = _tile_scores(
                torch, processor, model, architecture, tiles, tile_size, device, building_label, vegetation_label,
            )
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            # Small GPUs: retry the same tiles with half the batch.
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            continue
        scores = torch.stack((building, vegetation), dim=1).float()
        for offset, (yaw, pitch) in enumerate(PERSPECTIVE_VIEWS[start:stop]):
            grid, visible = panorama_to_tile_grid(torch, analysis_width, analysis_height, yaw, pitch, PERSPECTIVE_FOV_DEGREES, device)
            sampled = torch.nn.functional.grid_sample(scores[offset:offset + 1], grid, mode="bilinear", align_corners=False)[0]
            building_confidence = torch.where(visible, torch.maximum(building_confidence, sampled[0]), building_confidence)
            vegetation_confidence = torch.where(visible, torch.maximum(vegetation_confidence, sampled[1]), vegetation_confidence)
        start = stop
    resolved_revision = getattr(model.config, "_commit_hash", None) or requested_revision
    return _quantized(building_confidence), _quantized(vegetation_confidence), device.type, model_id, resolved_revision


def _quantized(confidence: Any) -> Any:
    return (confidence.clamp(0, 1) * CONFIDENCE_SCALE).round().byte().cpu().numpy()


def confident(confidence: Any) -> Any:
    """Apply the configured minimum confidence to a quantized confidence map."""
    # Round half up: a quantized value q stands for confidences in [q - 0.5, q + 0.5) / 255.
    return confidence >= int(segmentation_minimum_confidence() * CONFIDENCE_SCALE + 0.5)


def segment_buildings(panorama: Any, model_root: Path, progress: Callable[[str], None]) -> tuple[Any, Any, int, str, str, str | None]:
    """Uncached building and vegetation masks; used by benchmarks and evaluation."""
    building, vegetation, device, model_id, revision = semantic_confidences(panorama, model_root, progress)
    return confident(building), confident(vegetation), int(panorama.shape[1]), device, model_id, revision
