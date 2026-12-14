# Deterministic building attributes (November 2026)

This review asks whether the pipeline captures geometry (footprints, poses, heights, storeys) in the best way available, and how much of a building's description can come from deterministic, auditable steps before a vision-language model (VLM) is needed. Numbers marked "measured" come from this repository; the rest come from the cited papers and have not been reproduced here.

## 1. Where each attribute can come from

| Attribute | Deterministic source available | Model needed | Status |
|---|---|---|---|
| Footprint and identity | OSM polygon, projected walls, visual instances | Instance stage (Grounding DINO + SAM 2) | In production; the projection is exact, errors come from pose and OSM |
| Facade extent per panorama | Instance mask named by the projected walls | Same | In production |
| Height (m) | Single-view metrology: mask top and base, wall distance, camera tilt | No | **New, experimental** (`--provider geometry`) |
| Storey height (m) | Vertical periodicity of a metric facade orthophoto | No | **New, experimental** |
| Storeys | Height and storey height; or rows of window detections | Optionally a window detector | Experimental; the VLM is still better (section 4) |
| Use, facade material, age, GEM structure | OSM tags when present | Yes: VLM or a supervised classifier | VLM provider, optional |

The VLM was already optional (`city-analyser-survey --no-vlm`, `city-analyser-attributes --provider prior`). It now has a deterministic neighbor for the geometric attributes, and the card prefers values in this order: a review, then an OSM tag, then a model answer, then the measurement. The measurement fills floors only when no model answered.

## 2. Review of the geometry pipeline

**What is already right.** Footprints are projected exactly: an azimuthal-equidistant frame per camera, one ray per panorama column intersected with each wall segment (per-column depth, not one mean distance per trapezoid), party walls removed, line-of-sight occlusion against every edge, and a z-buffer. Tilted cameras are leveled with the same Rodrigues rotation in the analysis and in the viewer. Building extent comes from image instances and footprints only name them, so a pose error moves names, not boundaries. Model outputs are content-addressed in `stage_cache` and analyses are versioned, fingerprinted and published atomically. That is the right base for auditable research runs.

**Fixed in this review:**

| Issue | Change | Effect (measured) |
|---|---|---|
| `visible_facades` tested every facing wall against every edge in Python, one wall at a time (O(E²)), and every visibility sample against every edge | Shared walls are found once per scene from an STR tree (`shared_wall_edges`, cached across pose translations). Occlusion tests only the edges closer than each target: an edge farther than the target cannot cross the sight line | Valencia centro, 6 panoramas: 60.5 s to 10.9 s in `visible_facades` (5.5x). Pose search calls it about 10 times per panorama. Results are identical (`tests/test_building_analysis.py` keeps the one-wall test as the reference) |

**Open findings, by impact on a production research run:**

1. **The OSM cache expired silently (fixed).** `data/.osm-cache` cells were refetched from Overpass after 30 days (`BUILDING_ANALYSIS_OSM_CACHE_DAYS`), so re-running association or any measurement later could use other footprints than the published analysis. This review hit it: a first measurement run refreshed 8 cells, after which 72 of the 89 Ciutat Vella analyses (and 5 in Valencia centro) no longer matched their `footprints_sha256`. `city-analyser-osm` now verifies every analysis against the cache, freezes the cells a dataset uses, and rebuilds cells as OSM was on a date through Overpass attic queries, keeping every replaced snapshot under `replaced/`. The geometric measurement refuses a panorama whose footprints differ from its analysis. A dated Overpass snapshot suits study neighborhoods; a city-scale run should still load a dated Geofabrik extract.
2. **Pose error dominates geometric measurement.** On the 84 evaluated buildings, the OSM wall distance and the distance implied by the facade's ground line disagree by a median factor of 1.18, with an IQR of 0.77 to 2.02 (measured). The refined pose is accepted by a silhouette IoU on a 3x3x3 grid (±4 m, ±6 degrees), which cannot correct larger errors and is ambiguous along streets. Learned image-to-OSM localization (OrienterNet, OSMLoc, and 2026 coarse-to-fine OSM re-localization) remains the strongest upgrade, but it needs a GPU, and OrienterNet weights are non-commercial. A cheap deterministic step first: use the ground-line distance of every building as a range constraint in the pose search (it is independent of GPS).
3. **One camera height for every rig.** The analysis assumes 1.7 m and the viewer arrows 2.1 m. Mapillary mixes car roofs (about 2.0 to 2.5 m), backpacks and handheld sticks. Estimated per panorama from the ground line, the median is 1.70 m with an IQR of 1.37 to 2.74 m (measured). The camera height enters every wall projection, so it should be estimated per panorama and recorded in the analysis.
4. **Leveling costs 1.3 s per panorama.** `_level_lookup` builds a full-resolution float64 lookup for each distinct `camera_up` (an LRU of 4 rarely hits). Rendering directly in the tilted frame, or using float32 at the owner-buffer resolution, would remove most of it.
5. **Panoramas are analyzed at 2048 px** (`ANALYSIS_MAX_WIDTH`, and the evaluated datasets were downloaded as `thumb_2048`). One pixel is 0.176 degrees, so a roof line 30 m away is uncertain by about 9 cm per pixel near the horizon, and more at steep elevations. Windows on far facades are a few pixels tall. The orthophotos would benefit from the full-resolution image even if the models keep 2048 px.

## 3. State of the art, per sub-problem

| Sub-problem | Current approach here | State of the art | Recommendation |
|---|---|---|---|
| Height from street view | None until now | Single-view metrology from footprint and camera model: CBHE (corner and roof-line candidates from 2D maps, pinhole model), Statistics Canada's BHEDC. 2025 work adds cross-view footprint matching (Baidu panoramas) and diffusion inpainting against occlusion | Implemented (ground-line variant, section 4). Learned methods need local training data |
| Storey count | VLM vote | Facade parsing, then storeys from the vertical distribution of windows: Mask R-CNN on rectified images with KDE maxima (TU Delft 2023), YOLO detectors pretrained on Facade-WHU or CMP with rules, HafenCity 2026 pipeline, GATA2Floor (graph attention, 2026) | Add a window detector on the metric orthophotos already built here; count rows deterministically. Grounding DINO is already loaded and can be prompted with "window." before training anything |
| Building instances | Grounding DINO tiny + SAM 2.1 small | SAM 3 / 3.1: text-prompted concept segmentation returning every "building" instance directly. SAM License: commercial use allowed, with conditions; checkpoints gated | Test on the GPU worker against the separation benchmark |
| Pose against OSM | Silhouette IoU grid search | OrienterNet (CVPR 2023), OSMLoc (2024/25), coarse-to-fine semantic OSM re-localization (2026). All split panoramas into perspective views | Ground-line range constraint first (deterministic); learned localization on GPU second |
| Depth | Optional sparse SfM | Panoramic metric depth: Depth Any Panoramas (CVPR 2026), DA² (ICLR 2026), DA360 | A dense depth step inside a mask marks a building behind another one (the main cause of high mask tops here) and checks the OSM z-buffer |
| Attributes (use, material, age, GEM) | Zero-shot Qwen3-VL with abstention | Supervised classifiers on street view reach about 83 to 88 % for the structural system and 78 % for storeys in one city. OpenFACADES fine-tunes VLMs on 1.2 M images | Keep the VLM optional; train a classifier once reviewed labels exist |

### Related open-source tools

| Tool | What it does | What this project takes from it |
|---|---|---|
| [OpenFACADES](https://github.com/seshing/OpenFACADES) (ISPRS 2025) | Mapillary + OSM isovists to pick views, facade reprojection, fine-tuned VLMs for type, floors, age, material | Already followed: isovist building index, AOV limits, crops. Its 31k labeled images could fine-tune a classifier |
| [Facade2Floorcount](https://github.com/Dobberzoon/Facade2Floorcount) (TU Delft 2023) | Rectify, detect windows and doors (Mask R-CNN), count floors from kernel-density maxima of their heights | The kernel-density row finder and the door anchor for the ground storey (`opening_rows`, `window_detections`) |
| [citydb-buildingstoreys-ai](https://github.com/hcu-cml/citydb-buildingstoreys-ai) (ISPRS 2026) | Windows from a COCO-pretrained detector on Mapillary facades, storeys written to CityGML | Confirms that an off-the-shelf detector is enough for rows; storeys exported to a city model |
| [BRAILS](https://pypi.org/project/BRAILS/) (NHERI SimCenter) | Floors, roof type, occupancy, soft storey from street and satellite images for natural-hazard inventories | The soft-storey attribute and the inventory export format; floor detector as an alternative baseline |
| [building_height](https://github.com/bobleegogogo/building_height) (Heidelberg 2023) | Height from OSM morphometrics plus Mapillary pseudo-labels | Morphometric priors (footprint area, neighbors) for buildings no clean view shows |
| [ZenSVI](https://pypi.org/project/zensvi/) | Street-view download, segmentation, depth, metadata analysis | Nothing new for this pipeline; useful for other providers (Amsterdam, KartaView) |
| [GlobalBuildingAtlas](https://github.com/zhu-xlab/GlobalBuildingAtlas) (ESSD 2025) | Global building heights from satellite imagery, 3 m grid, RMSE 1.5 to 8.9 m | An open, global height per footprint to cross-check the image measurement, available where no cadastre exists |

## 4. The geometric provider

![Ground-line height](assets/viewer/ground-line-height.svg)

`city-analyser-attributes <dataset> --provider geometry` writes `attributes-image-geometry.json` for every analyzed building. It needs no model and no network beyond the cached OSM cells.

**Per column.** A facade column whose roof line comes from a visual instance (elsewhere the mask top is the projected OSM height, not a measurement) gives the elevation `t` of its top and the depression `b` of its base, both measured from the true horizon after leveling. On flat ground the wall is at `d = h_c / tan b`, so

```text
H = h_c · (1 + tan t / tan b)
```

This needs no GPS distance. The first version used `H = h_c + d_osm · tan t`, which turns every meter of pose error into `tan t` meters of height error. On a handheld Madrid capture whose GPS put the wall at 21 m instead of 8 m, a five-storey building came out 42 m tall.

**Camera height.** `h_c` is estimated once per panorama as the median of `d_osm · tan b` over all buildings' columns, clipped to 1.2 to 3 m. Pose errors in different directions largely cancel in that median.

**Per view and per building.** A view reports the median of its columns. The error is the column scatter combined with 15 % of the height (35 % when the camera height falls back to 1.7 m), since `H` scales with `h_c`. Views are fused by an inverse-variance weighted median. The building abstains when no view qualifies, or when the views disagree by more than 30 %.

**Storey height.** The longest visible wall of the building is resampled into a metric orthophoto (0.1 m per sample, meters along the wall by meters up), keeping only the building's own mask pixels. The mean absolute vertical gradient per row is a profile in which window heads, sills and slab bands repeat once per storey. Its autocorrelation, normalized by overlap, is searched between 2.6 and 4.6 m. A peak at the edge of the range, or one below 0.25, is rejected.

**Storeys.** One 4.0 m ground storey, then upper storeys of 3.2 m under the roof line minus a 1.0 m parapet.

**Pose check.** Each view records `pose_distance_ratio = d_osm / d_ground`. A value far from 1 flags a pose or footprint problem that no mask metric sees.

### Measured accuracy

Scored against cadastral storeys above ground (evaluation only; the cadastre is never an input) for the buildings measured in `valencia-centro`, `madrid-centro` and `valencia-ciutat-vella` (analysis v33, 2048 px Mapillary panoramas):

| Estimator | Coverage | Exact | Within 1 storey | MAE (storeys) | Bias |
|---|---|---|---|---|---|
| OSM distance, `h_c + d_osm tan t` | 84/84 | 0.06 | 0.29 | 3.14 | +0.14 |
| Ground line, `h_c` = 1.7 m fixed | 84/84 | 0.08 | 0.38 | 2.38 | -1.95 |
| Ground line, `h_c` per panorama | 84/84 | 0.14 | 0.39 | 2.20 | -1.20 |
| **Provider (ground line, per panorama, abstains on disagreement)** | **45/84** | **0.18** | **0.31** | **2.24** | **-1.18** |
| VLM (Qwen3-VL answers already stored) | 17/84 | 0.18 | 0.65 | 1.29 | -0.94 |

Storey periods were found for 21 buildings, with a median of 3.31 m.

**Reading.** Deterministic geometry is auditable and free to run (about 2 to 3 s per panorama on CPU, image decoding included), but on this data it is not yet accurate enough for storeys. The main error sources, seen panorama by panorama: masks that include a taller building behind the facade (high tops), bases hidden by people and cars or masks that stop above the street (both bias `b`), roof lines cut by trees, and storey heights that vary from 2.8 m to over 4 m in historic centers. That is why the card ranks the measurement below a model answer. The sample is small (84 buildings, 17 with a model answer), so differences of a few points are noise.

### Window rows (`--windows`)

Grounding DINO (prompt "window. door.") runs on the metric orthophoto of each view (0.05 m per sample, full-resolution panorama). Openings are filtered by size, doors below 1 m anchor the ground storey, and rows are counted with kernel-density maxima (Facade2Floorcount) or by gap clustering. Scored on `madrid-centro` and `madrid-salesas` (120 buildings with cadastral storeys; VLM answers from the `-demo` datasets):

| Estimator | Coverage | Exact | Within 1 storey | MAE | Bias |
|---|---|---|---|---|---|
| Ground-line height | 72/120 | 0.15 | 0.29 | 2.92 | -2.08 |
| Window rows, KDE | 65/120 | 0.08 | 0.29 | 2.91 | -2.88 |
| Window rows, gaps | 63/120 | 0.06 | 0.33 | 2.67 | -2.63 |
| Window rows, else height | 93/120 | 0.09 | 0.26 | 3.09 | -2.66 |
| VLM | 98/120 | 0.29 | 0.77 | 1.13 | -0.91 |

On the 61 buildings with both, KDE rows reach 0.31 within one storey and the VLM 0.79. Every estimator undercounts more as buildings get taller (KDE: -1.8 storeys at 6, -3.4 at 8, -5.3 at 10). The VLM also drifts, but only to -1.3 at 9, which points to setback attics the cadastre counts but the street hides. The geometric estimators lose the upper storeys: in narrow streets they sit at steep elevations, so they are foreshortened in the panorama and only a few pixels tall, and both the mask top and the detector miss them. Detection cost about 90 s per panorama on CPU (158 panoramas in 2 h 37 min). Window rows therefore stay opt-in, and the card ranking does not change.

### Upper storeys: orthophoto top, strips and a support gate

Looking at the failures showed that the orthophoto stopped at the measured height plus 2 m. A height measured low (the median bias is two storeys) therefore cut the upper storeys off before the detector saw them. Three changes followed:

1. **Orthophoto top from the view** (`orthophoto_top`): as high as the panorama shows the wall (72 degrees at its median distance, at most 45 m), never below the measured height plus 2 m. Rows of sky more than 7 m above the building's mask are dropped before detection.
2. **Strips** (`strip_detections`): the detector runs on 9 m strips overlapping by 4 m, more than the tallest opening, so each strip is enlarged about 3 times by the detector's resize. A box cut by an inner strip edge is dropped, because the neighboring strip holds it whole, and duplicates are removed by NMS at IoU 0.5.
3. **Rows** (`window_storeys`): rows count from the longest run without a gap of 2.5 storeys, so windows of a taller building behind do not add storeys. A view abstains unless at least 3 rows hold 2 or more windows each. Rows of single boxes mean a skewed wall (pose error) or clutter.

Scored on every fourth `madrid-salesas` panorama (40 panoramas, 57 buildings with cadastral storeys). The previous run is restricted to the same views, and both are gated:

| Estimator | Coverage | Exact | Within 1 storey | MAE | Bias |
|---|---|---|---|---|---|
| Ground-line height | 34/57 | 0.18 | 0.32 | 2.97 | -2.26 |
| Window rows, previous orthophoto | 15/57 | 0.13 | 0.47 | 2.00 | -2.00 |
| **Window rows, view top and strips** | **17/57** | **0.24** | **0.65** | **1.35** | **-1.24** |
| VLM on the same 17 buildings | 17/17 | | 0.88 | | |

Without the gate the new rows reach 0.45 within one storey on 29 buildings. On a facade the orthophoto rectifies well, every window is detected and the rows are right. In the example inspected, 6 storeys are visible up to the cornice where the cadastre records 8, because the cadastre also counts setback attics and mezzanines that the street does not show. That accounts for part of the remaining bias, and the VLM shares it (-0.9). The failures that remain are walls skewed by a pose error, trees, and corner buildings.

The cost is the obstacle: 829 detector calls took 5.5 h on CPU (about 24 s per strip, 8 min per panorama). Window rows stay opt-in (`--windows`) and the card still ranks the VLM above geometry. Before using it on a whole neighborhood, it should run on one view per building (the closest and most frontal), stop above the last row found, and use a GPU.

### Ground term in the pose search (`POSE_GROUND_WEIGHT`)

The pose search can penalize poses under which the ground line disagrees with the OSM distances: `score = IoU - w * spread`, where `spread` is the median absolute deviation of `log(d_osm * tan b)` over the facade columns. That quantity is the camera height implied by each column, so it is constant under a correct pose. Measured with `w = 0.3` and compared with `w = 0` (the default):

| Check | `w = 0` | `w = 0.3` |
|---|---|---|
| Building separation benchmark, 8 panoramas, F | 0.775 | 0.783 |
| Accepted refined poses on that benchmark | 11 | 14 |
| Madrid heights, within 1 storey (about 120 buildings) | 0.29 | 0.31 |
| Madrid heights, MAE | 2.92 | 2.88 |
| Median `abs(log(d_osm / d_ground))` (about 375 views) | 0.193 | 0.183 |

Every check moves the same way, but each by less than its noise. The default stays at 0, so published analyses do not change, until a larger benchmark confirms the gain. Re-association takes about 7 s per panorama with cached model stages.

### Depth cut (`depth=`)

Depth Anything V2 Small on a pitched-up perspective tile of each building, with the mask cut where disparity drops below the vertical-wall model `a cos e + b`. On the same 120 Madrid buildings it lowered 42 of 371 views (11 %), usually by 0.3 to 1 m, and left the scores where they were: 0.30 within one storey and MAE 2.93, against 0.29 and 2.92 without it. It runs at about 7 s per panorama on CPU. In Madrid heights are already too low, so a cut that can only lower them cannot help. It targets the high tops seen in Valencia, where masks reach a taller building behind, and stays off by default.

**What would move it, in order of expected gain per effort:**

1. **Cheaper window rows.** One view per building and early stopping above the last row; then a fine-tuned window detector (Facade-WHU, CMP) instead of the open-vocabulary one.
2. **A depth discontinuity test.** A panoramic depth model (DA², Depth Any Panoramas) cuts the mask where depth jumps, which removes the buildings behind.
3. **A robust base.** Take the base from the facade's projected ground line when the mask base is occluded (the ratio test above tells when).
4. **Full-resolution panoramas** for the orthophotos.

Promote the provider above the VLM only when the experiment runner shows it ahead on reviewed labels.

## Sources

- [CBHE: Corner-based Building Height Estimation for Complex Street Scene Images](https://arxiv.org/abs/1904.11128v1) · [Statistics Canada BHEDC](https://www150.statcan.gc.ca/n1/pub/18-001-x/18-001-x2020002-eng.htm) · [Scalable Building Height Estimation from Street Scene Images](https://research.google/pubs/scalable-building-height-estimation-from-street-scene-images/)
- [Building height from Baidu panoramas and footprints (IJGI 2025)](https://www.mdpi.com/2220-9964/14/8/297) · [Semi-supervised height from street view and OSM](https://arxiv.org/pdf/2307.02574)
- [Floor count from street view with facade parsing (TU Delft)](https://repository.tudelft.nl/record/uuid:857658d4-9134-4935-9c28-fef907d9ace1) · [Floor number from crowdsourced street-level images](https://arxiv.org/abs/2505.18021) · [Storey estimation for 3D city models (ISPRS Annals 2026)](https://isprs-annals.copernicus.org/articles/XI-4-2026/3/2026/isprs-annals-XI-4-2026-3-2026.pdf) · [GATA2Floor](https://arxiv.org/pdf/2605.11863)
- [BFA-YOLO facade attachments](https://www.arxiv.org/pdf/2409.04025) · [Structurally informed facade parsing (2026)](https://arxiv.org/pdf/2604.09260)
- [OrienterNet](https://arxiv.org/abs/2304.02009) · [OSMLoc](https://arxiv.org/abs/2411.08665v1) · [Coarse-to-fine re-localization in OSM (2026)](https://arxiv.org/abs/2603.01613)
- [SAM 3](https://arxiv.org/abs/2511.16719v1) · [SAM 3 license summary](https://roboflow.com/model-licenses/segment-anything-3)
- [Depth Any Panoramas](https://arxiv.org/abs/2512.16913) · [DA²](https://iclr.cc/virtual/2026/poster/10011682) · [Depth Anything in 360°](https://arxiv.org/abs/2512.22819v1)
