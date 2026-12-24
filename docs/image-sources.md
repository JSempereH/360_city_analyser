# Image sources

Panoramas come from [Mapillary](https://www.mapillary.com) or [Panoramax](https://panoramax.fr). Both go through one interface (`image_sources.py`), and everything after the download works the same on either.

```bash
uv run city-analyser-download --source mapillary --bbox=2.349,48.8255,2.354,48.8285 --output data/paris-mapillary
uv run city-analyser-download --source panoramax --bbox=2.349,48.8255,2.354,48.8285 --output data/paris-panoramax
uv run city-analyser-download --source mapillary,panoramax --bbox=2.349,48.8255,2.354,48.8285 --output data/paris-both
```

In the viewer, **Find panoramas** has the same choice.

| | Mapillary | Panoramax |
| --- | --- | --- |
| Token | `MAPILLARY_ACCESS_TOKEN`, in `.env` | none |
| Position used | computed by the platform; the original GPS where there is none | the original GPS: Panoramax does not correct it |
| Heading | computed by the platform | the one written in the photo, or the direction of travel when it has none |
| Tilt | from the platform's 3D reconstruction | pitch and roll recorded by the camera |
| License | CC BY-SA 4.0 | chosen by the author, given per photo |
| Sizes | 256, 1024, 2048, original | 2048, original |

## What a record keeps

Beside what it always held, each image in `manifest.json` records:

- `source`, `instance` and `source_image_id`; `license`, `creator` and `source_page`. `ATTRIBUTION.md`, the exports, the crops and the dataset report credit every platform and license present.
- `position_source`: `platform_computed` or `original_gps`. `geometry` is always the uploaded GPS and `selected_geometry` the position used. Panoramax adds `horizontal_accuracy_m`.
- `heading_source`: `recorded`, `platform_computed`, `platform_estimated` or `estimated_from_sequence`.
- `original_width` and `original_height`: the download warns when the file is smaller than the photo.

Datasets downloaded earlier are not changed; a record without `source` is Mapillary's.

## Rules

- **Only full panoramas.** A Panoramax photo needs a 360 degree field of view and a 2:1 shape.
- **No invented headings.** A panorama without one is kept, not analyzed, and counted in a warning. `--estimate-headings` gives it the direction of travel, marked as an estimate. Panoramax instances already make that same guess without saying so: a heading that the photo's EXIF does not back is marked `platform_estimated`, and the viewer shows "(estimated)".
- **A pitch and roll of exactly zero is unknown, not level.** Cameras write it when they measured nothing; two of the seven such photos we measured lean 16 and 18 degrees.
- **One copy of a photo on two platforms.** Clocks cannot be trusted for this: one drive in Paris is on both, under different authors, with times 7273 s apart. Photos are paired by their uploaded GPS (within 0.3 m) when at least three of a drive agree on one time offset. In that area it found all 389 repeated photos.
- **No silent cuts.** The Panoramax search stops at 10,000 results without a next page, so a full answer splits the area.
- **Blurring stays.** Images are stored as downloaded.

The federated catalog (`api.panoramax.xyz`) was down for part of the day this was written. `--panoramax-url https://panoramax.openstreetmap.fr/api` or `https://panoramax.ign.fr/api` asks one instance; it covers only that instance.

## Checked on real photos

`uv run python -m evaluation.panorama_angles <dataset>` measures tilt from vertical building edges and heading from the motion between consecutive photos, using no metadata but the GPS. Use it when a new instance or camera appears.

**Tilt signs.** Median angle between recorded and measured up, on 80 Panoramax photos from several contributors in Paris:

| Pitch and roll as recorded | Roll reversed | Pitch reversed | Both reversed | Tilt ignored |
| --- | --- | --- | --- | --- |
| **3.1 deg** | 7.6 | 16.0 | 18.6 | 10.9 |

The same measurement on 18 Mapillary photos of Madrid, whose convention was already known, gives 4.8 deg (10.1 if ignored), so a few degrees are the method's own noise.

**Heading.** `view:azimuth` is the heading of the image center, clockwise from north, on both platforms: in one Panoramax drive filmed with the camera about 90 degrees from the direction of travel, it follows the camera and not the travel. Its accuracy differs. On 19 measurable pairs of the drive below, for the same photos:

| | Mapillary (computed) | Panoramax (from the EXIF) |
| --- | --- | --- |
| Median error | **1.8 deg** | 6.7 deg |
| 90th percentile | 2.8 deg | 11.0 deg |
| Median with sign | +0.8 deg | -6.7 deg |

Most of the Panoramax error has one sign. In this drive the EXIF heading equals the direction of travel to within a degree or so, and the camera was mounted a few degrees off it. So `recorded` means "written in the photo", not "measured by a compass". This is one drive and one camera; the pose search during the analysis can correct a heading like this one when the facades are clear.

## The same photos on both platforms

A drive of 6 June 2023 in Butte-aux-Cailles, Paris, is on both platforms, so the comparison is on identical pictures (140 pairs):

| | Mapillary | Panoramax |
| --- | --- | --- |
| Width | 5760 px (original) | 5760 px (original) |
| Median file | 2.4 MB | 3.0 MB |
| Heading | computed by the platform | from the EXIF |
| Position | computed by the platform | original GPS |

| Difference between platforms, same photo | Median | 90th percentile |
| --- | --- | --- |
| Position used | 1.0 m | 2.0 m |
| Heading used | 6.1 deg | 11.2 deg |
| Camera tilt | 2.6 deg | 3.6 deg |

The resolution is the same; Mapillary compresses more.

Pose fit and storeys need both datasets analyzed on a GPU. [`notebooks/colab_image_sources.ipynb`](https://github.com/JSempereH/360_city_analyser/blob/main/notebooks/colab_image_sources.ipynb) does it and writes the full table:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JSempereH/360_city_analyser/blob/main/notebooks/colab_image_sources.ipynb)

Until that has run, nothing here says which source gives better storeys.
