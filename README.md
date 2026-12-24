[![360 City Analyser](docs/assets/banner.svg)](https://jsempereh.github.io/360_city_analyser/)

[![CI](https://github.com/JSempereH/360_city_analyser/actions/workflows/ci.yml/badge.svg)](https://github.com/JSempereH/360_city_analyser/actions/workflows/ci.yml)
[![License: EUPL-1.2](https://img.shields.io/badge/license-EUPL--1.2-ffd500?labelColor=0b0b0b)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-ffd500?labelColor=0b0b0b)](pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-web-ffd500?labelColor=0b0b0b)](https://jsempereh.github.io/360_city_analyser/)

Local-first tools to download 360 panoramas from Mapillary and Panoramax, view them, segment visible buildings, and associate facade evidence with OpenStreetMap footprints. A survey assistant then walks the streets and describes each building for seismic exposure models (GEM Taxonomy v3: material, lateral load-resisting system, storeys), reading only the photos it was given and leaving doubtful answers to an engineer.

![The survey assistant walks a street in Madrid, finds a building's facade, reads its views and writes its GEM v3 record](docs/assets/presentation-salesas.gif)

The [full 2-minute autonomous walk](https://jsempereh.github.io/360_city_analyser/#the-survey-assistant-at-work) (four buildings in Madrid's Salesas) is on the documentation site. It is an example of how the tool works with a vision model behind an API; [how its answers were checked](docs/demo-review.md).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JSempereH/360_city_analyser/blob/main/notebooks/colab_quickstart.ipynb)


## Quick start

```bash
uv sync --extra cpu     # or --extra cu126 on an NVIDIA GPU
uv run city-analyser-models
uv run city-analyser-viewer
```

To let an agent walk a downloaded dataset and describe every building (GEM v3 structure, storeys, use) with a vision-language model on a GPU, run `uv run city-analyser-survey <dataset>`, or open the Colab notebook above. The viewer then shows the result when you click a building, and its presentation mode (`?present=1`) replays the survey as an assistant at work; `uv run city-analyser-demo <dataset>` prepares a presentation copy of an analyzed dataset.

With a local model (Ollama, vLLM) or the model in process, the viewer's **Assistant** tab analyzes a building while you watch and answers questions about it, and every value can be corrected by hand. Survey on a GPU (Colab) and bring the results back with `city-analyser-results export/import`.

## Batch pipeline

Every stage is a command that works on a dataset directory, `data/<dataset>/`, and can be stopped and rerun: finished work is skipped, so a crash, a Colab disconnect or a Ctrl+C costs nothing. Run them from the repository root.

```bash
export MAPILLARY_ACCESS_TOKEN='MLY|...'          # or put it in .env

# 1. Download panoramas (one street, or any area tile by tile)
uv run city-analyser-download --center 40.4231,-3.6930 --radius-m 200 --output data/madrid-salesas
uv run city-analyser-download --tiled-bbox=-0.40,39.46,-0.36,39.49 --max-images 500 --output data/valencia-centro

# 2. Segment buildings and associate them with OSM footprints (models run on the GPU if there is one)
uv run city-analyser-analyze madrid-salesas --report analysis-report.json

# 3. Describe every building with a vision-language model (GEM v3), or only the OSM-tag prior with --no-vlm
uv run city-analyser-survey madrid-salesas

# 4. One row per building: GeoJSON, CSV and GeoParquet, with a coverage report
uv run city-analyser-export madrid-salesas --provider merged
```

| Command | What it does | Useful options |
|---|---|---|
| `city-analyser-download` | Mapillary or Panoramax panoramas and a manifest into `data/<dataset>/` | `--source`, `--center` + `--radius-m`, `--bbox`, `--tiled-bbox`, `--max-images`, `--min-spacing-m`, `--captured-after`, `--dry-run` |
| `city-analyser-analyze <dataset>` | Per-panorama analysis into `data/<dataset>/analysis/` | `--limit`, `--force`, `--retry-failed`, `--skip-low-quality`, `--max-views-per-building`, `--perception-only`, `--workers` |
| `city-analyser-survey <dataset>` | Walks the dataset tile by tile and describes each building | `--no-vlm`, `--max-tiles`, `--max-buildings`, `--vlm-backend {transformers,openai}`, `--vlm-model`, `--vlm-url` |
| `city-analyser-export <dataset>` | Per-building table and a printable dataset report under `data/<dataset>/exports/`, and an OpenQuake exposure model | `--provider {osm-tag-prior,vlm_<model>,human-review,merged}`, `--openquake`, `--replacement-cost-per-m2` |
| `city-analyser-progress <dataset>` | Progress page of a running batch (map, ETA, errors) | `--watch SECONDS` |
| `city-analyser-results export/import` | Move results between machines, such as from Colab to your laptop | `--with-images` |

Several areas in a row are a shell loop:

```bash
for area in madrid-salesas valencia-centro; do
  uv run city-analyser-analyze "$area" --skip-low-quality && uv run city-analyser-survey "$area"
done
```

Model choice, device, cache folders and thresholds are environment variables (`BUILDING_ANALYSIS_MODEL`, `BUILDING_ANALYSIS_DEVICE`, ...); see the [user guide](docs/guide.md#analysis). To run the models on another machine, see [remote inference](docs/remote-inference.md).

The same stages can be called from Python; both return a summary dictionary and resume like the commands:

```python
from pathlib import Path
from city_analyser.batch_analysis import analyze_dataset
from city_analyser.survey import run_survey

data, models = Path("data"), Path("models")
analyze_dataset(data, models, "madrid-salesas", skip_low_quality=True)
run_survey(data, models, "madrid-salesas", max_buildings=50)   # no provider_factory: OSM-tag prior only
```

## License

Code under the [European Union Public Licence v. 1.2](LICENSE) (EUPL-1.2). Imagery, OpenStreetMap data and model weights keep their own terms; read [License and privacy](docs/guide.md#license-and-privacy) before redistributing or using anything commercially.
