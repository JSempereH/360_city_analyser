# Experiments and references

An experiment scores one or more runs against reference data. A comparison
([Neighbourhood comparison](campaign.md)) puts all the sources side by side without choosing a winner.

```bash
uv run city-analyser-groundtruth summary <dataset>            # what each reference covers
uv run city-analyser-experiment run experiments/<name>.toml
```

| Reference | Attributes | Where |
|---|---|---|
| `catastro` | storeys (the maximum), year, use | Spain, without Navarre and the Basque Country |
| `bdnb` | wall material and structure, storeys, year, use | France |
| `helsinki` | storeys, year, use, facade material | Helsinki |
| `evaluation_set` | everything an engineer labeled in blind mode | any |
| `osm_tags` | storeys, height (only the `height` tag), year, use, facade material | any |

Numeric answers count as right within 1 storey, 3 m of height or 10 years.

References never reach a predictor. Two references are never mixed in one score, and OSM tags in Spain may come from the
cadastre, so agreeing with both is not two confirmations.

A building whose only reference value is a height is not sent to the models: only a `geometry` run answers it.

Settings of a run, besides the model:

| Setting | Default | Effect |
|---|---|---|
| `kind` | | `prior` (OSM tags), `geometry` (measured on the photos), `vlm` or `saved` (answers already in the dataset) |
| `protocol` | `notes` | `choices` or `floors_choice` ask closed questions, with a margin |
| `crop` | `square` | `tall` shows from the street to the roof |
| `regional_guidance`, `capture_context` | `true` | `false` removes the regional advice, or the place and date, from the `notes` prompt |
| `control` | | `donor` or `blank` replace the photo |
| `hide_osm_heights` | `false` | A `geometry` run refuses an analysis that saw the OSM heights |
| `seed` | `0` | Order of the letters, and which building is lent |

The [user guide](guide.md) explains the experiment file, and the [comparison](campaign.md) the definitions and
the limits of each source.
