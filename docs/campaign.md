# Neighbourhood comparison

`city-analyser-compare` puts next to each other what every source says about each building: OSM tags, the official
register, the images (vision-language models and the geometric measurement) and blind labels. It reads files only: no
network, no model, and nothing it writes feeds a prediction.

```bash
uv run city-analyser-groundtruth helsinki <dataset>   # Helsinki; use "catastro" in Spain
uv run city-analyser-compare <dataset>
```

To choose an area, run the models and score them in one go, see [Running a campaign](neighborhood-campaign.md).

The dataset must be analyzed first, and the command must run with the same `BUILDING_ANALYSIS_*` settings. It writes to
`data/<dataset>/exports/`:

| File | Content |
|---|---|
| `comparison.csv` | One row per building, attribute and pair of sources |
| `comparison.parquet` | The same with the footprint, when `pyarrow` is installed |
| `comparison.geojson` | One feature per building with every value and the mismatches between independent sources |
| `comparison-summary.json` | Sample sizes, agreement per pair, settings, code revision and hashes of the inputs |

`difference` is always the first source minus the second, with the estimate first and the reference second.

## Status and reason

| Status | Meaning |
|---|---|
| `match`, `close`, `mismatch` | Both sources have a value. Storeys: equal, 1 apart, more. Height: 1.5 m, 3 m. Year: 5, 10. Change them with `--tolerance NAME=MATCH,CLOSE` |
| `missing` | One source has no value |
| `abstained` | One source looked and gave no answer |
| `not_comparable` | The two values are not about the same thing |

| Reason | Meaning |
|---|---|
| `same_lineage` | Equal, but one may be a copy of the other. This is not validation |
| `date_gap` | A known construction year lies between the two dates. Only years are known, so a tie counts as a gap |
| `footprint_mismatch` | The register's footprint does not correspond one to one (intersection over union of at least 0.5) |
| `roof_levels`, `setback_attic` | Another definition of the same record fits better |
| `occluded`, `low_quality_view` | The image value rests on a view that shows under half of the facade, or on no clean view |

`not_comparable` without a reason means one source has no name for the other's class: Helsinki's register cannot say
"plaster".

`independent` is false when the two values share an origin, and empty when one side has no value. In Spain, OSM storeys
and uses are often an import of the cadastre, so they are marked `cadastre?` unless a source tag says otherwise. The
geometric height is marked `osm?`, because the camera pose search uses OSM heights, unless they were hidden from the
analysis (`BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS=1`).

## What each storey count means

| Source | Counts |
|---|---|
| `osm_levels` | `building:levels`, without the roof |
| `osm_levels_plus_roof` | The same plus `roof:levels`, only when that tag exists |
| `cadastre_max` | Spain: the tallest part of the building |
| `cadastre_street` | Spain: the parts on the photographed walls, weighted by length |
| `register_storeys` | Helsinki: storeys wholly or partly above ground that can hold rooms of the main use |

Image estimates are scored first against `cadastre_street` or `register_storeys`. That was fixed before any result was seen.

## How far to trust the Helsinki register

The city's own metadata calls the storeys and dates "partly reliable" and the materials "to be checked", and says that
records of buildings completed **before 1981** may have errors and gaps. Those records carry `before_1981` in
`reference_note` (`year_unknown` without a date), and the summary counts agreement with and without them. The facade code "other" gives no
value, because it names no material.

A record without a warning is still an administrative record, not a measurement. A publication should also check a
sample by eye, with blind labels.

Source: [Buildings in Helsinki](https://hri.fi/data/en_GB/dataset/helsingin-rakennukset), City of Helsinki, CC BY 4.0.

## City blocks

Neighboring buildings look alike and share panoramas, so they are not independent samples. Buildings whose OSM
footprints are at most 3 m apart form one block, named after its lowest OSM id. Report the number of blocks next to the
number of buildings.

## Limits

- The BDNB (France) is not part of this comparison yet. Use `city-analyser-experiment` for it.
- Panoramas are the only input of the estimates, so there is no independent height reference beyond the few OSM `height` tags.
- Each end of a photographed wall may be read up to 0.5 m too long.
- A dataset may hold one official register only.
