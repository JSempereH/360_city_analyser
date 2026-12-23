# Enriching global building models (December 2026)

A survey helps a global model in two ways: it says something about the buildings it saw, and it corrects the regional mix of structures for the ones it did not. Both need the model's answers calibrated first.

**Status: draft.** Nothing here has improved a result on real data yet. The structure part has only been run on simulated answers. The pose part has been run on real drives, where it mostly abstains (below).

## Regional prior and calibrated evidence

```bash
git clone https://github.com/gem/global_exposure_model
uv run city-analyser-enrich my-city --gem global_exposure_model/World/summaries/Exposure_Summary_Adm1_Taxonomy.csv \
  --iso3 ESP --region ES-MD --settlement BIG_CITY --provider vlm_<model> --calibration labeled-city:evaluation_set:PRT
```

| Output | What it is |
|---|---|
| `attributes-gem-regional-prior.json` | GEM shares for the building's region, settlement, storeys and use (`prior_share`) |
| `attributes-gem-prior-calibrated.json` | Prior times calibrated evidence (`probability`); removed when a later run cannot support it |
| `exports/structure-evidence.geojson` | Likelihood per structure and building, without the prior, for other models to combine. Only structures with at least 10 labels per material and per system |
| `exports/structure-update.json` | Regional shares before and after, per use and storey band, and why the answers were not used if they were not |

The viewer card and the merged export ignore both attribute files: they say what is common around a building, not what was observed on it. `city-analyser-export --openquake --provider gem-regional-prior` uses them explicitly, with their joint shares.

The model's answers are used only when all of this holds:

| Check | Reason reported otherwise |
|---|---|
| There are labels at least 150 m from every building described | `no_labels` |
| The prompt had no regional construction history. That text is a regional prior; multiplying by GEM's would count the region twice | `regional_guidance_in_prompt`, or `regional_guidance_unknown` for answers made before this was recorded |
| Labels and answers come from the same prompt version | `different_prompts` |
| The labels cover at least two zones more than 150 m apart | `labels_in_one_zone` |
| In the zone left out, the log loss drops below the prior's: 100 labels or more, and a 95 % bootstrap interval over blocks of about 200 m above zero | `not_shown_to_beat_the_prior` |

`city-analyser-survey` always adds the regional history where it knows the region (Spain today), so its current answers there are refused. The prompt also names the country and the coordinates, from which a model can draw a prior of its own. The confusion matrix absorbs that only where labels and answers come from similar places.

**Independence.** Material and system answers are multiplied as if independent given the true structure. A model that derives one from the other gives one piece of evidence that is counted twice, and the result is overconfident by an amount not measured yet.

## Drive-wide pose (experimental, off by default)

```bash
uv run city-analyser-sequence-pose my-city             # writes sequence-pose.json, disabled
uv run city-analyser-sequence-pose my-city --enable    # --disable goes back
uv run city-analyser-analyze my-city                   # associates again only the panoramas that moved
```

Consecutive panoramas share one correction, solved from the roof lines they saw. The manifest is never written: the map and navigation keep the platform's position, and only the association reads the file. Buildings without a recorded height (OSM `height` or `building:levels`, or `--heights`) are left out rather than given a default.

### Real drives

No surveyed track exists for these datasets, so **the position error in meters is unknown**. The control moves the whole drive 75 m away: an accepted window there is a false one. "First draft" is the version this work started from, which gave buildings without a height 32 m.

| Drive (Mapillary, OSM heights) | Buildings with a height | First draft: accepted | First draft: accepted 75 m away | Now: accepted | Now: accepted 75 m away |
|---|---|---|---|---|---|
| `madrid-salesas`, 134 panoramas | 100 of 442 | 11 of 22 | 4 of 22 | 1 of 22 | 0 of 22 |
| `madrid-salesas`, 24 panoramas | 5 of 158 | 3 of 4 | 4 of 4 | 0 of 4 | 0 of 4 |
| `valencia-ciutat-vella`, 51 panoramas | 320 of 676 | not finished in 280 s | not finished in 280 s | 0 of 8 | 0 of 8 |
| `valencia-ciutat-vella`, 34 panoramas | 212 of 508 | 6 of 6 | 3 of 6 | 0 of 7 | 0 of 7 |

Most windows abstain because OSM records no height for most buildings there. The corrections are too few to say whether they help, and the feature stays disabled.

### Synthetic streets

`MAX_COST_DEG` was set on six synthetic drives (seeds 11 to 16, not the ones in the tests): with every other check on, 61 windows moved closer to the truth, 12 moved away and 47 were accepted on wrong streets. At 4.5 degrees, 41, 4 and 0 remain. With it, on seeds 0 to 5, between 18 and 43 % of the panoramas are corrected, and their median error falls from 2.2-5.0 m to 0.9-1.9 m. The synthetic walls carry a height error of 5 m; real scenes have trees, balconies and setbacks that these do not.

### Known limits

- One height per building and flat ground.
- Buildings beyond 60 m are not expected, although the image may show them.
- The 1.7 m camera height of the analysis is used for every rig.

## Licenses

| Source | License | Where it ends up |
|---|---|---|
| GEM Global Exposure Model | CC BY-NC-SA 4.0 | Both `attributes-gem-*` files, `structure-update.json`, and an OpenQuake export made from them |
| GlobalBuildingAtlas heights and LoD1 | CC BY-NC 4.0 | Nothing yet |
| OpenStreetMap | ODbL 1.0 | Identifiers and positions everywhere |

`structure-evidence.geojson` holds no GEM value.
