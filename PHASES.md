# Evidence plan: handover

Written on 24 December 2026 for whoever continues this work, person or AI, without access to the earlier conversations.

**Goal.** Extend 360 City Analyser so that it (1) reads 360 panoramas from Mapillary and Panoramax, (2) measures building heights and storeys better, and (3) produces calibrated evidence of the structural system (GEM Building Taxonomy v3) that a global model can reuse.

The phases here are numbered 0 to 5. They are **not** the phases of [ROADMAP.md](ROADMAP.md), which has its own numbering. The roadmap's invariants apply to both.

## Where things stand

| Phase | State | Branch |
|---|---|---|
| 0. Global enrichment draft | Done; not merged into `main` | `phase-0-global-enrichment` |
| 1. Mapillary and Panoramax | Code done. **Missing: the comparison table from a GPU run** | `phase-1-image-sources`, built on phase 0 |
| 2. Pose and heights | Not started | |
| 3. Labels and calibration | Not started | |
| 4. Visual classifier | Not started; needs phase 3 closed | |
| 5. Output for global models | Not started | |

**Next step:** close phase 1 (below). Phase 2 starts only when the owner says so.

## Working rules

Set by the owner of the repository:

- One branch and one pull request per phase. **Stop at the end of each phase and show results.**
- **Do not commit or push.** The owner does it: hand over the exact commands, the commit message and the pull request text.
- Everything in the repository and in pull requests is in English. Talk to the owner in Spanish.
- **Do not run GPU work on the owner's machine.** Prepare a notebook in `notebooks/` that opens from GitHub in Colab with a badge.
- Respect the invariants of ROADMAP.md. If a phase conflicts with one, ask first.
- Abstain rather than guess, and store where each value comes from.
- Reference data (cadastre, BDNB, labels) never feeds a prediction. The one exception is calibration labels, always from zones other than the evaluated ones.
- Always separate synthetic results from real ones. Never invent a figure.
- No new dependency without justifying its license.
- `make lint` and `make test` must pass. When the viewer or the docs change, also run `make e2e` and `make docs-build`.
- Tokens live in `.env`, which git ignores. Never in code, logs or notebooks.

## Decisions already taken

| Decision | Consequence |
|---|---|
| The position computed by the platform is the reference | The original GPS stays beside it in the manifest; nothing rewrites either |
| Research use only, for now | Non-commercial data (GEM, GlobalBuildingAtlas) is allowed, but anything derived from it stays in separate files |
| The vision-language model (VLM) keeps its regional guidance in normal use | It is asked again **without** that guidance only when its answers are combined with GEM; otherwise the region counts twice |
| Butte-aux-Cailles (Paris) is the zone for comparing sources | No Panoramax photos were found in Madrid Salesas, and only one, not a 360, in Ciutat Vella (Valencia) |
| The docs demo names no model and carries no label for its answers | Users may run any model. See [docs/demo-review.md](docs/demo-review.md) |

Read first: ROADMAP.md, ARCHITECTURE.md, [docs/global-enrichment.md](docs/global-enrichment.md), [docs/image-sources.md](docs/image-sources.md), [docs/scaling-and-attributes.md](docs/scaling-and-attributes.md) and [docs/deterministic-attributes.md](docs/deterministic-attributes.md).

## Phase 0. Global enrichment draft (done)

Adds drive-wide pose correction, the GEM regional prior, calibration of the VLM's answers and the evidence export, all as a draft. Details, tables and limits: docs/global-enrichment.md.

What the next phases need to know:

- **Drive-wide pose has not been shown to help on real data.** It corrected 1 of 41 windows on four real drives, and none in the control that moves the drive 75 m away. It stays disabled by default.
- Most windows abstain because OSM records no height for most buildings there (100 of 442 have one in the longest Salesas drive). Phase 2 exists largely to fix this.
- Corrections are stored in `sequence-pose.json`. Only the association reads them; the manifest is never written.
- The structure part has only run on simulated answers.
- Material and system are multiplied as if they were independent, which overstates confidence. Phase 3 measures by how much.

## Phase 1. Mapillary and Panoramax (needs its last table)

Done: one interface for both sources (`image_sources.py`, `panoramax.py`), duplicates removed across platforms, provenance and license per image, and angle conventions checked on real photos. Findings are in docs/image-sources.md.

**Done when:** one zone is analyzed with each source, the viewer shows both headings correctly, and a table compares resolution, pose fit and storeys. Only pose fit and storeys are missing.

To close it:

1. The owner runs [`notebooks/colab_image_sources.ipynb`](https://colab.research.google.com/github/JSempereH/360_city_analyser/blob/phase-1-image-sources/notebooks/colab_image_sources.ipynb) in Colab with a T4 GPU and the secret `MAPILLARY_ACCESS_TOKEN`. **The notebook has never been executed**, so expect to fix something.
2. It writes `city-analyser/image-sources.md` to the owner's Drive. Copy the table into docs/image-sources.md and remove the sentence there that says it is pending.
3. State what it shows and what it does not: it is one drive and one camera.

If the federated Panoramax catalog fails, as it did during this phase (HTTP 500), use `--panoramax-url https://panoramax.openstreetmap.fr/api`.

## Phase 2. Pose and heights

**Do:**

- Write a command that downloads the GlobalBuildingAtlas heights of a zone, joins them to the OSM footprints with `satellite_heights.py` (no command uses it yet) and writes the JSON that `city-analyser-sequence-pose --heights` accepts: `{osm id: meters}`.
- Use terrain elevation on sloped streets. Today the ground is assumed flat.
- Compare three configurations on `madrid-salesas` and on Valencia: current pose, drive-wide pose, and both. Separate Mapillary from Panoramax where both have data.
- Measure storeys against the cadastre and, if control points exist, the position error in meters.

**Done when:** there is a before/after table. If real data shows no improvement, leave the drive-wide pose disabled and say so.

**Watch out for:**

- Storeys are a weak measure of pose, because the height formula barely depends on GPS. Also report the agreement between the two halves of the azimuths, the 75 m control and the OSM assignment. The 75 m control has no script in the repository; docs/global-enrichment.md describes it.
- GlobalBuildingAtlas gives heights only. Its polygons must not become footprints: OSM is the only footprint source. It merges attached buildings, hence the join by overlap area.
- Its heights are CC BY-NC 4.0, so keep what derives from them apart and record the source of each height.
- The cadastre often counts more storeys than the street shows (set-back attics, turrets). It is a reference for scoring, never an input.
- The Valencia dataset is not in the working copy. The header of `experiments/valencia-pilot.toml` has the commands to rebuild `valencia-ciutat-vella`; its analysis needs a GPU, so it belongs in Colab.

**Needed from the owner:** control points or a surveyed track, if any exist.

## Phase 3. Labels and calibration

**Do:**

- Prepare the labeling of about 300 buildings in two or more zones, by two engineers working blind, with a "cannot tell" option, and report their agreement (kappa).
- Compare four predictors: majority class, GEM regional statistics, VLM alone, and GEM with the calibrated VLM. Use log loss, macro F1, expected calibration error (ECE) and coverage, with whole zones held out.
- Measure how much treating material and system as independent inflates confidence. Correct it if there are enough labels.

**Done when:** the report says whether the VLM adds anything to GEM. If it does not, its evidence is not published.

**Watch out for:**

- Ask the VLM without regional guidance here (`regional_guidance = false` in an experiment file). `city-analyser-enrich` refuses answers that had it, and lists its other conditions in docs/global-enrichment.md.
- Calibration labels must be at least 150 m from every building described and cover at least two zones.
- 300 buildings in two zones is a pilot; four or more zones are recommended. It will not settle rare classes.
- Kappa measures agreement, not truth: two engineers can be wrong in the same way about a rendered facade. Try to get a subset with drawings or inspections.
- BDNB cannot calibrate the structural system: it only reports it when the walls are load-bearing.
- The demo's saved answers are not labels. No structural engineer has reviewed them.

**Needed from the owner:** two engineers, the choice of zones, and structural documents if available.

## Phase 4. Visual classifier (only once phase 3 is closed)

**Do:** train a multi-view classifier (SigLIP 2 or DINOv3) with abstention and calibration, and compare it with the VLM in an unseen city.

**Done when:** there are results in a city that was not used for training.

**Watch out for:** the 300 labels of phase 3 are not enough to train it; thousands are needed. Check the license of the weights before choosing a backbone, and follow the model adoption rule in ROADMAP.md.

**Needed from the owner:** GPU time and a source of labels.

## Phase 5. Output for global models

**Do:**

- Stabilize `structure-evidence.geojson`: versioned schema, validator, GeoParquet, and OSM, Overture and GlobalBuildingAtlas identifiers.
- Publish the likelihood without the prior, so that nobody counts the prior twice.
- Weight by coverage when correcting regional shares: photographed streets are not a random sample.
- Split files by license: GEM is CC BY-NC-SA, OSM is ODbL, and images carry the license of their source.

**Done when:** two cities export with the same schema and can be merged.

**Watch out for:** Overture and GlobalBuildingAtlas contribute identifiers, not footprints.

**Needed from the owner:** the license for publication and the two cities.

## Open outside the phases

- The other answers in `demo/madrid-salesas-demo.curation.json`, and the Valencia and Madrid centro demos, have not had the second review described in docs/demo-review.md. In Madrid Salesas, the storeys are often below the cadastre's; the other two were not compared.

## Keeping this file current

At the end of each phase, update the state table, record new decisions, and link the results instead of copying them here.
