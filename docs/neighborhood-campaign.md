# Running a neighbourhood campaign

`city-analyser-campaign` measures the buildings of an area from its 360 photos and scores the answers against an
official register. One file holds every setting, and an interrupted campaign goes on where it stopped.

```bash
uv run city-analyser-campaign plan   campaigns/helsinki-jatkasaari.toml    # no photo downloaded, no model loaded
uv run city-analyser-campaign run    campaigns/helsinki-jatkasaari.toml --limit-buildings 20
uv run city-analyser-campaign run    campaigns/helsinki-jatkasaari.toml
uv run city-analyser-campaign status campaigns/helsinki-jatkasaari.toml
uv run city-analyser-campaign report campaigns/helsinki-jatkasaari.toml --test
```

It needs `MAPILLARY_ACCESS_TOKEN`, and a GPU for `run`.
`notebooks/colab_helsinki_campaign.ipynb` runs it on Colab in cells of limited length.

## What each source is for

| Source | Used for | Never used for |
|---|---|---|
| 360 photos | Every estimate | |
| OSM footprints | Which building is which, and where its walls are | Heights and storeys: they are removed before the analysis |
| Official register | Choosing the buildings that can be scored, and scoring them | Any prompt or measurement |

A prompt holds no address, coordinate, date, region, tag or register value. The tests check this on the requests the
model server receives.

## Stages

| Stage | What it does | Repeated when |
|---|---|---|
| plan | Lists the photos, freezes the OSM footprints of `osm_date`, matches the register and chooses the photos | the area, dates, view limits or references change |
| download | The chosen photos only | a photo is missing |
| analysis | Building masks and pose, with OSM heights hidden | the analysis settings or version change |
| references | Matches the register again with the footprints the analysis used | always; it takes seconds |
| models | Crops, geometry and every question | the crop, the model or the question change |
| report | Scores, the comparison table and the viewer's layer | always |

Before and after the analysis, the files of its models are compared with the SHA-256 they were published with. The run
also stops if five or more photos show no outlined building at all. A damaged file can load without an error and find
nothing, and the report would then look like a poor method instead of a broken one.

A photo counts for a building only if it was taken in a later year than the building was finished. Photos that show
several buildings are preferred, so fewer have to be analyzed.

`--stages` and `--runs` limit a run to some of them.

## Development and test

The first plan divides whole city blocks between development and test and writes `split.json`, which never changes
afterwards. Choose crops, prompts and models on development. `report --test` opens the test blocks and records the
date and settings in `test-opened.json`. If they are opened again with other settings, the report says so.

`--limit-buildings` takes development buildings only.

## Runs

```toml
[[runs]]
id = "geometry"
kind = "geometry"
hide_osm_heights = true       # required

[[runs]]
id = "qwen3-vl-4b"
kind = "vlm"
backend = "transformers"      # or "openai" with the url of a server on this computer
model = "Qwen/Qwen3-VL-4B-Instruct"
protocol = "choices"          # storeys, year, use and facade material; "floors_choice" asks only for storeys
regional_guidance = false     # required
capture_context = false       # required
control = "donor"             # optional: "donor" shows another block's building, "blank" a gray image
```

**Closed questions.** The model chooses one letter from a list that includes "not visible". The letters are shuffled in
each view, always the same way for the same `seed`. Storeys go from 1 to 15 and "16 or more", years in periods. The
margin between the two likeliest letters comes from the model's own token probabilities; a server that does not give
them leaves it empty. It is not a probability of being right.

**Controls.** If a gray image or somebody else's building scores as well as the real photo, the model is answering
from what cities usually look like.

**Models outside this computer.** A file that would send photos to another server is refused, unless it says
`external_models = true`.

## The report

`data/<dataset>/campaigns/<name>/report.html` opens without a network and holds:

- each run, its controls and three yardsticks (the typical value of the development blocks, the nearby buildings and
  the OSM tags) against each reference;
- 95 % intervals from resampling whole blocks, and paired differences on the buildings both sides answered;
- whether the margin separates right answers from wrong ones;
- errors by storeys, distance, number of views and share of the facade seen;
- how often each pair of sources agrees;
- the 30 largest storey differences, with their crops;
- coverage, limits, settings, input hashes and credits.

Abstentions lower the coverage. A second column counts them as wrong. Under 10 blocks a score is marked unreliable, and
a group with under 10 answers shows only its size.

In the viewer, **Building colors > Agreement between sources** paints the same comparison, and the review queue lists
**Sources disagree** by the size of the gap. Start it with the campaign's `[analysis]` settings and
`BUILDING_ANALYSIS_HIDE_OSM_HEIGHTS=1`, or its analyses count as stale. With `blind=1` nothing of this is sent.

## Limits

- Buildings without a usable photo are not scored. The report says how many.
- Neighbors without a footprint in the mask cannot be painted gray in the crop; the question is about the building in
  the middle.
- The nearby-buildings yardstick reads the register, so it is a comparison and not a method.
- Only Mapillary photos, and one register per campaign: `helsinki` or `catastro`.
