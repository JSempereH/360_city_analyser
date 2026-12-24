---
title: Home
---

<div class="overview" markdown="0">
<video controls preload="metadata" playsinline poster="assets/overview-poster.png" aria-label="40-second overview of 360 City Analyser">
<source src="assets/overview.mp4" type="video/mp4">
</video>
</div>

# 360 City Analyser

Local-first tools to download 360 panoramas from Mapillary and Panoramax, view them, segment visible buildings, and associate facade evidence with OpenStreetMap footprints. Run it on your laptop, or send only the model stages to a GPU.

## The survey assistant at work

Two minutes in Madrid's Salesas neighborhood: the assistant walks the street, finds each building's facade (the orange mask), reads the views it was given, and writes a GEM v3 record (material, lateral load-resisting system, storeys). Four buildings, from brick walls of the 1900s to an office block behind a glass skin. What the street does not show stays open: three of the four end flagged for an engineer.

The walk is an example of how the tool works with a vision model behind an API. [How its answers were checked](demo-review.md).

<div class="overview" markdown="0">
<video controls preload="none" playsinline poster="assets/presentation-salesas-poster.jpg" aria-label="Two-minute walk of the survey assistant in Madrid">
<source src="assets/presentation-salesas.mp4" type="video/mp4">
</video>
</div>

## Where to start

- **[User guide](guide.md)**: install, download a street, open the viewer, run the analysis, generate reports.
- **[Image sources](image-sources.md)**: Mapillary and Panoramax, what each gives, and what was checked.
- **[Remote inference](remote-inference.md)**: run the models on a GPU box, a cloud VM or Google Colab.
- **[Architecture](architecture.md)**: modules, caching, artifact contract and HTTP API.
- **[Footprint corrections](footprint-corrections.md)**: reviewed, versioned fixes to OSM footprints.
- **[Scaling and attributes](scaling-and-attributes.md)**: efficiency review, city-scale design, hardware, and structural attributes.

## Principles

- OSM is the building-footprint source and identity. Local footprint corrections are explicit, reviewed and versioned against the OSM element version; never silent.
- The position the platform computed controls visible camera positions and navigation, or the original GPS where there is none; the manifest keeps both.
- Refined poses only support image-to-footprint association.
- SfM is optional depth evidence and never replaces the displayed GPS track.
- Reports are deterministic and do not run an LLM or GEM classifier.
- Building attributes from a vision-language model are a separate output: they carry their crops and the model's observations, abstain when views disagree, and are uncalibrated until scored against labeled data.
- The system abstains when its evidence is insufficient or ambiguous.

## License

Code under the [EUPL-1.2](https://github.com/JSempereH/360_city_analyser/blob/main/LICENSE). Imagery, OpenStreetMap data and model weights keep their own terms; see the end of the [user guide](guide.md#license-and-privacy).
