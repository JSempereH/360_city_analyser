"""Reference values from the French national building database (BDNB) for a dataset's buildings.

The BDNB (CSTB, open data under the Licence Ouverte 2.0) joins, per building group,
what French administrations know about it. Two of its fields describe the walls,
from independent sources:

- ``ffo_bat_mat_mur_txt``: the wall materials declared in the land tax files
  (DGFiP fichiers fonciers), e.g. ``PIERRE`` or ``BRIQUES - MEULIERE``;
- ``dpe_mix_arrete_materiaux_structure_mur_exterieur``: the structure of the
  outer walls recorded by an energy assessor (ADEME DPE), e.g. ``murs en béton banché``.

They often disagree (in Paris 13e on the exact material for about four buildings in
ten, on masonry against concrete for about one in eight), so this module
keeps both, translates each to a wall family and to GEM v3 codes, and gives a
value only when the sources agree or only one of them speaks. ``material_agreement``
says which, so a report can score the confirmed buildings apart. Storeys come from
the tax files and the DPE in the same way, checked against the IGN BD TOPO height
of the group's tallest part.

The wall material is what the buildings are built of, not their facade finish:
a rendered brick wall is brick here. It sets ``gem_material``. The lateral system
is given only where the walls are the system: load-bearing masonry and cast
concrete walls (``LWAL``). Generic tax-file concrete may be a frame or walls and
gets no system.

The department extract is downloaded once (hundreds of MB), its GeoPackage kept in
the cache and read through its spatial index, so memory stays low. Matching with
the dataset's OSM footprints is one to one (``matching.match``).

Data: Base de données nationale des bâtiments, CSTB, Licence Ouverte 2.0; it carries
DGFiP, ADEME and IGN data.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from shapely import wkb

from .matching import (
    MIN_IOU,
    match,
    median_point,
    panorama_points,
    projected_area,
    projected_footprints,
)

MILLESIME = "2026-02-b"
EXTRACT_URL = ("https://open-data.s3.fr-par.scw.cloud/bdnb_millesime_{millesime}/millesime_{millesime}_dep{department}/"
               "open_data_millesime_{millesime}_dep{department}_gpkg.zip")
DEPARTMENT_URL = "https://geo.api.gouv.fr/communes"
ATTRIBUTION = "Base de données nationale des bâtiments (CSTB), Licence Ouverte 2.0; from DGFiP fichiers fonciers, ADEME DPE and IGN BD TOPO"
EPSG = 2154  # Lambert-93, the CRS of every BDNB geometry

# Tax-file tokens (one per material, joined with " - ").
FISCAL_FAMILIES = {"PIERRE": "stone", "MEULIERE": "stone", "BRIQUES": "brick", "BETON": "concrete",
                   "AGGLOMERE": "concrete_block", "BOIS": "wood", "AUTRES": None, "INDETERMINE": None}
# DPE wall structures, matched by the first fragment found (order matters: "béton de mâchefer" is a block).
DPE_FAMILIES = (
    ("pierre", "stone"), ("brique", "brick"), ("béton de mâchefer", "concrete_block"), ("blocs de béton", "concrete_block"),
    ("béton cellulaire", "concrete_block"), ("béton banché", "cast_concrete"), ("sandwich béton", "cast_concrete"),
    ("murs en béton", "concrete"), ("pan de bois", "wood"), ("ossature bois", "wood"), ("bois (rondin)", "wood"), ("pisé", "earth"),
)
MASONRY = {"stone", "brick", "concrete_block"}
# Wall family to GEM v3 material. Concrete block walls in France are often confined by concrete ties
# (MCF) or reinforced, which the sources do not say: no material.
GEM_MATERIAL = {"stone": "MUR", "brick": "MUR", "mixed_masonry": "MUR", "concrete": "CR", "cast_concrete": "CR", "wood": "W", "earth": "EU"}
# Only where the walls carry the loads by construction.
GEM_LLRS = {"stone": "LWAL", "brick": "LWAL", "mixed_masonry": "LWAL", "cast_concrete": "LWAL"}
USE_TO_TYPE = {"Résidentiel collectif": "apartments", "Résidentiel individuel": "house"}
# Storey height, in meters, that a BD TOPO height and a storey count must imply to be taken together.
STOREY_HEIGHT_M = (2.2, 5.0)

COLUMNS = ("batiment_groupe_id", "geom_groupe", "ffo_bat_mat_mur_txt", "dpe_mix_arrete_materiaux_structure_mur_exterieur",
           "ffo_bat_nb_niveau", "dpe_mix_arrete_nombre_niveau_immeuble", "ffo_bat_annee_construction", "usage_principal_bdnb_open",
           "ffo_bat_nb_log", "bdtopo_bat_hauteur_mean", "bdtopo_bat_max_hauteur", "fiabilite_hauteur")


def fiscal_family(value: str | None) -> str | None:
    """Wall family of a tax-file value: one family, ``mixed_masonry`` for stone and brick together, or None."""
    if not value:
        return None
    families = {FISCAL_FAMILIES.get(token.strip()) for token in value.split(" - ")}
    if None in families or not families:
        return None
    if len(families) == 1:
        return families.pop()
    return "mixed_masonry" if families <= {"stone", "brick"} else None


def dpe_family(value: str | None) -> str | None:
    text = (value or "").lower()
    return next((family for fragment, family in DPE_FAMILIES if fragment in text), None)


def _comparable(family: str | None) -> str | None:
    # Tax files do not tell cast walls from other concrete: compare both as concrete.
    return "concrete" if family == "cast_concrete" else "masonry" if family in MASONRY | {"mixed_masonry"} else family


def wall_material(fiscal: str | None, dpe: str | None) -> tuple[str | None, str]:
    """(wall family, agreement) from the two sources' families; agreement is both, fiscal, dpe, conflict or none.

    Families are compared at the level the GEM codes need (masonry, concrete, wood, earth): a
    tax-file ``BRIQUES`` and a DPE stone wall agree that the building is masonry. The DPE's family is kept
    (the assessor saw the wall) unless it is plain concrete, which the tax files may tell apart no better.
    """
    if fiscal and dpe:
        if _comparable(fiscal) != _comparable(dpe):
            return None, "conflict"
        if fiscal == dpe:
            return fiscal, "both"
        # Same GEM class, different detail: keep the DPE's (the assessor saw the wall) unless it is less specific.
        return (dpe if dpe != "concrete" else fiscal), "both"
    if fiscal:
        return fiscal, "fiscal"
    if dpe:
        return dpe, "dpe"
    return None, "none"


def storeys(fiscal: int | None, dpe: int | None, height_m: float | None, height_reliable: bool) -> tuple[int | None, str]:
    """(storeys, check): tax files first; dropped when the DPE differs by more than one or the height contradicts it."""
    count = fiscal or dpe
    if not count or count < 1:
        return None, "none"
    if fiscal and dpe and abs(fiscal - dpe) > 1:
        return None, "sources_disagree"
    if height_m and height_reliable:
        low, high = STOREY_HEIGHT_M
        if not low <= height_m / count <= high:
            return None, "height_disagrees"
        return count, "height_consistent"
    return count, "no_height"


def find_department(longitude: float, latitude: float) -> str:
    """The French department code of a point (geo.api.gouv.fr), e.g. ``75`` or ``2A``."""
    query = urlencode({"lat": f"{latitude:.6f}", "lon": f"{longitude:.6f}", "fields": "codeDepartement"})
    request = Request(f"{DEPARTMENT_URL}?{query}", headers={"User-Agent": "360-city-analyser/1.0"})
    with urlopen(request, timeout=60) as response:  # noqa: S310 - fixed public endpoint
        communes = json.loads(response.read())
    if not communes:
        raise ValueError(f"no French commune at {latitude:.4f}, {longitude:.4f}: the BDNB covers France only")
    return str(communes[0]["codeDepartement"])


def download(department: str, cache_dir: Path, millesime: str = MILLESIME, log: Callable[[str], None] = print) -> Path:
    """The department's BDNB GeoPackage, downloaded and extracted once; the zip is not kept."""
    target = cache_dir / f"bdnb-{millesime}-dep{department}.gpkg"
    if target.is_file():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = EXTRACT_URL.format(millesime=millesime, department=department)
    archive = cache_dir / f"bdnb-{millesime}-dep{department}.zip.part"
    log(f"Downloading the BDNB extract of department {department} ({url})...")
    request = Request(url, headers={"User-Agent": "360-city-analyser/1.0"})
    with urlopen(request, timeout=1800) as response, archive.open("wb") as output:  # noqa: S310 - fixed public endpoint
        shutil.copyfileobj(response, output, 1 << 20)
    partial = target.with_suffix(".gpkg.part")
    with zipfile.ZipFile(archive) as bundle:
        member = next(name for name in bundle.namelist() if name.endswith("/bdnb.gpkg"))
        with bundle.open(member) as source, partial.open("wb") as output:
            shutil.copyfileobj(source, output, 1 << 20)
    partial.replace(target)
    archive.unlink()
    return target


def _geometry(blob: bytes) -> Any:
    """A shapely geometry from a GeoPackage geometry blob (header, optional envelope, then WKB)."""
    envelope = (0, 32, 48, 48, 64)[(blob[3] >> 1) & 0b111]
    return wkb.loads(bytes(blob[8 + envelope:]))


def read_buildings(gpkg: Path, bounds: tuple[float, float, float, float]) -> dict[str, dict[str, Any]]:
    """BDNB building groups intersecting ``bounds`` (Lambert-93), through the GeoPackage's spatial index."""
    west, south, east, north = bounds
    connection = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            f"SELECT {', '.join('b.' + column for column in COLUMNS)} FROM batiment_groupe_compile b "  # noqa: S608 - fixed column names
            "JOIN rtree_batiment_groupe_compile_geom_groupe r ON b.fid = r.id "
            "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?", (west, east, south, north)).fetchall()
    finally:
        connection.close()
    buildings = {}
    for row in rows:
        record = dict(zip(COLUMNS, row))
        if record["geom_groupe"] is None:
            continue
        geometry = _geometry(record.pop("geom_groupe"))
        buildings[record.pop("batiment_groupe_id")] = {"geometry": geometry if geometry.is_valid else geometry.buffer(0), **record}
    return buildings


def reference_values(record: dict[str, Any]) -> dict[str, Any]:
    """What the dataset keeps of one BDNB group: both sources, their families, and the values scored."""
    fiscal_wall, dpe_wall = record.get("ffo_bat_mat_mur_txt"), record.get("dpe_mix_arrete_materiaux_structure_mur_exterieur")
    family, agreement = wall_material(fiscal_family(fiscal_wall), dpe_family(dpe_wall))
    # A group often joins the street building with low courtyard ones: its tallest part, not the mean, carries the storey count.
    height = record.get("bdtopo_bat_max_hauteur") or record.get("bdtopo_bat_hauteur_mean")
    floors, floors_check = storeys(record.get("ffo_bat_nb_niveau"), record.get("dpe_mix_arrete_nombre_niveau_immeuble"),
                                   float(height) if height else None, record.get("fiabilite_hauteur") == "BONNE")
    year = record.get("ffo_bat_annee_construction")
    use = record.get("usage_principal_bdnb_open")
    return {
        "wall_family": family, "material_agreement": agreement,
        "gem_material": GEM_MATERIAL.get(family or ""), "gem_llrs": GEM_LLRS.get(family or ""),
        "floors": floors, "floors_check": floors_check,
        "construction_year": int(year) if year and 1000 <= int(year) <= datetime.now(UTC).year else None,
        "use": use, "building_type": USE_TO_TYPE.get(use or ""), "dwellings": record.get("ffo_bat_nb_log"),
        "height_m": round(float(height), 1) if height else None, "height_reliability": record.get("fiabilite_hauteur"),
        "sources": {"fiscal": {"walls": fiscal_wall, "storeys": record.get("ffo_bat_nb_niveau")},
                    "dpe": {"walls": dpe_wall, "storeys": record.get("dpe_mix_arrete_nombre_niveau_immeuble")}},
    }


def build_reference(data_root: Path, dataset_id: str, cache_dir: Path, *, department: str | None = None, millesime: str = MILLESIME,
                    min_iou: float = MIN_IOU, log: Callable[[str], None] = print) -> dict[str, Any]:
    dataset_dir = data_root / dataset_id
    points = panorama_points(data_root, dataset_id)
    department = department or find_department(*median_point(points))
    gpkg = download(department, cache_dir, millesime, log)
    forward, bounds = projected_area(points, EPSG)
    reference = read_buildings(gpkg, bounds)
    osm = projected_footprints(dataset_dir, forward)
    buildings = {osm_id: {"reference": key, "iou": iou, **reference_values(reference[key])} for osm_id, key, iou in match(osm, reference, min_iou)}
    counts: dict[str, int] = {}
    for record in buildings.values():
        counts[record["material_agreement"]] = counts.get(record["material_agreement"], 0) + 1
    result = {
        "source": "bdnb", "dataset": dataset_id, "department": department, "millesime": millesime,
        "url": EXTRACT_URL.format(millesime=millesime, department=department),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "attribution": ATTRIBUTION,
        "match": {"min_iou": min_iou, "osm_footprints": len(osm), "bdnb_buildings_in_area": len(reference), "matched": len(buildings)},
        "material_agreement": dict(sorted(counts.items())),
        "buildings": buildings,
    }
    output = dataset_dir / "groundtruth" / "bdnb.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
