#!/usr/bin/env python3
"""
Construit un fichier de config associant chaque image EnMAP a un site geographique.

Entree : un fichier de split (ex. config_split_classification.json) contenant
         "config_dir", "train_configs" et "test_configs".
Sortie : un JSON avec, pour chaque image, image_id, config_file, id_site et date.

Deux images recoivent le meme id_site si leurs emprises valides (pixels non
nodata) se chevauchent. Le regroupement est transitif : si A chevauche B et
B chevauche C, alors A, B et C ont le meme id_site.

Exemple :
    python build_site_config.py config_split_classification.json \
        -o config_sites.json \
        --output-config-dir /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/ToProcess \
        --footprints emprises.geojson

Dependances : numpy, rasterio, shapely
"""

import argparse
import json
import re
import string
import sys
from pathlib import Path

# CRS metrique commun pour comparer des images de zones UTM differentes
# (Lambert-93, adapte a la France metropolitaine).
COMMON_CRS = "EPSG:2154"
ENMAP_DEFAULT_NODATA = -32768


# --------------------------------------------------------------------------
# Lecture des configs
# --------------------------------------------------------------------------
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_month(cfg, config_name):
    """Retourne la date au format AAAA-MM."""
    date = cfg.get("acquisition_date")
    if date:
        m = re.match(r"(\d{4})-(\d{2})", str(date))
        if m:
            return f"{m.group(1)}-{m.group(2)}"
    # Repli : date dans le nom du fichier (ex. D09_2026-09_6.json)
    m = re.search(r"(\d{4})-(\d{2})", config_name)
    if m:
        print(f"  [!] {config_name} : pas d'acquisition_date, date lue dans le nom",
              file=sys.stderr)
        return f"{m.group(1)}-{m.group(2)}"
    raise ValueError(f"Impossible de determiner la date pour {config_name}")


# --------------------------------------------------------------------------
# Emprise des images
# --------------------------------------------------------------------------
def compute_footprint(image_path, decimation=10, nodata_override=None):
    """
    Emprise des pixels valides de l'image, en polygone dans COMMON_CRS.
    On lit la bande 1 sous-echantillonnee (rapide) et on vectorise le masque.
    Les images EnMAP L2A sont inclinees dans leur bbox : utiliser la bbox
    seule creerait de faux chevauchements.
    """
    import numpy as np
    import rasterio
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from shapely.geometry import shape, box
    from shapely.ops import unary_union

    with rasterio.open(image_path) as src:
        h = max(1, src.height // decimation)
        w = max(1, src.width // decimation)
        data = src.read(1, out_shape=(h, w))
        transform = src.transform * src.transform.scale(src.width / w, src.height / h)

        nodata = nodata_override
        if nodata is None:
            nodata = src.nodata if src.nodata is not None else ENMAP_DEFAULT_NODATA
        valid = np.isfinite(data) & (data != nodata)

        if not valid.any():
            raise ValueError(f"Aucun pixel valide dans {image_path}")

        polys = [shape(geom) for geom, val in
                 shapes(valid.astype("uint8"), mask=valid, transform=transform) if val == 1]
        footprint = unary_union(polys)
        if footprint.is_empty:
            footprint = box(*src.bounds)

        geom = transform_geom(src.crs, COMMON_CRS, footprint.__geo_interface__)

    fp = shape(geom).buffer(0)
    # Simplification legere (en metres) pour accelerer les intersections
    return fp.simplify(30 * decimation / 2)


def images_overlap(fp_a, fp_b, min_overlap_ratio):
    """Chevauchement si l'intersection depasse un % de la plus petite emprise."""
    if not fp_a.intersects(fp_b):
        return False
    inter = fp_a.intersection(fp_b).area
    smallest = min(fp_a.area, fp_b.area)
    return smallest > 0 and inter / smallest >= min_overlap_ratio


# --------------------------------------------------------------------------
# Regroupement en sites (composantes connexes)
# --------------------------------------------------------------------------
def group_into_sites(names, footprints, overlap_fn):
    """Union-find : retourne {nom_config: index_groupe}."""
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if overlap_fn(footprints[i], footprints[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    return {names[i]: find(i) for i in range(len(names))}


def site_label(k):
    """0 -> site_A, 25 -> site_Z, 26 -> site_AA, ..."""
    letters = string.ascii_uppercase
    label = ""
    k += 1
    while k > 0:
        k, r = divmod(k - 1, 26)
        label = letters[r] + label
    return f"site_{label}"


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def build(split_path, output_path, output_config_dir=None, decimation=10,
          min_overlap_ratio=0.01, footprints_path=None, nodata=None,
          footprint_fn=None, overlap_fn=None):
    split = load_json(split_path)
    config_dir = Path(split["config_dir"])
    train = list(split.get("train_configs", []))
    test = list(split.get("test_configs", []))

    # Doublons
    for name, lst in (("train", train), ("test", test)):
        dups = {c for c in lst if lst.count(c) > 1}
        if dups:
            print(f"[!] Doublons dans {name} : {sorted(dups)}", file=sys.stderr)
    both = sorted(set(train) & set(test))
    if both:
        print(f"[!] Configs presentes dans train ET test : {both}", file=sys.stderr)

    all_configs = list(dict.fromkeys(train + test))  # ordre conserve, sans doublon

    footprint_fn = footprint_fn or (lambda p: compute_footprint(p, decimation, nodata))
    overlap_fn = overlap_fn or (lambda a, b: images_overlap(a, b, min_overlap_ratio))

    dates, footprints, image_paths = {}, [], {}
    print(f"Calcul des emprises de {len(all_configs)} images...")
    for name in all_configs:
        cfg = load_json(config_dir / name)
        dates[name] = get_month(cfg, name)
        img = Path(cfg["Path_data"]) / cfg["image_hyp"]
        image_paths[name] = str(img)
        print(f"  {name}")
        footprints.append(footprint_fn(img))

    groups = group_into_sites(all_configs, footprints, overlap_fn)

    # Etiquettes de site dans l'ordre de premiere apparition (train puis test)
    group_to_label = {}
    for name in all_configs:
        g = groups[name]
        if g not in group_to_label:
            group_to_label[g] = site_label(len(group_to_label))
    site_of = {name: group_to_label[groups[name]] for name in all_configs}

    # Construction de la sortie
    out = {
        "description": "Association des images EnMAP aux sites geographiques. "
                       "id_site identique pour les images dont les emprises se chevauchent.",
        "config_dir": str(output_config_dir or split["config_dir"]),
        "train": [],
        "test": [],
    }
    image_id = 0
    for split_name, lst in (("train", train), ("test", test)):
        for name in dict.fromkeys(lst):
            out[split_name].append({
                "image_id": image_id,
                "config_file": name,
                "id_site": site_of[name],
                "date": dates[name],
            })
            image_id += 1

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(format_json(out))
    print(f"\nFichier ecrit : {output_path}")

    # Resume par site
    print("\nSites :")
    for label in sorted(set(site_of.values()), key=lambda s: (len(s), s)):
        members = [n for n in all_configs if site_of[n] == label]
        print(f"  {label} : {', '.join(members)}")

    # Fuite spatiale : meme site dans train et test
    train_sites = {site_of[n] for n in train}
    test_sites = {site_of[n] for n in test}
    leaked = sorted(train_sites & test_sites, key=lambda s: (len(s), s))
    if leaked:
        print("\n[!] ATTENTION : sites presents a la fois dans train et test "
              "(risque de fuite spatiale) :")
        for s in leaked:
            tr = [n for n in train if site_of[n] == s]
            te = [n for n in test if site_of[n] == s]
            print(f"  {s} -> train : {tr} | test : {te}")
    else:
        print("\nAucun site partage entre train et test.")

    if footprints_path:
        write_footprints(footprints_path, all_configs, footprints, site_of, dates,
                         image_paths, train)
        print(f"Emprises ecrites (a ouvrir dans QGIS) : {footprints_path}")

    return out


def format_json(out):
    """JSON lisible avec une ligne par image, comme dans l'exemple."""
    lines = ["{"]
    lines.append(f'  "description": {json.dumps(out["description"], ensure_ascii=False)},')
    lines.append(f'  "config_dir": {json.dumps(out["config_dir"])},')
    lines.append("")
    for k, key in enumerate(("train", "test")):
        lines.append(f'  "{key}": [')
        items = [json.dumps(e, ensure_ascii=False) for e in out[key]]
        for i, item in enumerate(items):
            lines.append(f"    {item}{',' if i < len(items) - 1 else ''}")
        lines.append("  ]" + ("," if k == 0 else ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_footprints(path, names, footprints, site_of, dates, image_paths, train):
    """GeoJSON des emprises (EPSG:2154) pour verifier visuellement les sites."""
    features = []
    train_set = set(train)
    for name, fp in zip(names, footprints):
        features.append({
            "type": "Feature",
            "properties": {
                "config_file": name,
                "id_site": site_of[name],
                "date": dates[name],
                "split": "train" if name in train_set else "test",
                "image": image_paths[name],
            },
            "geometry": fp.__geo_interface__,
        })
    geojson = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2154"}},
        "features": features,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(geojson, f)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("split_config", help="ex. config_split_classification.json")
    p.add_argument("-o", "--output", default="config_sites.json")
    p.add_argument("--output-config-dir", default=None,
                   help="valeur de config_dir dans la sortie (defaut : celle du split)")
    p.add_argument("--decimation", type=int, default=10,
                   help="facteur de sous-echantillonnage pour calculer l'emprise (defaut 10)")
    p.add_argument("--min-overlap", type=float, default=0.01,
                   help="part minimale de la plus petite emprise pour parler de "
                        "chevauchement (defaut 0.01 = 1%%)")
    p.add_argument("--nodata", type=float, default=None,
                   help="valeur nodata a forcer (defaut : celle du fichier, sinon -32768)")
    p.add_argument("--footprints", default=None,
                   help="GeoJSON optionnel des emprises, pour verification dans QGIS")
    args = p.parse_args()

    build(args.split_config, args.output, args.output_config_dir, args.decimation,
          args.min_overlap, args.footprints, args.nodata)


if __name__ == "__main__":
    main()