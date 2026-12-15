#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Split automatique train / test d'images EnMAP (L2A) à partir de leurs configs .json.

Principe
--------
1. Lecture de chaque config .json du dossier (clés : Path_data, image_hyp, xml_path).
2. Lecture du XML de métadonnées EnMAP associé :
     - date d'acquisition : base/temporalCoverage/startTime
     - emprise           : base/spatialCoverage/boundingPolygon (4 coins lat/lon)
     - datatakeID, cloudCover (informatifs)
3. Construction de GROUPES d'images liées (composantes connexes) :
     - deux images sont liées si leurs emprises se chevauchent
       (recouvrement > --min-overlap, en fraction de la plus petite emprise),
       ou si elles sont à moins de --buffer-km l'une de l'autre,
       ou (option --group-datatake) si elles proviennent du même datatake
       (tuiles contiguës d'une même acquisition).
   Un groupe n'est JAMAIS coupé entre train et test -> pas de fuite spatiale.
4. Répartition des groupes en train / test selon --strategy :
     - temporal : les groupes les plus récents vont en test (validation "dans le futur")
     - random   : groupes tirés au hasard (graine --seed), en visant --test-ratio
   La cible --test-ratio est exprimée en nombre d'images (ou en surface avec --weight area).
5. Écriture de config_split_classification.json (+ un rapport CSV optionnel).

Aucune dépendance externe (bibliothèque standard uniquement).

Exemple
-------
python split_train_test.py \
    --config-dir /home/Python_code/configs/ToProcess \
    --experiment-name species_classification_v1 \
    --test-ratio 0.2 --strategy temporal --group-datatake \
    --output /home/Python_code/configs/config_split_classification.json \
    --report split_report.csv
"""


### python /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/clean_src/utils/split_dataset_spatial_temporal.py     --config-dir /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/All_configs     --experiment-name species_classification_v1     --test-ratio 0.2 --group-datatake     --output /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/config_split_classification.json     --report split_report.csv
### python /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/clean_src/utils/split_dataset_spatial_temporal.py     --config-dir /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/All_configs     --experiment-name species_classification_v1     --test-ratio 0.3 --min-overlap 0.1  --group-datatake     --output /home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/config_split_classification.json     --report split_report.csv

import argparse
import csv
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

EARTH_RADIUS_KM = 6371.0088


# ----------------------------------------------------------------------------
# Lecture des configs et des métadonnées
# ----------------------------------------------------------------------------
def resolve_xml_path(cfg: dict, cfg_file: Path) -> Path:
    """Trouve le fichier XML : chemin absolu, relatif à Path_data, ou à côté de la config."""
    xml_name = cfg.get("xml_path")
    if not xml_name:
        raise ValueError("clé 'xml_path' absente")
    xml_p = Path(xml_name)
    data_dir = Path(cfg.get("Path_data", ""))
    candidates = [
        xml_p,
        data_dir / xml_p,
        data_dir / xml_p.name,
        cfg_file.parent / xml_p,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "XML introuvable, essayé : " + ", ".join(str(c) for c in candidates)
    )


def parse_time(s: str) -> datetime:
    s = s.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(s)


def read_enmap_metadata(xml_file: Path) -> dict:
    """Extrait date, emprise (liste de (lon, lat)), datatake et nuages d'un XML EnMAP."""
    root = ET.parse(xml_file).getroot()

    start = root.findtext("./base/temporalCoverage/startTime")
    if start is None:
        start = root.findtext(".//temporalCoverage/startTime")
    if start is None:
        raise ValueError("startTime introuvable")

    poly_node = root.find("./base/spatialCoverage/boundingPolygon")
    if poly_node is None:
        poly_node = root.find(".//spatialCoverage/boundingPolygon")
    if poly_node is None:
        raise ValueError("boundingPolygon introuvable")

    corners = {}
    for pt in poly_node.findall("point"):
        frame = (pt.findtext("frame") or "").strip()
        if frame == "center" or frame in corners:
            continue  # on ignore le centre et le point de fermeture dupliqué
        corners[frame] = (float(pt.findtext("longitude")), float(pt.findtext("latitude")))

    order = ["upper_left", "upper_right", "lower_right", "lower_left"]
    if all(k in corners for k in order):
        polygon = [corners[k] for k in order]
    else:
        polygon = list(corners.values())
    if len(polygon) < 3:
        raise ValueError("emprise invalide (moins de 3 sommets)")

    cloud = root.findtext(".//cloudCover")
    return {
        "datetime": parse_time(start),
        "polygon_lonlat": polygon,
        "datatake": (root.findtext(".//datatakeID") or "").strip(),
        "cloud_cover": float(cloud) if cloud not in (None, "") else None,
    }


def load_images(config_dir: Path, pattern: str, exclude: set) -> list:
    images, errors = [], []
    for cfg_file in sorted(config_dir.glob(pattern)):
        if cfg_file.name in exclude:
            continue
        try:
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
            if not isinstance(cfg, dict) or "xml_path" not in cfg:
                continue  # pas une config image (ex. un ancien fichier de split)
            xml_file = resolve_xml_path(cfg, cfg_file)
            meta = read_enmap_metadata(xml_file)
            meta.update(
                config=cfg_file.name,
                image=cfg.get("image_hyp", ""),
                xml=str(xml_file),
            )
            images.append(meta)
        except Exception as e:  # on continue, mais on signale
            errors.append((cfg_file.name, str(e)))
    for name, err in errors:
        print(f"[AVERTISSEMENT] {name} ignoré : {err}", file=sys.stderr)
    return images


# ----------------------------------------------------------------------------
# Géométrie (projection locale + polygones convexes)
# ----------------------------------------------------------------------------
def to_local_km(polygon_lonlat, lon0, lat0):
    """Projection équirectangulaire locale en km (suffisant à l'échelle de scènes de 30 km)."""
    k = math.pi / 180.0 * EARTH_RADIUS_KM
    c = math.cos(math.radians(lat0))
    return [((lon - lon0) * k * c, (lat - lat0) * k) for lon, lat in polygon_lonlat]


def signed_area(poly):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        s += x1 * y2 - x2 * y1
    return s / 2.0


def ccw(poly):
    return poly if signed_area(poly) >= 0 else poly[::-1]


def area(poly):
    return abs(signed_area(poly)) if len(poly) >= 3 else 0.0


def clip_convex(subject, clip):
    """Intersection de deux polygones convexes (Sutherland-Hodgman). Sommets en sens trigo."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def inter(p, q, a, b):
        x1, y1 = p; x2, y2 = q; x3, y3 = a; x4, y4 = b
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-12:
            return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    out = subject
    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not out:
            break
        inp, out = out, []
        for i, cur in enumerate(inp):
            prev = inp[i - 1]
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    out.append(inter(prev, cur, a, b))
                out.append(cur)
            elif inside(prev, a, b):
                out.append(inter(prev, cur, a, b))
    return out


def seg_point_dist(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def poly_distance(p1, p2):
    """Distance minimale entre deux polygones disjoints (0 s'ils se touchent/chevauchent)."""
    d = float("inf")
    for P, Q in ((p1, p2), (p2, p1)):
        for pt in P:
            for a, b in zip(Q, Q[1:] + Q[:1]):
                d = min(d, seg_point_dist(pt, a, b))
    return d


# ----------------------------------------------------------------------------
# Groupes (union-find)
# ----------------------------------------------------------------------------
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[rj] = ri


def build_groups(images, min_overlap, buffer_km, group_datatake):
    n = len(images)
    lon0 = sum(sum(p[0] for p in im["polygon_lonlat"]) / len(im["polygon_lonlat"]) for im in images) / n
    lat0 = sum(sum(p[1] for p in im["polygon_lonlat"]) / len(im["polygon_lonlat"]) for im in images) / n
    for im in images:
        im["poly_km"] = ccw(to_local_km(im["polygon_lonlat"], lon0, lat0))
        im["area_km2"] = area(im["poly_km"])
        xs = [p[0] for p in im["poly_km"]]; ys = [p[1] for p in im["poly_km"]]
        im["bbox"] = (min(xs), min(ys), max(xs), max(ys))

    uf = UnionFind(n)
    links = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = images[i], images[j]
            if group_datatake and a["datatake"] and a["datatake"] == b["datatake"]:
                uf.union(i, j); links.append((i, j, "datatake", None)); continue
            # pré-filtre rapide par boîtes englobantes (élargies du buffer)
            ba, bb = a["bbox"], b["bbox"]
            if (ba[2] + buffer_km < bb[0] or bb[2] + buffer_km < ba[0]
                    or ba[3] + buffer_km < bb[1] or bb[3] + buffer_km < ba[1]):
                continue
            inter = clip_convex(a["poly_km"], b["poly_km"])
            ov = area(inter) / max(min(a["area_km2"], b["area_km2"]), 1e-9)
            if ov > min_overlap:
                uf.union(i, j); links.append((i, j, "overlap", ov)); continue
            if buffer_km > 0 and poly_distance(a["poly_km"], b["poly_km"]) <= buffer_km:
                uf.union(i, j); links.append((i, j, "buffer", ov))

    groups = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return list(groups.values()), links


# ----------------------------------------------------------------------------
# Répartition train / test
# ----------------------------------------------------------------------------
def split_groups(images, groups, test_ratio, strategy, weight, seed):
    w = (lambda i: images[i]["area_km2"]) if weight == "area" else (lambda i: 1.0)
    total = sum(w(i) for g in groups for i in g)
    target = test_ratio * total

    if strategy == "temporal":
        # le plus récent d'abord (date de la PREMIÈRE acquisition du groupe :
        # un groupe ne passe en test que si toutes ses images sont récentes)
        order = sorted(groups, key=lambda g: min(images[i]["datetime"] for i in g), reverse=True)
    else:
        order = groups[:]
        random.Random(seed).shuffle(order)

    test, acc = [], 0.0
    for g in order:
        gw = sum(w(i) for i in g)
        if acc >= target:
            if strategy == "temporal":
                break
            continue
        # on ajoute le groupe s'il rapproche de la cible (évite de dépasser largement)
        if abs(target - (acc + gw)) <= abs(target - acc) or not test:
            test.append(g); acc += gw
        elif strategy == "temporal":
            break

    test_idx = {i for g in test for i in g}
    train_idx = [i for i in range(len(images)) if i not in test_idx]
    if not train_idx or not test_idx:
        print("[AVERTISSEMENT] un des deux ensembles est vide : trop peu de groupes "
              "indépendants (réduisez --buffer-km ou augmentez --min-overlap).", file=sys.stderr)
    return train_idx, sorted(test_idx), acc / total if total else 0.0


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True, type=Path, help="Dossier contenant les configs .json")
    ap.add_argument("--experiment-name", default="species_classification_v1")
    ap.add_argument("--output", type=Path, default=None,
                    help="Fichier de sortie (défaut : <config-dir>/../config_split_classification.json)")
    ap.add_argument("--pattern", default="*.json", help="Motif des fichiers de config (défaut *.json)")
    ap.add_argument("--test-ratio", type=float, default=0.2, help="Part visée pour le test (défaut 0.2)")
    ap.add_argument("--strategy", choices=["temporal", "random"], default="temporal",
                    help="temporal : les plus récentes en test ; random : tirage aléatoire de groupes")
    ap.add_argument("--weight", choices=["count", "area"], default="count",
                    help="Ratio calculé en nombre d'images ou en surface couverte")
    ap.add_argument("--min-overlap", type=float, default=0.0,
                    help="Recouvrement minimal (fraction de la plus petite emprise) pour lier deux images (défaut 0 = tout contact)")
    ap.add_argument("--buffer-km", type=float, default=0.0,
                    help="Lier aussi les images distantes de moins de X km (autocorrélation spatiale)")
    ap.add_argument("--group-datatake", action="store_true",
                    help="Garder ensemble toutes les tuiles d'un même datatake")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report", type=Path, default=None, help="CSV récapitulatif (optionnel)")
    args = ap.parse_args()

    out = args.output or (args.config_dir.parent / "config_split_classification.json")
    images = load_images(args.config_dir, args.pattern, exclude={out.name})
    if len(images) < 2:
        sys.exit(f"Seulement {len(images)} image(s) exploitable(s) dans {args.config_dir}.")

    groups, links = build_groups(images, args.min_overlap, args.buffer_km, args.group_datatake)
    train_idx, test_idx, real_ratio = split_groups(
        images, groups, args.test_ratio, args.strategy, args.weight, args.seed)

    group_of = {i: gid for gid, g in enumerate(sorted(groups, key=lambda g: min(images[i]["datetime"] for i in g)))
                for i in g}

    def by_date(idx):
        return sorted(idx, key=lambda i: images[i]["datetime"])

    result = {
        "experiment_name": args.experiment_name,
        "config_dir": str(args.config_dir.resolve()),
        "train_configs": [images[i]["config"] for i in by_date(train_idx)],
        "test_configs": [images[i]["config"] for i in by_date(test_idx)],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    # Contrôle : aucune image test ne doit chevaucher une image train
    leaks = [(a, b) for a, b, _, _ in links if (a in test_idx) != (b in test_idx)]
    assert not leaks, "Fuite spatiale détectée (ne devrait pas arriver)"

    # Résumé console
    def span(idx):
        if not idx:
            return "-"
        d = [images[i]["datetime"] for i in idx]
        return f"{min(d):%Y-%m-%d} -> {max(d):%Y-%m-%d}"

    print(f"{len(images)} images, {len(groups)} groupes spatialement indépendants, "
          f"{sum(1 for l in links if l[2] == 'overlap')} chevauchements détectés")
    print(f"Train : {len(train_idx):3d} images | {span(train_idx)}")
    print(f"Test  : {len(test_idx):3d} images | {span(test_idx)}  "
          f"(ratio obtenu {real_ratio:.2f}, visé {args.test_ratio:.2f}, pondération {args.weight})")
    big = max(groups, key=len)
    if len(big) > 0.5 * len(images):
        print(f"[INFO] le plus gros groupe contient {len(big)} images : beaucoup de recouvrements, "
              f"le ratio peut difficilement être respecté.", file=sys.stderr)
    print(f"Écrit : {out}")

    if args.report:
        with open(args.report, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f, delimiter=";")
            wr.writerow(["config", "image_hyp", "set", "group", "date_utc", "datatake",
                         "cloud_cover", "area_km2", "center_lat", "center_lon"])
            test_set = set(test_idx)
            for i in by_date(range(len(images))):
                im = images[i]
                lat = sum(p[1] for p in im["polygon_lonlat"]) / len(im["polygon_lonlat"])
                lon = sum(p[0] for p in im["polygon_lonlat"]) / len(im["polygon_lonlat"])
                wr.writerow([im["config"], im["image"], "test" if i in test_set else "train",
                             group_of[i], im["datetime"].isoformat(), im["datatake"],
                             im["cloud_cover"], f"{im['area_km2']:.1f}", f"{lat:.5f}", f"{lon:.5f}"])
        print(f"Rapport : {args.report}")


if __name__ == "__main__":
    main()