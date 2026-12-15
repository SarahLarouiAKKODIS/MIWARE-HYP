#!/usr/bin/env python3
"""
Vérifie si une image hyperspectrale EnMAP est déjà dans le dataset,
en interrogeant les fichiers de config JSON (clés "Path_data" et "image_hyp").

Deux niveaux de correspondance :
  - IDENTIQUE        : même nom de fichier exact
  - MÊME ACQUISITION : même datatake + date d'acquisition + tuile, mais
                       version ou date de traitement différente (retraitement)

Usage :
    python check_image_in_dataset.py configs/ ENMAP01-____L2A-DT0000165944_..._SPECTRAL_IMAGE.TIF
    python check_image_in_dataset.py configs/ /chemin/vers/image.TIF     # un chemin complet marche aussi
    python check_image_in_dataset.py configs/ img1.TIF img2.TIF          # plusieurs images

Code de sortie : 0 si toutes les images sont déjà présentes (identiques), 1 sinon.
"""

import argparse
import json
import re
import sys
from pathlib import Path

KEY_DIR = "Path_data"
KEY_IMG = "image_hyp"

# ENMAP01-____L2A-DT0000165944_20251129T112021Z_002_V010601_20261029T154150Z-SPECTRAL_IMAGE.TIF
ENMAP_RE = re.compile(
    r"ENMAP01-_+(?P<level>L\w+?)-"
    r"(?P<datatake>DT\d+)_"
    r"(?P<acq>\d{8}T\d{6}Z)_"
    r"(?P<tile>\d{3})_"
    r"(?P<version>V\d+)_"
    r"(?P<proc>\d{8}T\d{6}Z)"
)


def parse_enmap(name):
    m = ENMAP_RE.search(name)
    return m.groupdict() if m else None


def acquisition_key(meta):
    """Identifie une acquisition indépendamment de la version de traitement."""
    return (meta["level"], meta["datatake"], meta["acq"], meta["tile"])


def load_dataset(inputs):
    """Lit toutes les configs et renvoie la liste (config, nom_image, chemin_complet)."""
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.json")))
        elif p.is_file():
            files.append(p)
        else:
            print(f"[WARN] Introuvable : {item}", file=sys.stderr)

    entries = []
    for cfg in files:
        try:
            with open(cfg, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[ERREUR] {cfg} : {e}", file=sys.stderr)
            continue
        img = data.get(KEY_IMG)
        if not img:
            continue
        entries.append({
            "config": str(cfg),
            "image": Path(img).name,
            "full_path": str(Path(data.get(KEY_DIR, "")) / img),
        })
    return files, entries


def fmt_date(s):
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]} {s[9:11]}:{s[11:13]}:{s[13:15]} UTC"


def check(image, entries):
    name = Path(image).name
    meta = parse_enmap(name)

    exact = [e for e in entries if e["image"] == name]

    same_acq = []
    if meta:
        key = acquisition_key(meta)
        for e in entries:
            m = parse_enmap(e["image"])
            if m and acquisition_key(m) == key and e["image"] != name:
                same_acq.append((e, m))

    print("=" * 80)
    print(f"Image : {name}")
    if meta:
        print(f"  Acquisition : {fmt_date(meta['acq'])} | {meta['datatake']} | tuile {meta['tile']}"
              f" | {meta['level']} | {meta['version']} (traité le {fmt_date(meta['proc'])[:10]})")
    else:
        print("  [WARN] Nom non reconnu comme produit EnMAP : seule la comparaison exacte est faite.")

    if exact:
        print(f"\n  ✅ DÉJÀ DANS LE DATASET ({len(exact)} config(s)) :")
        for e in exact:
            print(f"     - {e['config']}")
    elif same_acq:
        print(f"\n  ⚠️  MÊME ACQUISITION déjà présente, mais avec une autre version/traitement :")
        for e, m in same_acq:
            print(f"     - {e['image']}")
            print(f"       {m['version']} (traité le {fmt_date(m['proc'])[:10]}) — config : {e['config']}")
        print("     → Il s'agit probablement d'un retraitement de la même scène.")
    else:
        print("\n  ❌ ABSENTE du dataset : nouvelle image.")

    return bool(exact)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", help="Dossier des configs JSON (ou un fichier .json)")
    ap.add_argument("images", nargs="+", help="Nom(s) ou chemin(s) d'image(s) à vérifier")
    args = ap.parse_args()

    files, entries = load_dataset([args.configs])
    if not files:
        sys.exit("Aucun fichier de config trouvé.")
    print(f"{len(entries)} image(s) référencée(s) dans {len(files)} config(s).")

    results = [check(img, entries) for img in args.images]
    print("=" * 80)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()