"""
Construction du masque de validité d'une scène EnMAP.

Sortie : enmap_valid_mask (tableau booléen 2D)
    True  (1) : pixel exploitable
    False (0) : pixel à exclure

Conventions des masques d'entrée EnMAP :
    - masques cloud / haze / cirrus / cloudshadow / snow / testflags :
      1 (ou != 0) = problème -> pixel exclu ; 0 = OK
    - masque scène (QualityClasses) :
      0 unclassified, 1 land, 2 water, 3 no data
"""

import json
import logging
from pathlib import Path

import numpy as np
import rasterio

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Paramètres
# --------------------------------------------------------------------------
CONFIG_PATH = Path(
    "/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/All_configs/"
    "Salsigne_2026-03_2.json"
)

# Classes du masque scène considérées comme valides.
# (1,)   -> terre uniquement (comportement de l'ancien script)
# (1, 2) -> terre + eau (nécessaire pour cartographier l'eau)
VALID_SCENE_CLASSES = (1, 2)

# Masques "défauts" : nom lisible -> clé dans le fichier de config.
# Un pixel est exclu dès qu'un de ces masques est != 0.
DEFECT_MASK_KEYS = {
    "cloud": "Cloud_mask",
    "haze": "Haze_mask",
    "cirrus": "Cirrus_mask",
    "cloudshadow": "CloudShadow_mask",
    "snow": "Snow_mask",
    "testflags": "TestFlags_mask",
}
SCENE_MASK_KEY = "QualityClasses_mask"

# Écrire le masque final en GeoTIFF ? (None pour ne rien écrire)
OUTPUT_NAME = "enmap_valid_mask.tif"


# --------------------------------------------------------------------------
# Lecture
# --------------------------------------------------------------------------
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_mask(mask_path):
    """Lit la bande 1 d'un raster et renvoie (tableau, profil rasterio)."""
    mask_path = Path(mask_path)
    if not mask_path.exists():
        raise FileNotFoundError(f"Masque introuvable : {mask_path}")
    with rasterio.open(mask_path) as src:
        return src.read(1), src.profile


def check_same_grid(ref_profile, profile, name):
    """Vérifie que deux rasters partagent la même grille (taille, CRS, transform)."""
    for key in ("width", "height", "crs", "transform"):
        if ref_profile.get(key) != profile.get(key):
            raise ValueError(
                f"Masque '{name}' incompatible : {key} = {profile.get(key)} "
                f"au lieu de {ref_profile.get(key)}"
            )


def load_enmap_masks(config_site):
    """Charge le masque scène et tous les masques défauts depuis la config."""
    data_dir = Path(config_site["Path_data"])

    scene_mask, ref_profile = read_mask(data_dir / config_site[SCENE_MASK_KEY])

    defect_masks = {}
    for name, key in DEFECT_MASK_KEYS.items():
        arr, profile = read_mask(data_dir / config_site[key])
        check_same_grid(ref_profile, profile, name)
        defect_masks[name] = arr

    return scene_mask, defect_masks, ref_profile


# --------------------------------------------------------------------------
# Calcul
# --------------------------------------------------------------------------
def build_enmap_valid_mask(scene_mask, defect_masks, valid_scene_classes=VALID_SCENE_CLASSES):
    """
    Renvoie un tableau booléen : True = pixel exploitable.

    Un pixel est valide si :
      - sa classe scène est dans `valid_scene_classes`
      - ET tous les masques défauts valent 0
    """
    valid = np.isin(scene_mask, valid_scene_classes)
    for mask in defect_masks.values():
        valid &= (mask == 0)
    return valid


def log_mask_stats(scene_mask, defect_masks, valid_mask):
    """Affiche la part de pixels exclus par chaque cause (utile pour diagnostiquer)."""
    n = valid_mask.size
    log.info("Pixels totaux : %d", n)
    for cls, label in [(0, "unclassified"), (1, "land"), (2, "water"), (3, "no data")]:
        log.info("  scène %-12s : %6.2f %%", label, 100 * np.mean(scene_mask == cls))
    for name, mask in defect_masks.items():
        log.info("  %-12s != 0 : %6.2f %%", name, 100 * np.mean(mask != 0))
    log.info("Pixels valides : %d (%.2f %%)", valid_mask.sum(), 100 * valid_mask.mean())


# --------------------------------------------------------------------------
# Écriture
# --------------------------------------------------------------------------
def save_mask(valid_mask, ref_profile, out_path):
    """Écrit le masque en GeoTIFF uint8 (1 = valide, 0 = exclu)."""
    profile = ref_profile.copy()
    profile.update(driver="GTiff", dtype="uint8", count=1, nodata=None, compress="deflate")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(valid_mask.astype(np.uint8), 1)
    log.info("Masque écrit : %s", out_path)


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def main(config_path=CONFIG_PATH):
    config_site = load_config(config_path)
    scene_mask, defect_masks, ref_profile = load_enmap_masks(config_site)

    enmap_valid_mask = build_enmap_valid_mask(scene_mask, defect_masks)
    log_mask_stats(scene_mask, defect_masks, enmap_valid_mask)

    if OUTPUT_NAME:
        save_mask(enmap_valid_mask, ref_profile, Path(config_site["Path_data"]) / OUTPUT_NAME)

    return enmap_valid_mask, ref_profile


if __name__ == "__main__":
    enmap_valid_mask, ref_profile = main()