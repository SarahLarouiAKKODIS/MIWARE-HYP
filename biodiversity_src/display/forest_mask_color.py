from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_TIF = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/Results/Salsigne_2025-11_2/Forest/mask_foret_classes.tif")
OUTPUT_TIF = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/Results/Salsigne_2025-11_2/Forest/masque_colore.tif")
OUTPUT_PNG = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/Results/Salsigne_2025-11_2/Forest/masque_colore_legende.png")

CLASS_MAP = {
    "Sapin, épicéa": 1,
    "Châtaignier": 2,
    "Chênes décidus": 3,
    "Chênes sempervirents": 4,
    "Conifères": 5,
    "Douglas": 6,
    "Feuillus": 7,
    "Hêtre": 8,
    "Mixte": 9,
    "NC": 10,
    "NR": 11,
    "Peuplier": 12,
    "Pin autre": 13,
    "Pin d'Alep": 14,
    "Pin laricio, pin noir": 15,
    "Pin sylvestre": 16,
    "Pins mélangés": 17,
    "Pin maritime": 18,
    "Pin à crochets, pin cembro": 19,
    "Mélèze": 20,
    "Robinier": 21,
}

# Couleurs RGB (une par classe)
COLORS = {
    1: (0, 100, 0),       # Sapin, épicéa
    2: (160, 82, 45),     # Châtaignier
    3: (34, 139, 34),     # Chênes décidus
    4: (107, 142, 35),    # Chênes sempervirents
    5: (0, 128, 128),     # Conifères
    6: (46, 139, 87),     # Douglas
    7: (144, 238, 144),   # Feuillus
    8: (50, 205, 50),     # Hêtre
    9: (218, 165, 32),    # Mixte
    10: (190, 190, 190),  # NC
    11: (100, 100, 100),  # NR
    12: (255, 182, 193),  # Peuplier
    13: (205, 133, 63),   # Pin autre
    14: (255, 140, 0),    # Pin d'Alep
    15: (139, 69, 19),    # Pin laricio, pin noir
    16: (70, 130, 180),   # Pin sylvestre
    17: (138, 43, 226),   # Pins mélangés
    18: (30, 144, 255),   # Pin maritime
    19: (75, 0, 130),     # Pin à crochets, pin cembro
    20: (255, 215, 0),    # Mélèze
    21: (220, 20, 60),    # Robinier
}

# ============================================================
# LECTURE DU MASQUE
# ============================================================

with rasterio.open(INPUT_TIF) as src:
    mask = src.read(1)
    valid = src.read_masks(1) > 0
    profile = src.profile.copy()

print("Classes présentes :", np.unique(mask[valid]))

# ============================================================
# CONVERSION EN RGB
# ============================================================

height, width = mask.shape

rgb = np.full((3, height, width), 255, dtype=np.uint8)

for class_id, color in COLORS.items():
    pixels = (mask == class_id) & valid

    for band in range(3):
        rgb[band, pixels] = color[band]

# ============================================================
# SAUVEGARDE GEOTIFF RGB
# ============================================================

profile.update(
    driver="GTiff",
    count=3,
    dtype="uint8",
    photometric="RGB",
    compress="lzw",
    nodata=None,
)

with rasterio.open(OUTPUT_TIF, "w", **profile) as dst:
    dst.write(rgb)
    dst.colorinterp = (
        rasterio.enums.ColorInterp.red,
        rasterio.enums.ColorInterp.green,
        rasterio.enums.ColorInterp.blue,
    )

print(f"GeoTIFF créé : {OUTPUT_TIF}")

# ============================================================
# AFFICHAGE + LEGENDE
# ============================================================

fig, ax = plt.subplots(figsize=(15, 10))

ax.imshow(np.moveaxis(rgb, 0, -1))
ax.set_title("Cartographie des essences forestières", fontsize=16)
ax.axis("off")

# Uniquement les classes présentes dans le masque
present_ids = set(np.unique(mask[valid]).tolist())

legend_items = [
    Patch(
        facecolor=np.array(COLORS[class_id]) / 255,
        label=name,
    )
    for name, class_id in CLASS_MAP.items()
    if class_id in present_ids
]

ax.legend(
    handles=legend_items,
    title="Essences forestières",
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    fontsize=10,
    title_fontsize=11,
    frameon=False,
)

plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
plt.show()

print(f"PNG créé : {OUTPUT_PNG}")