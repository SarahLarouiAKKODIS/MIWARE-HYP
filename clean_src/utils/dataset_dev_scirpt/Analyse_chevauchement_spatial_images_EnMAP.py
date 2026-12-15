
import json
import re
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import xml.etree.ElementTree as ET

import pandas as pd
from shapely.geometry import Polygon
from shapely.ops import transform
from pyproj import Transformer


# ============================================================
# CONFIGURATION
# ============================================================

# Dossier contenant les fichiers JSON de configuration
CONFIG_DIR = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/All_configs")

# Dossier de sortie
OUTPUT_DIR = CONFIG_DIR / "resultats_analyse"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Seuil de chevauchement :
# 0.80 = au moins 80 % de la plus petite image est recouverte
OVERLAP_THRESHOLD = 0.80

# Projection métrique adaptée aux calculs de surfaces
TRANSFORMER = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:6933",
    always_xy=True
)


# ============================================================
# OUTILS XML
# ============================================================

def local_tag(element):
    """Retire un éventuel namespace XML du nom de balise."""
    return element.tag.split("}")[-1]


def find_child(parent, tag_name):
    """Recherche un enfant direct sans dépendre des namespaces."""
    if parent is None:
        return None

    for child in parent:
        if local_tag(child) == tag_name:
            return child

    return None


def get_text(parent, tag_name):
    element = find_child(parent, tag_name)

    if element is not None and element.text:
        return element.text.strip()

    return None


def extract_metadata(xml_path):
    """
    Extrait la date d'acquisition et l'emprise géographique
    depuis les métadonnées XML EnMAP.
    """

    if xml_path is None or not xml_path.exists():
        return None, None, "XML introuvable"

    try:
        root = ET.parse(xml_path).getroot()

        # Recherche de la section base
        base = next(
            (e for e in root.iter() if local_tag(e) == "base"),
            None
        )

        if base is None:
            return None, None, "Section base introuvable"

        # ----------------------------------------------------
        # Date d'acquisition
        # ----------------------------------------------------

        temporal = find_child(base, "temporalCoverage")
        start_time = get_text(temporal, "startTime")

        if start_time:
            acquisition_datetime = pd.to_datetime(
                start_time, utc=True
            )
            acquisition_date = acquisition_datetime.strftime("%Y-%m-%d")
        else:
            acquisition_datetime = None
            acquisition_date = None

        # ----------------------------------------------------
        # Emprise géographique
        # ----------------------------------------------------

        spatial = find_child(base, "spatialCoverage")
        bounding_polygon = find_child(spatial, "boundingPolygon")

        if bounding_polygon is None:
            return acquisition_date, None, "Emprise XML introuvable"

        coordinates = {}

        for point in bounding_polygon:
            if local_tag(point) != "point":
                continue

            frame = get_text(point, "frame")
            latitude = get_text(point, "latitude")
            longitude = get_text(point, "longitude")

            if frame and latitude and longitude:
                coordinates[frame.lower()] = (
                    float(longitude),
                    float(latitude)
                )

        required_frames = [
            "upper_left",
            "upper_right",
            "lower_right",
            "lower_left"
        ]

        if not all(frame in coordinates for frame in required_frames):
            return acquisition_date, None, "Coordonnées XML incomplètes"

        polygon = Polygon([
            coordinates[frame] for frame in required_frames
        ])

        if not polygon.is_valid:
            polygon = polygon.buffer(0)

        if polygon.is_empty:
            return acquisition_date, None, "Emprise géographique invalide"

        # Conversion en projection métrique pour les surfaces
        polygon_metric = transform(
            TRANSFORMER.transform,
            polygon
        )

        return acquisition_date, polygon_metric, None

    except Exception as e:
        return None, None, f"Erreur XML : {e}"


# ============================================================
# RESOLUTION DES CHEMINS
# ============================================================

def resolve_path(value, search_directories):
    """Résout un chemin absolu ou relatif."""

    if not value:
        return None

    path = Path(value).expanduser()

    if path.is_absolute():
        return path

    for directory in search_directories:
        candidate = directory / path

        if candidate.exists():
            return candidate.resolve()

    # Retourne le premier chemin candidat même s'il n'existe pas
    return (search_directories[0] / path).resolve()


# ============================================================
# LECTURE DES CONFIGURATIONS JSON
# ============================================================

def read_configurations():

    records = []

    config_files = list(CONFIG_DIR.rglob("*.json"))

    print(f"{len(config_files)} fichiers JSON trouvés.")

    for config_file in config_files:

        try:
            with open(config_file, "r", encoding="utf-8") as f:
                config = json.load(f)

            path_data = config.get("Path_data")
            image_name = config.get("image_hyp")
            xml_name = config.get("xml_path")

            if not image_name:
                print(f"[IGNORÉ] image_hyp absent : {config_file}")
                continue

            search_directories = [config_file.parent]

            if path_data:
                path_data_path = Path(path_data).expanduser()

                if not path_data_path.is_absolute():
                    path_data_path = config_file.parent / path_data_path

                search_directories.insert(0, path_data_path)

            image_path = resolve_path(
                image_name,
                search_directories
            )

            xml_path = resolve_path(
                xml_name,
                search_directories
            )

            records.append({
                "config": str(config_file.resolve()),
                "image_name": Path(image_name).name,
                "image_path": str(image_path),
                "xml_path": str(xml_path) if xml_path else None
            })

        except Exception as e:
            print(f"[ERREUR JSON] {config_file} : {e}")

    return records


# ============================================================
# EXTRACTION DES METADONNEES DE TOUTES LES IMAGES
# ============================================================

def build_inventory(records):

    inventory = []

    for record in records:

        xml_path = (
            Path(record["xml_path"])
            if record["xml_path"]
            else None
        )

        date, polygon, error = extract_metadata(xml_path)

        inventory.append({
            **record,
            "date_acquisition": date,
            "polygon": polygon,
            "surface_km2": (
                polygon.area / 1_000_000
                if polygon is not None else None
            ),
            "metadata_error": error
        })

    return inventory


# ============================================================
# DETECTION DES DOUBLONS
# ============================================================

def get_product_identifier(filename):
    """
    Identifie les produits EnMAP en ignorant la date de génération.
    """
    pattern = (
        r"(ENMAP01-____L2A-"
        r"DT\d+_"
        r"\d{8}T\d{6}Z_"
        r"\d+_"
        r"V\d+)"
    )

    match = re.search(pattern, filename, re.IGNORECASE)

    return match.group(1) if match else None


def detect_duplicates(inventory):

    duplicates = []

    def add_duplicate(group, duplicate_type, identifier):
        """Ajoute un groupe de doublons au résultat."""

        duplicates.append({
            "type_doublon": duplicate_type,
            "identifiant": identifier,
            "nombre_images": len(group),
            "noms_images": " ; ".join(
                image["image_name"] for image in group
            ),
            "dates_acquisition": " ; ".join(
                str(image["date_acquisition"]) for image in group
            ),
            "configurations": " ; ".join(
                image["config"] for image in group
            )
        })

    # 1. Doublons par chemin d'accès
    groups_path = defaultdict(list)

    for image in inventory:
        groups_path[image["image_path"]].append(image)

    for path, group in groups_path.items():
        if len(group) > 1:
            add_duplicate(
                group,
                "meme_chemin",
                path
            )

    # 2. Doublons par nom de fichier
    groups_name = defaultdict(list)

    for image in inventory:
        groups_name[image["image_name"].lower()].append(image)

    for name, group in groups_name.items():
        if len(group) > 1:
            add_duplicate(
                group,
                "meme_nom",
                name
            )

    # 3. Doublons de produits EnMAP
    # Même identifiant de produit, mais génération différente
    groups_product = defaultdict(list)

    for image in inventory:
        identifier = get_product_identifier(image["image_name"])

        if identifier:
            groups_product[identifier].append(image)

    for identifier, group in groups_product.items():

        # Plusieurs noms de fichiers distincts sont nécessaires
        if len(group) > 1 and len({
            image["image_name"].lower() for image in group
        }) > 1:

            add_duplicate(
                group,
                "meme_produit_generation_differente",
                identifier
            )

    return duplicates



# ============================================================
# DETECTION DES CHEVAUCHEMENTS
# ============================================================

def detect_overlaps(inventory):

    valid_images = [
        image for image in inventory
        if image["polygon"] is not None
    ]

    overlaps = []

    for image_a, image_b in combinations(valid_images, 2):

        polygon_a = image_a["polygon"]
        polygon_b = image_b["polygon"]

        if not polygon_a.intersects(polygon_b):
            continue

        intersection = polygon_a.intersection(polygon_b).area

        if intersection <= 0:
            continue

        area_a = polygon_a.area
        area_b = polygon_b.area

        # Pourcentage de A recouvert par B
        overlap_a = intersection / area_a

        # Pourcentage de B recouvert par A
        overlap_b = intersection / area_b

        # Pourcentage de la plus petite image recouverte
        overlap_smaller = intersection / min(area_a, area_b)

        # Intersection over Union
        iou = intersection / (
            area_a + area_b - intersection
        )

        # On conserve uniquement les chevauchements importants
        if overlap_smaller < OVERLAP_THRESHOLD:
            continue

        date_a = image_a["date_acquisition"]
        date_b = image_b["date_acquisition"]

        if date_a and date_b:
            different_dates = date_a != date_b

            date_a_dt = pd.to_datetime(date_a)
            date_b_dt = pd.to_datetime(date_b)

            days_between = abs((date_b_dt - date_a_dt).days)
        else:
            different_dates = None
            days_between = None

        overlaps.append({
            "image_1": image_a["image_name"],
            "date_1": date_a,
            "image_2": image_b["image_name"],
            "date_2": date_b,
            "chevauchement_image_1_pct": round(overlap_a * 100, 2),
            "chevauchement_image_2_pct": round(overlap_b * 100, 2),
            "recouvrement_plus_petite_image_pct": round(
                overlap_smaller * 100, 2
            ),
            "IoU_pct": round(iou * 100, 2),
            "surface_intersection_km2": round(
                intersection / 1_000_000, 3
            ),
            "dates_differentes": different_dates,
            "ecart_dates_jours": days_between,
            "config_1": image_a["config"],
            "config_2": image_b["config"]
        })

    return overlaps


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

if __name__ == "__main__":

    print("\nLecture des configurations...")
    records = read_configurations()

    print("Extraction des dates et emprises XML...")
    inventory = build_inventory(records)

    print("Recherche des doublons...")
    duplicates = detect_duplicates(inventory)

    print("Recherche des chevauchements...")
    overlaps = detect_overlaps(inventory)

    # --------------------------------------------------------
    # Export de l'inventaire
    # --------------------------------------------------------

    inventory_df = pd.DataFrame([
        {
            "image_name": img["image_name"],
            "image_path": img["image_path"],
            "xml_path": img["xml_path"],
            "date_acquisition": img["date_acquisition"],
            "surface_km2": img["surface_km2"],
            "metadata_error": img["metadata_error"],
            "config": img["config"]
        }
        for img in inventory
    ])

    inventory_df.to_csv(
        OUTPUT_DIR / "inventaire_images.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Export des doublons
    # --------------------------------------------------------

    duplicates_df = pd.DataFrame(duplicates)

    duplicates_df.to_csv(
        OUTPUT_DIR / "doublons_images.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Export des chevauchements
    # --------------------------------------------------------

    overlaps_df = pd.DataFrame(overlaps)

    overlaps_df.to_csv(
        OUTPUT_DIR / "chevauchements_images.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print("\n========== BILAN ==========")
    print(f"Configurations analysées : {len(records)}")
    print(f"Images avec date : {inventory_df['date_acquisition'].notna().sum()}")
    print(f"Images avec emprise : {sum(i['polygon'] is not None for i in inventory)}")
    print(f"Groupes de doublons : {len(duplicates)}")
    print(f"Paires avec chevauchement important : {len(overlaps)}")

    if overlaps:
        different = sum(
            1 for o in overlaps
            if o["dates_differentes"] is True
        )
        print(f"Paires avec dates différentes : {different}")

    print(f"\nRésultats enregistrés dans : {OUTPUT_DIR}")
