# Croisement pixels d'eau EnMAP × Naïades (Hub'Eau)

Script : `naiades_water_pixels_dataset.py`

Ce script construit un dataset de **pixels d'eau EnMAP** associés à des **mesures de qualité de l'eau** de terrain, issues de la base Naïades. Il interroge pour cela l'API Hub'Eau « Qualité des cours d'eau » (v2). Chaque ligne du dataset est un pixel d'eau. Elle contient son spectre et un vecteur de métriques : pH, conductivité, turbidité, MES, sulfates, fer et autres métaux, nutriments, chlorophylle…

---

## Principe

Pour chaque fichier de configuration (1 config = 1 image EnMAP) :

1. **Masque d'eau** : pixels de classe 2 (`water`) dans `QualityClasses_mask`, sans nuage, brume, cirrus, ombre de nuage ni neige.
2. **Stations de l'emprise** : récupération des stations Naïades situées dans l'emprise de l'image, convertie en WGS84 (endpoint `station_pc`, filtre `bbox`).
3. **Appariement station ↔ pixels** :
   - la station doit se trouver à moins de `DIST_ACCROCHE_MAX_M` d'un pixel d'eau ;
   - on lui associe les pixels d'eau du **même objet d'eau** (composante connexe du masque) situés dans un rayon de `RAYON_COURS_EAU_M` (cours d'eau) ou de `RAYON_PLAN_EAU_M` (plan d'eau) ;
   - un pixel proche de plusieurs stations est attribué à la plus proche.
4. **Analyses** : téléchargement des analyses physico-chimiques des stations retenues, sur une fenêtre de ± `DELTA_JOURS_MAX` jours autour de la date d'acquisition (endpoint `analyse_pc`).
5. **Sélection** : pour chaque station et chaque métrique, le script garde la mesure la plus proche dans le temps (ou la médiane sur la fenêtre).
6. **Dataset** : chaque pixel reçoit les valeurs de sa station, plus son spectre lu dans l'image lissée.

---

## Installation

### Environnement

```bash
conda create -n miware-water -c conda-forge python=3.11 numpy pandas scipy requests rasterio pyproj -y
conda activate miware-water
```

ou avec pip :

```bash
python3 -m venv .venv-water
source .venv-water/bin/activate
pip install numpy pandas scipy requests rasterio pyproj
```

### Dépendances du package `utils`

Le script importe `load_config`, `read_mask` et `read_wavelengths_from_csv` depuis `biodiversity_src/utils`. Ce package charge tous ses sous-modules à l'import. Il faut donc aussi installer leurs dépendances, même si le script ne s'en sert pas :

```bash
pip install xgboost scikit-learn matplotlib
```

Pour lister toutes les bibliothèques importées par `utils` :

```bash
grep -rhE "^\s*(import|from) [a-zA-Z_]+" biodiversity_src/utils/ \
  | sed -E 's/^\s*(import|from) ([a-zA-Z_]+).*/\2/' | sort -u
```

### Arborescence attendue

```
Python_code/
├── biodiversity_src/
│   └── utils/
├── configs/NEW/*.json
└── <dossier_du_script>/
    └── naiades_water_pixels_dataset.py
```

Le script ajoute lui-même `Python_code/` et `Python_code/biodiversity_src/` aux chemins d'import.

---

## Entrées

### Fichiers de configuration

Le script lit tous les `*.json` de `CONFIGS_DIR`. Clés utilisées :

| Clé | Contenu |
|---|---|
| `Path_data` | Dossier du produit EnMAP L2A |
| `Path_res` | Dossier de résultats de l'image |
| `QualityClasses_mask` | Masque scène (0 unclassified, 1 land, 2 water, 3 no data) |
| `Cloud_mask`, `Haze_mask`, `Cirrus_mask`, `CloudShadow_mask`, `Snow_mask` | Masques qualité EnMAP |
| `TestFlags_mask` | Utilisé seulement si `UTILISER_TESTFLAGS = True` |
| `date_acquisition` *(optionnel)* | `"AAAA-MM-JJ"`, prioritaire sur la détection automatique |

### Fichiers produits en amont par le pipeline

Dans `Path_res` :

- `image_hyperspectrale_cleanbands_smooth.tif` (à défaut : `image_hyperspectrale_cleanbands.tif`)
- `enmap_clean_bands_full.csv` (longueurs d'onde)

### Date d'acquisition

Le script la cherche dans cet ordre :

1. la clé `date_acquisition` du JSON ;
2. la balise `startTime` du `METADATA.XML` du produit L2A ;
3. la première date du nom du produit (`ENMAP01-____L2A-DT..._AAAAMMJJTHHMMSSZ_...`).

---

## Lancement

```bash
conda activate miware-water
cd Python_code/<dossier_du_script>
python naiades_water_pixels_dataset.py
```

Une image en erreur n'arrête pas le traitement. Les images en échec sont listées à la fin.

---

## Sorties

### Par image : `Path_res/Water_quality/`

| Fichier | Contenu |
|---|---|
| `water_pixels_quality.csv` | **Dataset principal** : 1 ligne par pixel, métadonnées + métriques + écarts en jours |
| `water_pixels_quality.npz` | `X` (spectres), `Y` (métriques), `Y_dt_jours`, `metric_names`, `wavelengths`, `rows`, `cols`, `lon`, `lat`, `code_station` |
| `naiades_stations.csv` | Stations de l'emprise et leur statut (`apparie`, `pas_d_eau_proche`, `hors_image`) |
| `naiades_analyses_brutes.csv` | Analyses téléchargées, format long (traçabilité) |
| `naiades_mesures_par_station.csv` | Valeur retenue par station et par métrique, avec écart en jours, nombre de mesures, censure et unité |
| `water_pixels_station_id.tif` | Pixels retenus (valeur = `id_raster` de la station, 0 = aucun), pour contrôle dans QGIS |
| `metriques_metadata.json` | Pour chaque colonne : code SANDRE, libellé, fraction, unité(s) |

### Global : `GLOBAL_OUT_DIR`

| Fichier | Contenu |
|---|---|
| `water_pixels_quality_ALL.csv` | Concaténation de toutes les images |
| `water_pixels_quality_ALL.npz` | Idem en NPZ (produit seulement si toutes les images ont les mêmes bandes) |
| `metriques_metadata.json` | Métadonnées de toutes les métriques |
| `cache_hubeau/` | Cache des réponses de l'API |

### Colonnes du dataset

- **Position** : `image_id`, `date_acquisition`, `row`, `col`, `x`, `y` (CRS de l'image), `lon`, `lat`
- **Station** : `code_station`, `libelle_station`, `nom_cours_eau`, `type_entite_hydro` (`1` plan d'eau, `2` cours d'eau), `dist_station_m` (distance pixel–station), `dist_station_eau_m` (distance station–eau la plus proche)
- **Pureté** : `n_voisins_eau` (0 à 8). 8 = pixel entouré d'eau, une valeur faible signale un pixel de berge probablement mélangé avec la terre
- **Métriques** : une colonne par paramètre et par fraction. Pas de suffixe pour l'eau brute, `_dissous` pour la phase aqueuse (ex. `Fe`, `Fe_dissous`)
- **Écarts temporels** : `<métrique>__dt_jours` = date de prélèvement − date d'acquisition

---

## Paramètres principaux

À modifier en haut du script :

| Paramètre | Défaut | Rôle |
|---|---|---|
| `CONFIGS_DIR` | `.../configs/NEW` | Dossier des configs |
| `GLOBAL_OUT_DIR` | `.../Water_quality_dataset` | Sorties globales |
| `DELTA_JOURS_MAX` | `15` | Fenêtre temporelle ± jours |
| `AGREGATION_TEMPORELLE` | `"plus_proche"` | ou `"mediane"` |
| `DIST_ACCROCHE_MAX_M` | `90` | Distance max station → pixel d'eau |
| `RAYON_COURS_EAU_M` | `120` | Rayon d'association, cours d'eau |
| `RAYON_PLAN_EAU_M` | `300` | Rayon d'association, plan d'eau |
| `N_EROSION_EAU` | `0` | Érosion du masque d'eau (retire les berges, mais aussi les rivières étroites) |
| `UTILISER_TESTFLAGS` | `False` | Utiliser le masque TestFlags |
| `QUALIFICATIONS_ACCEPTEES` | `{"1"}` | Mesures qualifiées « Correcte » uniquement |
| `TRAITEMENT_CENSURE` | `"moitie"` | Valeurs < LD / < LQ : `"moitie"`, `"limite"` ou `"nan"` |
| `GARDER_PIXELS_SANS_MESURE` | `False` | Garder les pixels retenus sans mesure dans la fenêtre |
| `FORCER_TELECHARGEMENT` | `False` | Ignorer le cache et réinterroger l'API |
| `METRIQUES` | ~38 codes SANDRE | Paramètres à télécharger (code → nom de colonne) |

---

## Points d'attention

- **Résolution 30 m** : la plupart des stations Naïades sont sur de petits cours d'eau, invisibles à 30 m (statut `pas_d_eau_proche`). Les correspondances viennent surtout des étangs, des retenues, des grandes rivières et des canaux.
- **Pixels mixtes** : filtrer sur `n_voisins_eau` (par exemple ≥ 6) pour des spectres d'eau plus purs.
- **Décalage temporel** : le pH, l'oxygène, la température, la turbidité et la chlorophylle varient en quelques jours, les métaux et les sulfates plus lentement. Filtrer par métrique avec les colonnes `__dt_jours`.
- **Unités** : un même paramètre peut avoir plusieurs unités selon les laboratoires (ex. phosphore total en `mg(P)/L` ou `mg/L`). Un avertissement s'affiche dans ce cas, et le détail est dans `metriques_metadata.json`.
- **Correction atmosphérique** : vérifier le mode de traitement des produits L2A (terre, eau ou combiné). Il détermine ce que représentent les réflectances des pixels d'eau.
- **API Hub'Eau** : 20 000 résultats maximum par requête. Le script découpe automatiquement les requêtes trop grosses et met les réponses en cache.

---

## Source des données

Naïades, via l'API Hub'Eau « Qualité des cours d'eau » v2 : https://hubeau.eaufrance.fr/page/api-qualite-cours-deau
