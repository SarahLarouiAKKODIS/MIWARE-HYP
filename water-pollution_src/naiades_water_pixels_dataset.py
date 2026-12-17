#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Croisement des pixels d'eau EnMAP avec la base Naïades
(Hub'Eau « Qualité des cours d'eau », API v2 : https://hubeau.eaufrance.fr/api/v2/qualite_rivieres)

Pour chaque fichier de config (1 config = 1 image EnMAP) :
  1. masque des pixels d'eau = QualityClasses == 2 ET pas de nuage / brume / cirrus / ombre / neige
  2. emprise de l'image en WGS84 -> stations Naïades de l'emprise (endpoint station_pc, filtre bbox)
  3. appariement station <-> pixels d'eau :
       - la station doit être à moins de DIST_ACCROCHE_MAX_M d'un pixel d'eau ("accroche")
       - on lui associe les pixels d'eau du MÊME objet d'eau (composante connexe du masque)
         situés à moins de RAYON_COURS_EAU_M (cours d'eau) ou RAYON_PLAN_EAU_M (plan d'eau)
       - un pixel candidat pour plusieurs stations est attribué à la plus proche
  4. analyses physico-chimiques (endpoint analyse_pc) des stations appariées,
     dans une fenêtre de ± DELTA_JOURS_MAX jours autour de la date d'acquisition
  5. par station et par métrique : valeur la plus proche dans le temps (ou médiane sur la fenêtre)
  6. dataset final : 1 ligne = 1 pixel d'eau, colonnes = métriques de qualité
     (+ écart en jours image/prélèvement pour chaque métrique, + spectre dans le .npz)

Sorties par image (Path_res / "Water_quality") :
  - naiades_stations.csv             stations de l'emprise + statut d'appariement
  - naiades_analyses_brutes.csv      analyses téléchargées (format long, traçabilité)
  - naiades_mesures_par_station.csv  valeur retenue par station x métrique (format long)
  - water_pixels_quality.csv         dataset pixels x métriques (format large)
  - water_pixels_quality.npz         X = spectres, Y = métriques, Y_dt = écarts en jours, + métadonnées
  - water_pixels_station_id.tif      pixels appariés (valeur = id_raster de la station, 0 = rien) -> QGIS
  - metriques_metadata.json          colonne -> code SANDRE, libellé, fraction, unité(s)
Sortie globale (GLOBAL_OUT_DIR) : concaténation de toutes les images + cache des requêtes Hub'Eau.

Dépendances : numpy, pandas, requests, rasterio, pyproj, scipy
"""

import hashlib
import json
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "biodiversity_src"))

from utils import load_config, read_mask, read_wavelengths_from_csv


# ============================================================
# 0) PARAMÈTRES
# ============================================================

CONFIGS_DIR = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/All_configs")
GLOBAL_OUT_DIR = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Water_quality_dataset")

# --- Fenêtre temporelle image <-> prélèvement
DELTA_JOURS_MAX = 15                 # ± jours autour de la date d'acquisition
AGREGATION_TEMPORELLE = "plus_proche"  # "plus_proche" ou "mediane" (sur toute la fenêtre)

# --- Appariement spatial (pixels EnMAP = 30 m)
DIST_ACCROCHE_MAX_M = 90.0   # distance max station -> pixel d'eau le plus proche
RAYON_COURS_EAU_M = 120.0    # pixels associés à une station de cours d'eau
RAYON_PLAN_EAU_M = 300.0     # pixels associés à une station de plan d'eau (lac, étang, retenue)
TYPE_ENTITE_PLAN_EAU = "1"   # type_entite_hydro Naïades : "1" = plan d'eau, "2" = cours d'eau
CONNEXITE_8 = True           # composantes connexes du masque d'eau en 8-connexité
N_EROSION_EAU = 0            # >0 : érode le masque d'eau (retire les pixels mixtes de berge)
                             # attention : à 30 m, une érosion fait disparaître les rivières étroites

# --- Masques EnMAP
CODE_EAU_SCENE = 2           # QualityClasses : 0 unclassified, 1 land, 2 water, 3 no data
UTILISER_TESTFLAGS = False   # le masque TestFlags n'est pas binaire nuage/clair : désactivé par défaut

# --- Contrôle qualité des données Naïades
QUALIFICATIONS_ACCEPTEES = {"1"}         # 1 Correcte | 0 non définissable, 2 incorrecte, 3 incertaine, 4 non qualifiée
CODES_REMARQUE_EXCLUS = {"0"}            # 0 = analyse non faite
CODES_REMARQUE_CENSURE = {"2", "7", "10"}  # 2 < LD, 7 traces, 10 < LQ (resultat = la limite)
TRAITEMENT_CENSURE = "moitie"            # "moitie" (limite/2), "limite" (valeur brute) ou "nan" (exclure)
GARDER_PIXELS_SANS_MESURE = False        # garder les pixels appariés mais sans aucune mesure dans la fenêtre

FORCER_TELECHARGEMENT = False            # True : ignore le cache local des requêtes Hub'Eau

# --- Dataset global : deux bandes de deux images sont considérées identiques si leurs
#     longueurs d'onde diffèrent de moins de TOLERANCE_BANDES_NM (écart entre bandes EnMAP : ~6-12 nm)
TOLERANCE_BANDES_NM = 2.0

# --- Métriques Naïades (code SANDRE -> nom court de colonne). Codes vérifiés sur l'API v2.
METRIQUES = {
    # Physico-chimie générale
    "1301": "temp_eau",          # Température de l'eau (°C)
    "1302": "pH",                # pH
    "1303": "conductivite_25C",  # Conductivité à 25 °C (µS/cm)
    "1295": "turbidite",         # Turbidité Formazine néphélométrique (NFU)
    "1305": "MES",               # Matières en suspension (mg/L)
    "1332": "secchi",            # Transparence au disque de Secchi
    "1311": "O2_dissous",        # Oxygène dissous (mg O2/L)
    "1312": "O2_saturation",     # Taux de saturation en oxygène (%)
    "1313": "DBO5",
    "1314": "DCO",
    "1841": "carbone_org",       # Carbone organique (fraction 3 = COD, 23 = COT)
    # Nutriments
    "1335": "NH4",
    "1339": "NO2",
    "1340": "NO3",
    "1350": "P_total",
    "1433": "PO4",
    "1342": "silicates",
    # Pigments
    "1439": "chlorophylle_a",
    "1436": "pheopigments",
    # Ions majeurs / minéralisation
    "1338": "SO4",
    "1337": "Cl",
    "1374": "Ca",
    "1372": "Mg",
    "1375": "Na",
    "1367": "K",
    "1347": "TAC",
    # Métaux et métalloïdes
    "1393": "Fe",
    "1394": "Mn",
    "1370": "Al",
    "1383": "Zn",
    "1392": "Cu",
    "1382": "Pb",
    "1388": "Cd",
    "1386": "Ni",
    "1369": "As",
    "1387": "Hg",
    "1389": "Cr",
    "1380": "Sn",
}

# Fraction analysée -> suffixe de colonne. 23 = eau brute (pas de suffixe), 3 = phase aqueuse (dissous)
SUFFIXE_FRACTION = {"23": "", "3": "_dissous"}

HUBEAU_URL = "https://hubeau.eaufrance.fr/api/v2/qualite_rivieres"
HUBEAU_PAGE_SIZE = 5000
HUBEAU_PROFONDEUR_MAX = 20000   # page x size ne peut pas dépasser 20 000 résultats
TAILLE_LOT_STATIONS = 50        # nb de codes station par requête (limite API : 200 ; limite URL : 2083 car.)

CHAMPS_STATION = [
    "code_station", "libelle_station", "longitude", "latitude", "type_entite_hydro",
    "code_cours_eau", "nom_cours_eau", "libelle_commune", "code_departement", "date_arret",
]
CHAMPS_ANALYSE = [
    "code_station", "date_prelevement", "heure_prelevement", "code_parametre", "libelle_parametre",
    "code_fraction", "libelle_fraction", "resultat", "symbole_unite", "code_remarque",
    "code_qualification", "code_statut", "limite_quantification", "limite_detection", "code_operation",
]


# ============================================================
# 1) CLIENT HUB'EAU (pagination, reprises, cache disque)
# ============================================================

class TropDeResultats(Exception):
    """La requête dépasse la profondeur de pagination autorisée (20 000) : il faut la découper."""

    def __init__(self, count):
        super().__init__(f"{count} résultats > {HUBEAU_PROFONDEUR_MAX}")
        self.count = count


class HubEauClient:

    def __init__(self, cache_dir=None, page_size=HUBEAU_PAGE_SIZE, pause_s=0.2,
                 max_tentatives=5, timeout_s=120, forcer=False):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "MIWARE-HYP EnMAP x Naiades (recherche)"
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.page_size = page_size
        self.pause_s = pause_s
        self.max_tentatives = max_tentatives
        self.timeout_s = timeout_s
        self.forcer = forcer

    def _get(self, url, params=None):
        derniere_erreur = None
        for tentative in range(self.max_tentatives):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout_s)
            except requests.RequestException as e:
                derniere_erreur = e
            else:
                # Hub'Eau renvoie 206 (Partial Content) quand il reste des pages, 200 sinon
                if r.status_code in (200, 206):
                    return r.json()
                if r.status_code in (429, 500, 502, 503, 504):
                    derniere_erreur = RuntimeError(f"HTTP {r.status_code}")
                else:
                    raise RuntimeError(f"Hub'Eau HTTP {r.status_code} : {r.text[:300]}\nURL : {r.url}")
            time.sleep(2 ** tentative)
        raise RuntimeError(f"Hub'Eau injoignable après {self.max_tentatives} tentatives : {derniere_erreur}")

    def _cache_path(self, endpoint, params):
        if not self.cache_dir:
            return None
        key = json.dumps([endpoint, sorted(params.items())], ensure_ascii=False)
        return self.cache_dir / f"{endpoint}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"

    def fetch_all(self, endpoint, params):
        """Toutes les pages d'une requête -> liste de dicts. Lève TropDeResultats si > 20 000."""
        params = {k: (",".join(map(str, v)) if isinstance(v, (list, tuple, set)) else v)
                  for k, v in params.items()}
        cache = self._cache_path(endpoint, params)
        if cache and cache.exists() and not self.forcer:
            contenu = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(contenu, dict) and "trop_de_resultats" in contenu:
                raise TropDeResultats(contenu["trop_de_resultats"])
            return contenu

        page = self._get(f"{HUBEAU_URL}/{endpoint}", dict(params, size=self.page_size))
        count = page.get("count") or 0
        if count > HUBEAU_PROFONDEUR_MAX:
            if cache:
                cache.write_text(json.dumps({"trop_de_resultats": count}), encoding="utf-8")
            raise TropDeResultats(count)

        data = list(page.get("data") or [])
        next_url = page.get("next")
        while next_url:
            time.sleep(self.pause_s)
            page = self._get(next_url)
            data.extend(page.get("data") or [])
            next_url = page.get("next")

        if cache:
            cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data


def fetch_stations_bbox(client, bbox_wgs84):
    """Stations Naïades dont la position tombe dans la bbox (lon_min, lat_min, lon_max, lat_max)."""
    data = client.fetch_all("station_pc", {
        "bbox": ",".join(f"{v:.6f}" for v in bbox_wgs84),
        "fields": CHAMPS_STATION,
    })
    df = pd.DataFrame(data).reindex(columns=CHAMPS_STATION)
    df["code_station"] = df["code_station"].astype(str)
    df["type_entite_hydro"] = df["type_entite_hydro"].astype(str)
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    return df.dropna(subset=["longitude", "latitude"]).drop_duplicates("code_station").reset_index(drop=True)


def _fetch_analyses_rec(client, stations, params, d0, d1):
    query = {
        "code_station": stations,
        "code_parametre": params,
        "date_debut_prelevement": d0.strftime("%Y-%m-%d"),
        "date_fin_prelevement": d1.strftime("%Y-%m-%d"),
        "fields": CHAMPS_ANALYSE,
    }
    try:
        return client.fetch_all("analyse_pc", query)
    except TropDeResultats:
        # Découpage : d'abord par paramètres, puis par stations, puis par dates
        if len(params) > 1:
            m = len(params) // 2
            return (_fetch_analyses_rec(client, stations, params[:m], d0, d1)
                    + _fetch_analyses_rec(client, stations, params[m:], d0, d1))
        if len(stations) > 1:
            m = len(stations) // 2
            return (_fetch_analyses_rec(client, stations[:m], params, d0, d1)
                    + _fetch_analyses_rec(client, stations[m:], params, d0, d1))
        if (d1 - d0).days >= 1:
            mid = d0 + (d1 - d0) / 2
            mid = mid.normalize()
            return (_fetch_analyses_rec(client, stations, params, d0, mid)
                    + _fetch_analyses_rec(client, stations, params, mid + pd.Timedelta(days=1), d1))
        raise


def fetch_analyses(client, codes_station, codes_param, d0, d1):
    rows = []
    codes_station = list(codes_station)
    for i in range(0, len(codes_station), TAILLE_LOT_STATIONS):
        lot = codes_station[i:i + TAILLE_LOT_STATIONS]
        rows.extend(_fetch_analyses_rec(client, lot, list(codes_param), d0, d1))
    return pd.DataFrame(rows).reindex(columns=CHAMPS_ANALYSE)


# ============================================================
# 2) DATE D'ACQUISITION
# ============================================================

_DATE_RE = re.compile(r"(20\d{6})T(\d{6})")


def _jour(ts):
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def get_acquisition_date(config_site):
    """Ordre : clé 'date_acquisition' du JSON > METADATA.XML du produit L2A > date dans le nom du produit."""
    if config_site.get("date_acquisition"):
        return _jour(config_site["date_acquisition"])

    path_data = Path(config_site["Path_data"])
    xml_files = sorted({*path_data.glob("*METADATA*.XML"), *path_data.glob("*METADATA*.xml")})
    for xml_path in xml_files:
        try:
            for elem in ET.parse(xml_path).iter():
                if elem.tag.split("}")[-1] == "startTime" and elem.text:
                    return _jour(elem.text.strip())
        except (ET.ParseError, ValueError):
            pass

    # ENMAP01-____L2A-DT0000004950_20221103T074828Z_001_V010303_... : la 1re date = acquisition
    for txt in (config_site.get("Cloud_mask", ""), config_site.get("QualityClasses_mask", ""), str(path_data)):
        m = _DATE_RE.search(str(txt))
        if m:
            return _jour(m.group(1))

    raise ValueError("Date d'acquisition introuvable : ajoute \"date_acquisition\": \"AAAA-MM-JJ\" dans le JSON.")


# ============================================================
# 3) MASQUE DES PIXELS D'EAU
# ============================================================

def _flag(mask):
    m = np.asarray(mask)
    m = np.nan_to_num(m, nan=0) > 0 if np.issubdtype(m.dtype, np.floating) else m > 0
    return m.any(axis=0) if m.ndim == 3 else m


def build_water_mask(config_site):
    """True = pixel d'eau exploitable. Retourne aussi le nb de voisins d'eau (0..8, indicateur de pureté)."""
    root = Path(config_site["Path_data"])
    scene = np.asarray(read_mask(root / config_site["QualityClasses_mask"]))
    if scene.ndim == 3:
        scene = scene[0]
    water = scene == CODE_EAU_SCENE

    cles = ["Cloud_mask", "Haze_mask", "Cirrus_mask", "CloudShadow_mask", "Snow_mask"]
    if UTILISER_TESTFLAGS:
        cles.append("TestFlags_mask")
    for cle in cles:
        if config_site.get(cle):
            water &= ~_flag(read_mask(root / config_site[cle]))

    if N_EROSION_EAU > 0:
        water = ndimage.binary_erosion(water, structure=np.ones((3, 3)), iterations=N_EROSION_EAU)

    n_voisins = ndimage.convolve(water.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - water
    return water, n_voisins.astype(np.uint8)


# ============================================================
# 4) APPARIEMENT STATIONS <-> PIXELS D'EAU
# ============================================================

def apparier_stations_pixels(stations, water, transform, crs):
    """
    Retourne (stations enrichies, table des pixels appariés).
    Table pixels : row, col, x, y, code_station, dist_station_m.
    """
    stations = stations.copy()
    h, w = water.shape
    to_img = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    sx, sy = to_img.transform(stations["longitude"].to_numpy(float), stations["latitude"].to_numpy(float))
    sx, sy = np.asarray(sx, float), np.asarray(sy, float)
    c_f, r_f = (~transform) * (sx, sy)
    stations["x_img"], stations["y_img"] = sx, sy
    stations["row_img"] = np.floor(np.asarray(r_f)).astype(int)
    stations["col_img"] = np.floor(np.asarray(c_f)).astype(int)
    dans_image = ((stations["row_img"] >= 0) & (stations["row_img"] < h)
                  & (stations["col_img"] >= 0) & (stations["col_img"] < w))
    stations["dist_eau_m"] = np.nan
    stations["n_pixels"] = 0
    stations["statut"] = np.where(dans_image, "pas_d_eau_proche", "hors_image")

    vides = pd.DataFrame(columns=["row", "col", "x", "y", "code_station", "dist_station_m"])
    rows, cols = np.nonzero(water)
    if rows.size == 0 or stations.empty:
        return stations, vides

    xs, ys = transform * (cols + 0.5, rows + 0.5)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    structure = np.ones((3, 3)) if CONNEXITE_8 else None
    labels, _ = ndimage.label(water, structure=structure)
    comp = labels[rows, cols]
    tree = cKDTree(np.column_stack([xs, ys]))

    d_acc, i_acc = tree.query(np.column_stack([sx, sy]), k=1, distance_upper_bound=DIST_ACCROCHE_MAX_M)

    candidats = []
    for k in range(len(stations)):
        if not np.isfinite(d_acc[k]):
            continue
        stations.loc[k, "dist_eau_m"] = d_acc[k]
        est_plan_eau = stations.loc[k, "type_entite_hydro"] == TYPE_ENTITE_PLAN_EAU
        rayon = RAYON_PLAN_EAU_M if est_plan_eau else RAYON_COURS_EAU_M
        idx = np.asarray(tree.query_ball_point([sx[k], sy[k]], r=rayon), dtype=int)
        idx = idx[comp[idx] == comp[i_acc[k]]]          # même objet d'eau que le pixel d'accroche
        if i_acc[k] not in idx:                        # le pixel d'accroche est toujours inclus
            idx = np.append(idx, i_acc[k])
        candidats.append(pd.DataFrame({
            "pix": idx,
            "code_station": stations.loc[k, "code_station"],
            "dist_station_m": np.hypot(xs[idx] - sx[k], ys[idx] - sy[k]),
        }))

    if not candidats:
        return stations, vides

    paires = (pd.concat(candidats, ignore_index=True)
              .sort_values("dist_station_m")
              .drop_duplicates("pix", keep="first"))
    pix = paires["pix"].to_numpy()
    pixels = pd.DataFrame({
        "row": rows[pix], "col": cols[pix], "x": xs[pix], "y": ys[pix],
        "code_station": paires["code_station"].to_numpy(),
        "dist_station_m": paires["dist_station_m"].to_numpy(),
    }).sort_values(["code_station", "dist_station_m"]).reset_index(drop=True)

    n_par_station = pixels["code_station"].value_counts()
    stations["n_pixels"] = stations["code_station"].map(n_par_station).fillna(0).astype(int)
    stations.loc[stations["n_pixels"] > 0, "statut"] = "apparie"
    return stations, pixels


# ============================================================
# 5) ANALYSES -> UNE VALEUR PAR STATION ET PAR MÉTRIQUE
# ============================================================

def nom_metrique(code_parametre, code_fraction):
    base = METRIQUES.get(code_parametre, f"par{code_parametre}")
    return base + SUFFIXE_FRACTION.get(code_fraction, f"_frac{code_fraction}")


def preparer_analyses(df, date_acq):
    if df.empty:
        return df
    df = df.copy()
    for col in ["code_station", "code_parametre", "code_fraction", "code_remarque", "code_qualification"]:
        df[col] = df[col].astype(str)
    df["resultat"] = pd.to_numeric(df["resultat"], errors="coerce")
    df["date_prelevement"] = pd.to_datetime(df["date_prelevement"], errors="coerce")
    df = df.dropna(subset=["resultat", "date_prelevement"])
    df = df[~df["code_remarque"].isin(CODES_REMARQUE_EXCLUS)]
    if QUALIFICATIONS_ACCEPTEES:
        df = df[df["code_qualification"].isin(QUALIFICATIONS_ACCEPTEES)]

    df["censure"] = df["code_remarque"].isin(CODES_REMARQUE_CENSURE)
    df["valeur"] = df["resultat"]
    if TRAITEMENT_CENSURE == "moitie":
        df.loc[df["censure"], "valeur"] = df.loc[df["censure"], "resultat"] / 2.0
    elif TRAITEMENT_CENSURE == "nan":
        df = df[~df["censure"]]

    df["metrique"] = [nom_metrique(p, f) for p, f in zip(df["code_parametre"], df["code_fraction"])]
    df["dt_jours"] = (df["date_prelevement"] - date_acq).dt.days
    return df.reset_index(drop=True)


def selectionner_mesures(df):
    """Une valeur par (station, métrique) : la plus proche de la date image, ou la médiane sur la fenêtre."""
    cles = ["code_station", "metrique"]
    df = df.copy()
    df["abs_dt"] = df["dt_jours"].abs()
    if AGREGATION_TEMPORELLE == "plus_proche":
        df = df[df["abs_dt"] == df.groupby(cles)["abs_dt"].transform("min")]

    def dt_plus_proche(s):
        return int(s.iloc[np.argmin(np.abs(s.to_numpy()))])

    def unites(s):
        return " | ".join(sorted({str(u) for u in s}))

    return (df.groupby(cles)
              .agg(valeur=("valeur", "median"),
                   dt_jours=("dt_jours", dt_plus_proche),
                   n_mesures=("valeur", "size"),
                   censure=("censure", "any"),
                   unite=("symbole_unite", unites),
                   code_parametre=("code_parametre", "first"),
                   libelle_parametre=("libelle_parametre", "first"),
                   code_fraction=("code_fraction", "first"),
                   libelle_fraction=("libelle_fraction", "first"))
              .reset_index())


def ordre_metriques(mesures):
    ordre = {code: i for i, code in enumerate(METRIQUES)}
    uniq = mesures.drop_duplicates("metrique")
    cle = [(ordre.get(p, len(ordre)), f != "23", m)
           for p, f, m in zip(uniq["code_parametre"], uniq["code_fraction"], uniq["metrique"])]
    return [m for *_, m in sorted(cle)]


# ============================================================
# 6) SPECTRES DES PIXELS APPARIÉS
# ============================================================

def lire_spectres(img_path, pixels):
    """Lecture fenêtrée par station (évite de charger tout le cube). -> (n_pixels, n_bandes) float32."""
    with rasterio.open(img_path) as src:
        nodata = src.nodata
        X = np.full((len(pixels), src.count), np.nan, dtype=np.float32)
        for _, grp in pixels.groupby("code_station"):
            r, c = grp["row"].to_numpy(), grp["col"].to_numpy()
            r0, c0 = r.min(), c.min()
            win = Window(c0, r0, c.max() - c0 + 1, r.max() - r0 + 1)
            bloc = src.read(window=win).astype(np.float32)        # (bandes, h, w)
            X[grp.index.to_numpy()] = bloc[:, r - r0, c - c0].T
    if nodata is not None:
        X[X == nodata] = np.nan
    X[(X < 0) | (X > 1.2)] = np.nan                                 # même filtrage que le pipeline forêt
    return X


# ============================================================
# 7) TRAITEMENT D'UNE IMAGE
# ============================================================

def traiter_image(config_path, client):
    config_site = load_config(config_path)
    image_id = Path(config_path).stem
    Path_res = Path(config_site["Path_res"])
    out_dir = Path_res / "Water_quality"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_path = Path_res / "image_hyperspectrale_cleanbands_smooth.tif"
    if not img_path.exists():
        img_path = Path_res / "image_hyperspectrale_cleanbands.tif"
    clean_wavelengths_csv = Path_res / "enmap_clean_bands_full.csv"

    # --- Date d'acquisition et fenêtre temporelle
    date_acq = get_acquisition_date(config_site)
    d0 = date_acq - pd.Timedelta(days=DELTA_JOURS_MAX)
    d1 = date_acq + pd.Timedelta(days=DELTA_JOURS_MAX)
    print(f"Date d'acquisition : {date_acq.date()}  (fenêtre {d0.date()} -> {d1.date()})")

    # --- Masque d'eau + géoréférencement
    water, n_voisins = build_water_mask(config_site)
    with rasterio.open(img_path) as src:
        crs, transform, shape = src.crs, src.transform, (src.height, src.width)
        bounds = src.bounds
    if water.shape != shape:
        raise ValueError(f"Masque {water.shape} et image {shape} n'ont pas la même grille")
    print(f"Pixels d'eau valides : {int(water.sum())}")

    # --- Stations Naïades dans l'emprise (+ marge pour les stations proches du bord)
    marge = (DIST_ACCROCHE_MAX_M + max(RAYON_COURS_EAU_M, RAYON_PLAN_EAU_M)) / 111_000.0
    lon0, lat0, lon1, lat1 = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    bbox = (lon0 - marge, lat0 - marge, lon1 + marge, lat1 + marge)
    stations = fetch_stations_bbox(client, bbox)
    print(f"Stations Naïades dans l'emprise : {len(stations)}")

    stations, pixels = apparier_stations_pixels(stations, water, transform, crs)
    stations = stations.sort_values("code_station").reset_index(drop=True)
    stations["id_raster"] = np.arange(1, len(stations) + 1)
    print(f"Stations appariées à des pixels d'eau : {int((stations['n_pixels'] > 0).sum())}"
          f"  |  pixels appariés : {len(pixels)}")

    if pixels.empty:
        stations.to_csv(out_dir / "naiades_stations.csv", index=False)
        print("Aucun pixel d'eau apparié -> image ignorée.")
        return None

    # --- Analyses Naïades des stations appariées dans la fenêtre temporelle
    codes_station = stations.loc[stations["n_pixels"] > 0, "code_station"].tolist()
    brutes = fetch_analyses(client, codes_station, list(METRIQUES), d0, d1)
    brutes.to_csv(out_dir / "naiades_analyses_brutes.csv", index=False)
    analyses = preparer_analyses(brutes, date_acq)
    print(f"Analyses téléchargées : {len(brutes)}  |  retenues après contrôle qualité : {len(analyses)}")

    if analyses.empty:
        stations.to_csv(out_dir / "naiades_stations.csv", index=False)
        print("Aucune analyse exploitable dans la fenêtre temporelle -> image ignorée.")
        return None

    mesures = selectionner_mesures(analyses)
    mesures.insert(0, "image_id", image_id)
    mesures.to_csv(out_dir / "naiades_mesures_par_station.csv", index=False)

    stations["n_metriques"] = stations["code_station"].map(mesures["code_station"].value_counts()).fillna(0).astype(int)
    stations.to_csv(out_dir / "naiades_stations.csv", index=False)

    # --- Format large : 1 ligne par station, 1 colonne par métrique
    colonnes = ordre_metriques(mesures)
    val = mesures.pivot(index="code_station", columns="metrique", values="valeur").reindex(columns=colonnes)
    dts = mesures.pivot(index="code_station", columns="metrique", values="dt_jours").reindex(columns=colonnes)
    dts.columns = [f"{c}__dt_jours" for c in colonnes]

    # --- Dataset pixels
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_wgs.transform(pixels["x"].to_numpy(), pixels["y"].to_numpy())
    infos_st = stations.set_index("code_station")[
        ["libelle_station", "nom_cours_eau", "type_entite_hydro", "dist_eau_m"]
    ].rename(columns={"dist_eau_m": "dist_station_eau_m"})

    ds = pixels.assign(
        image_id=image_id,
        date_acquisition=date_acq.date().isoformat(),
        lon=lon, lat=lat,
        n_voisins_eau=n_voisins[pixels["row"], pixels["col"]],
    )
    ds = ds.join(infos_st, on="code_station").join(val, on="code_station").join(dts, on="code_station")

    if not GARDER_PIXELS_SANS_MESURE:
        ds = ds[ds[colonnes].notna().any(axis=1)]

    # --- Spectres
    ds = ds.reset_index(drop=True)
    X = lire_spectres(img_path, ds)
    garder = ~np.all(np.isnan(X), axis=1)
    ds, X = ds[garder].reset_index(drop=True), X[garder]

    if ds.empty:
        print("Aucun pixel avec spectre valide et mesure -> image ignorée.")
        return None

    wavelengths = np.asarray(read_wavelengths_from_csv(clean_wavelengths_csv), dtype=float)
    if len(wavelengths) != X.shape[1]:
        print(f"ATTENTION : {len(wavelengths)} longueurs d'onde vs {X.shape[1]} bandes dans {img_path.name}")

    meta_cols = ["image_id", "date_acquisition", "row", "col", "x", "y", "lon", "lat",
                 "code_station", "libelle_station", "nom_cours_eau", "type_entite_hydro",
                 "dist_station_m", "dist_station_eau_m", "n_voisins_eau"]
    ds = ds[meta_cols + colonnes + list(dts.columns)]

    # --- Sauvegardes
    ds.to_csv(out_dir / "water_pixels_quality.csv", index=False)

    np.savez(
        out_dir / "water_pixels_quality.npz",
        X=X,
        Y=ds[colonnes].to_numpy(np.float32),
        Y_dt_jours=ds[list(dts.columns)].to_numpy(np.float32),
        metric_names=np.array(colonnes, dtype=str),
        wavelengths=wavelengths,
        rows=ds["row"].to_numpy(), cols=ds["col"].to_numpy(),
        lon=ds["lon"].to_numpy(), lat=ds["lat"].to_numpy(),
        code_station=ds["code_station"].to_numpy(dtype=str),
        image_id=image_id, date_acquisition=date_acq.date().isoformat(),
    )

    id_map = dict(zip(stations["code_station"], stations["id_raster"]))
    raster = np.zeros(shape, dtype=np.uint16)
    raster[ds["row"], ds["col"]] = ds["code_station"].map(id_map).to_numpy(np.uint16)
    profil = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="uint16",
                  crs=crs, transform=transform, nodata=0, compress="lzw")
    with rasterio.open(out_dir / "water_pixels_station_id.tif", "w", **profil) as dst:
        dst.write(raster, 1)

    meta = {}
    for m, grp in mesures.groupby("metrique"):
        meta[m] = {
            "code_parametre": grp["code_parametre"].iloc[0],
            "libelle_parametre": grp["libelle_parametre"].iloc[0],
            "code_fraction": grp["code_fraction"].iloc[0],
            "libelle_fraction": grp["libelle_fraction"].iloc[0],
            "unites": sorted({u for s in grp["unite"] for u in s.split(" | ")}),
        }
        if len(meta[m]["unites"]) > 1:
            print(f"ATTENTION : plusieurs unités pour {m} : {meta[m]['unites']}")
    (out_dir / "metriques_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    couverture = ds[colonnes].notna().sum().sort_values(ascending=False)
    print(f"Dataset : {len(ds)} pixels x {len(colonnes)} métriques  ->  {out_dir}")
    print("Pixels renseignés par métrique (top 10) :")
    print(couverture.head(10).to_string())

    return ds, X, wavelengths, meta


# ============================================================
# 8) MAIN
# ============================================================

def bandes_communes(liste_wl, tol=None):
    """
    Bandes présentes dans toutes les images (même longueur d'onde à `tol` nm près).
    Retourne (longueurs d'onde communes = moyenne entre images, [indices des bandes dans chaque image]).
    """
    tol = TOLERANCE_BANDES_NM if tol is None else tol
    liste_wl = [np.asarray(w, dtype=float) for w in liste_wl]
    ref = min(liste_wl, key=len)                         # l'image qui a le moins de bandes
    indices = [[] for _ in liste_wl]
    for w in ref:
        proches = [int(np.argmin(np.abs(wl - w))) for wl in liste_wl]
        if all(abs(wl[j] - w) <= tol for wl, j in zip(liste_wl, proches)):
            for k, j in enumerate(proches):
                indices[k].append(j)
    indices = [np.asarray(ix, dtype=int) for ix in indices]
    if len(indices[0]) == 0:
        return np.array([]), indices
    wl_communes = np.mean([wl[ix] for wl, ix in zip(liste_wl, indices)], axis=0)
    return wl_communes, indices


def main(configs_dir=CONFIGS_DIR, global_out_dir=GLOBAL_OUT_DIR, client=None):
    configs_dir, global_out_dir = Path(configs_dir), Path(global_out_dir)
    config_paths = sorted(configs_dir.glob("*.json"))
    if not config_paths:
        raise FileNotFoundError(f"Aucun fichier JSON trouvé dans : {configs_dir}")
    print(f"\n{len(config_paths)} fichier(s) de configuration trouvé(s).")

    global_out_dir.mkdir(parents=True, exist_ok=True)
    if client is None:
        client = HubEauClient(cache_dir=global_out_dir / "cache_hubeau", forcer=FORCER_TELECHARGEMENT)

    resultats, echecs, meta_global = [], [], {}
    for i, config_path in enumerate(config_paths, start=1):
        print("\n" + "=" * 70)
        print(f"[{i}/{len(config_paths)}] Traitement : {config_path.name}")
        print("=" * 70)
        try:
            res = traiter_image(config_path, client)
        except Exception as e:
            traceback.print_exc()
            echecs.append((config_path.name, str(e)))
            continue
        if res is not None:
            resultats.append(res)
            meta_global.update(res[3])

    # --- Dataset global (toutes images)
    if resultats:
        ds_all = pd.concat([r[0] for r in resultats], ignore_index=True)
        dt_cols = [c for c in ds_all.columns if c.endswith("__dt_jours")]
        metric_cols = [c[: -len("__dt_jours")] for c in dt_cols]
        meta_cols = [c for c in ds_all.columns if c not in metric_cols and c not in dt_cols]
        ds_all = ds_all[meta_cols + metric_cols + dt_cols]
        ds_all.to_excel(global_out_dir / "water_pixels_quality_ALL.xlsx", index=False)
        (global_out_dir / "metriques_metadata.json").write_text(
            json.dumps(meta_global, ensure_ascii=False, indent=2), encoding="utf-8")

        # --- .npz global : uniquement les bandes présentes dans toutes les images
        coherents = [len(r[2]) == r[1].shape[1] for r in resultats]
        for r, ok in zip(resultats, coherents):
            if not ok:
                print(f"\nATTENTION : image {r[0]['image_id'].iloc[0]} exclue du .npz global "
                      f"({len(r[2])} longueurs d'onde pour {r[1].shape[1]} bandes)")
        res_npz = [r for r, ok in zip(resultats, coherents) if ok]

        if res_npz:
            wl_communes, indices = bandes_communes([r[2] for r in res_npz])
            print("\n" + "-" * 70)
            print("Bandes par image : " + ", ".join(
                f"{r[0]['image_id'].iloc[0]} = {len(r[2])}" for r in res_npz))
            print(f"Bandes communes conservées : {len(wl_communes)} "
                  f"(tolérance {TOLERANCE_BANDES_NM} nm)")

            if len(wl_communes) == 0:
                print("Aucune bande commune à toutes les images : pas de .npz global.")
            else:
                ids_npz = {r[0]["image_id"].iloc[0] for r in res_npz}
                ds_npz = ds_all[ds_all["image_id"].isin(ids_npz)]
                np.savez(
                    global_out_dir / "water_pixels_quality_ALL.npz",
                    X=np.vstack([r[1][:, idx] for r, idx in zip(res_npz, indices)]),
                    Y=ds_npz[metric_cols].to_numpy(np.float32),
                    Y_dt_jours=ds_npz[dt_cols].to_numpy(np.float32),
                    metric_names=np.array(metric_cols, dtype=str),
                    wavelengths=wl_communes,
                    image_id=ds_npz["image_id"].to_numpy(dtype=str),
                    code_station=ds_npz["code_station"].to_numpy(dtype=str),
                    rows=ds_npz["row"].to_numpy(), cols=ds_npz["col"].to_numpy(),
                    lon=ds_npz["lon"].to_numpy(), lat=ds_npz["lat"].to_numpy(),
                )
                pd.DataFrame({"wavelength_nm": wl_communes}).to_csv(
                    global_out_dir / "bandes_communes.csv", index=False)

        print("\n" + "=" * 70)
        print(f"DATASET GLOBAL : {len(ds_all)} pixels, {ds_all['image_id'].nunique()} image(s), "
              f"{ds_all['code_station'].nunique()} station(s), {len(metric_cols)} métriques")
        print(f"-> {global_out_dir}")
    else:
        print("\nAucun pixel apparié sur l'ensemble des images.")

    if echecs:
        print("\nImages en échec :")
        for nom, err in echecs:
            print(f"  - {nom} : {err}")


if __name__ == "__main__":
    main()
