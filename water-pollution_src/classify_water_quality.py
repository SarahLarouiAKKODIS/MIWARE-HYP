#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Classes de qualité de l'eau à partir des métriques Naïades
(sortie de naiades_water_pixels_dataset.py : water_pixels_quality_ALL.xlsx / .npz)

Grilles utilisées (5 classes : 1 Très bon / 2 Bon / 3 Moyen / 4 Médiocre / 5 Mauvais) :
  - DCE, arrêté du 25 janvier 2010 modifié : paramètres physico-chimiques généraux
    (bilan de l'oxygène, nutriments, acidification)
  - SEQ-Eau v2 (2003), classes d'aptitude à la biologie : particules en suspension,
    micropolluants minéraux (métaux), aluminium, phytoplancton
  - SEQ-Eau v2, indices de qualité de l'altération « minéralisation » : sulfates, conductivité

Règle d'agrégation = « paramètre déclassant » (DCE / SEQ-Eau) :
  classe d'une altération = pire classe de ses paramètres ; classe globale = pire altération.

ATTENTION : la DCE évalue l'état sur des séries annuelles (percentile 90), le SEQ-Eau sur des
séries de mesures. Ici chaque pixel n'a qu'UNE mesure par paramètre : les classes sont
indicatives (« classe de la mesure »), pas un état réglementaire de la masse d'eau.

Sorties (dans DOSSIER_DATASET) :
  - water_pixels_classes_ALL.xlsx  dataset d'origine + colonnes de classes
  - synthese_classes_ALL.xlsx      tableaux récapitulatifs (1 onglet par tableau)
  - water_pixels_classes_ALL.npz   X (spectres) + classes, prêt pour l'entraînement
  - grilles_classes.json           grilles et seuils effectivement appliqués
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 0) PARAMÈTRES
# ============================================================

DOSSIER_DATASET = Path("/home/sarah.laroui/Bureau/MIWARE-HYP/Water_quality_dataset")
XLSX_IN = DOSSIER_DATASET / "water_pixels_quality_ALL.xlsx"   # nécessite : pip install openpyxl
NPZ_IN = DOSSIER_DATASET / "water_pixels_quality_ALL.npz"

DT_MAX_JOURS = 15          # une mesure plus éloignée de l'image n'est pas classée
DURETE = "moyenne"         # grilles métaux SEQ-Eau : "faible", "moyenne" ou "forte" (dureté de l'eau)
TEMPERATURE = "cyprinicole"  # grille température : "salmonicole" (1re catégorie) ou "cyprinicole" (2nde)
CLASSER_TEMPERATURE = False  # la température dépend de la saison : rarement un indicateur de pollution

NOMS_CLASSES = {1: "Tres_bon", 2: "Bon", 3: "Moyen", 4: "Mediocre", 5: "Mauvais"}

# --- Types de pollution : groupe de paramètres (altération) -> type de pollution
SEUIL_POLLUTION = 3        # une altération est considérée « polluée » à partir de la classe 3 (Moyen)
TYPES_POLLUTION = {
    "bilan_oxygene":         "organique",        # rejets organiques : DBO5, COD, déficit en O2
    "nutriments":            "nutriments",       # agriculture / assainissement : P, N
    "phytoplancton":         "eutrophisation",   # prolifération algale : chlorophylle a
    "acidification":         "acide",            # pH anormal, aluminium dissous
    "metaux":                "metallique",       # micropolluants minéraux
    "particules_suspension": "particulaire",     # MES, turbidité (érosion, rejets)
    "mineralisation":        "saline",           # sulfates, conductivité
    "temperature":           "thermique",
}


# ============================================================
# 1) GRILLES
#    "limites" = 4 seuils entre les 5 classes (moins de 4 seuils = moins de classes)
#    sens "croissant" : plus la valeur est forte, plus c'est mauvais
#    sens "decroissant" : plus la valeur est faible, plus c'est mauvais (oxygène)
#    "colonnes" = colonnes candidates du dataset, dans l'ordre de préférence
# ============================================================

GRILLES = {
    # --- DCE, arrêté du 25/01/2010 modifié : éléments physico-chimiques généraux
    "O2_dissous":     dict(alteration="bilan_oxygene", source="DCE", unite="mg O2/L", sens="decroissant",
                           limites=[8, 6, 4, 3], colonnes=["O2_dissous"]),
    "O2_saturation":  dict(alteration="bilan_oxygene", source="DCE", unite="%", sens="decroissant",
                           limites=[90, 70, 50, 30], colonnes=["O2_saturation"]),
    "DBO5":           dict(alteration="bilan_oxygene", source="DCE", unite="mg O2/L", sens="croissant",
                           limites=[3, 6, 10, 25], colonnes=["DBO5"]),
    "COD":            dict(alteration="bilan_oxygene", source="DCE", unite="mg C/L", sens="croissant",
                           limites=[5, 7, 10, 15], colonnes=["carbone_org_dissous"]),
    "PO4":            dict(alteration="nutriments", source="DCE", unite="mg PO4/L", sens="croissant",
                           limites=[0.1, 0.5, 1, 2], colonnes=["PO4_dissous", "PO4"]),
    "P_total":        dict(alteration="nutriments", source="DCE", unite="mg P/L", sens="croissant",
                           limites=[0.05, 0.2, 0.5, 1], colonnes=["P_total"]),
    "NH4":            dict(alteration="nutriments", source="DCE", unite="mg NH4/L", sens="croissant",
                           limites=[0.1, 0.5, 2, 5], colonnes=["NH4_dissous", "NH4"]),
    "NO2":            dict(alteration="nutriments", source="DCE", unite="mg NO2/L", sens="croissant",
                           limites=[0.1, 0.3, 0.5, 1], colonnes=["NO2_dissous", "NO2"]),
    # Nitrates : la DCE ne fixe que 10 (très bon/bon) et 50 (bon/moyen) -> 3 classes possibles
    "NO3":            dict(alteration="nutriments", source="DCE", unite="mg NO3/L", sens="croissant",
                           limites=[10, 50], colonnes=["NO3_dissous", "NO3"]),
    "pH_min":         dict(alteration="acidification", source="DCE", unite="-", sens="decroissant",
                           limites=[6.5, 6.0, 5.5, 4.5], colonnes=["pH"]),
    "pH_max":         dict(alteration="acidification", source="DCE", unite="-", sens="croissant",
                           limites=[8.2, 9.0, 9.5, 10.0], colonnes=["pH"]),

    # --- SEQ-Eau v2, aptitude à la biologie
    "MES":            dict(alteration="particules_suspension", source="SEQ-Eau", unite="mg/L", sens="croissant",
                           limites=[25, 50, 100, 150], colonnes=["MES"]),
    "turbidite":      dict(alteration="particules_suspension", source="SEQ-Eau", unite="NTU/NFU", sens="croissant",
                           limites=[15, 35, 70, 100], colonnes=["turbidite"]),
    "chloro_pheo":    dict(alteration="phytoplancton", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites=[10, 60, 120, 240], colonnes=["__chloro_pheo__"]),   # colonne calculée
    "Al_dissous":     dict(alteration="acidification", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"pH<=6.5": [5, 10, 50, 100], "pH>6.5": [100, 200, 400, 800]},
                           colonnes=["Al_dissous"]),
    # Micropolluants minéraux sur eau brute (repli sur la fraction dissoute si absente)
    "As":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites=[1, 10, 100, 270], colonnes=["As", "As_dissous"]),
    "Hg":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites=[0.007, 0.07, 0.7, 3], colonnes=["Hg", "Hg_dissous"]),
    "Sn":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites=[1, 10, 100, 55000], colonnes=["Sn", "Sn_dissous"]),
    "Cd":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"faible": [0.001, 0.01, 0.1, 0.37], "moyenne": [0.004, 0.04, 0.37, 1.3],
                                    "forte": [0.009, 0.09, 0.85, 3]}, colonnes=["Cd", "Cd_dissous"]),
    "Cu":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"faible": [0.017, 0.17, 1.7, 2.5], "moyenne": [0.1, 1, 10, 15],
                                    "forte": [0.27, 2.7, 27, 40]}, colonnes=["Cu", "Cu_dissous"]),
    "Pb":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"faible": [0.21, 2.1, 21, 100], "moyenne": [0.52, 5.2, 52, 250],
                                    "forte": [1, 10, 100, 500]}, colonnes=["Pb", "Pb_dissous"]),
    "Zn":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"faible": [0.23, 2.3, 23, 52], "moyenne": [0.43, 4.3, 43, 98],
                                    "forte": [1.4, 14, 140, 330]}, colonnes=["Zn", "Zn_dissous"]),
    "Ni":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"faible": [0.25, 2.5, 25, 140], "moyenne": [0.62, 6.2, 62, 360],
                                    "forte": [1.2, 12, 120, 720]}, colonnes=["Ni", "Ni_dissous"]),
    "Cr":             dict(alteration="metaux", source="SEQ-Eau", unite="µg/L", sens="croissant",
                           limites={"faible": [0.04, 0.4, 3.6, 70], "moyenne": [0.18, 1.8, 18, 350],
                                    "forte": [0.36, 3.6, 36, 700]}, colonnes=["Cr", "Cr_dissous"]),

    # --- SEQ-Eau v2, indices de qualité « minéralisation » (pas des seuils d'aptitude à la biologie)
    "SO4":            dict(alteration="mineralisation", source="SEQ-Eau (indices)", unite="mg/L", sens="croissant",
                           limites=[60, 120, 190, 250], colonnes=["SO4_dissous", "SO4"]),
    "conductivite":   dict(alteration="mineralisation", source="SEQ-Eau (indices)", unite="µS/cm", sens="croissant",
                           limites=[2500, 3000, 3500, 4000], colonnes=["conductivite_25C"]),
}

if CLASSER_TEMPERATURE:
    GRILLES["temp_eau"] = dict(
        alteration="temperature", source="DCE", unite="°C", sens="croissant",
        limites=[20, 21.5, 25, 28] if TEMPERATURE == "salmonicole" else [24, 25.5, 27, 28],
        colonnes=["temp_eau"])


# ============================================================
# 2) CLASSEMENT
# ============================================================

def classer(valeurs, limites, sens):
    """1 = très bon ... 1 + len(limites). NaN si pas de valeur."""
    v = np.asarray(valeurs, dtype=float)
    lim = np.asarray(limites, dtype=float)
    if sens == "croissant":
        c = 1 + (v[:, None] > lim[None, :]).sum(axis=1)
    else:
        c = 1 + (v[:, None] < lim[None, :]).sum(axis=1)
    return np.where(np.isnan(v), np.nan, c)


def colonne_dispo(df, candidates):
    """Première colonne candidate présente dans le dataset (avec sa colonne d'écart en jours)."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def valeurs_filtrees(df, col):
    """Valeurs de la colonne, mises à NaN si la mesure est trop éloignée de l'image."""
    v = df[col].to_numpy(dtype=float).copy()
    dt_col = f"{col}__dt_jours"
    if dt_col in df.columns:
        v[np.abs(df[dt_col].to_numpy(dtype=float)) > DT_MAX_JOURS] = np.nan
    return v


def calculer_classes(df):
    df = df.copy()

    # Chlorophylle a + phéopigments (somme si les deux, sinon chlorophylle seule)
    if "chlorophylle_a" in df.columns:
        chl = valeurs_filtrees(df, "chlorophylle_a")
        if "pheopigments" in df.columns:
            pheo = valeurs_filtrees(df, "pheopigments")
            chl = np.where(np.isnan(pheo), chl, chl + pheo)
        df["__chloro_pheo__"] = chl

    appliquees, classes_param = {}, {}
    for nom, g in GRILLES.items():
        col = colonne_dispo(df, g["colonnes"])
        if col is None:
            continue
        v = df[col].to_numpy(dtype=float) if col.startswith("__") else valeurs_filtrees(df, col)

        if nom == "Al_dissous":
            if "pH" not in df.columns:
                continue
            ph = valeurs_filtrees(df, "pH")
            c_acide = classer(v, g["limites"]["pH<=6.5"], g["sens"])
            c_neutre = classer(v, g["limites"]["pH>6.5"], g["sens"])
            c = np.where(np.isnan(ph), np.nan, np.where(ph <= 6.5, c_acide, c_neutre))
            limites = g["limites"]
        else:
            limites = g["limites"][DURETE] if isinstance(g["limites"], dict) else g["limites"]
            c = classer(v, limites, g["sens"])

        if np.all(np.isnan(c)):
            continue
        classes_param[nom] = c
        df[f"classe_{nom}"] = c
        appliquees[nom] = {k: g[k] for k in ("alteration", "source", "unite", "sens")}
        appliquees[nom].update(colonne=col, limites=limites)

    if not classes_param:
        raise SystemExit("Aucune métrique du dataset ne correspond à une grille.")

    # --- Classe par altération = pire paramètre
    alterations = sorted({GRILLES[n]["alteration"] for n in classes_param})
    for alt in alterations:
        noms = [n for n in classes_param if GRILLES[n]["alteration"] == alt]
        M = np.column_stack([classes_param[n] for n in noms])
        df[f"classe_alt_{alt}"] = np.where(np.all(np.isnan(M), axis=1), np.nan, np.nanmax(
            np.where(np.isnan(M), -np.inf, M), axis=1))

    # --- Classe globale = pire altération + paramètre déclassant
    noms = list(classes_param)
    M = np.column_stack([classes_param[n] for n in noms])
    vide = np.all(np.isnan(M), axis=1)
    M_ = np.where(np.isnan(M), -np.inf, M)
    pire = np.where(vide, np.nan, M_.max(axis=1))
    declassant = np.array([", ".join(n for n, c in zip(noms, ligne) if c == p) if not np.isnan(p) else ""
                           for ligne, p in zip(M, pire)])

    df["classe_globale"] = pire
    df["classe_globale_nom"] = [NOMS_CLASSES.get(int(c), "") if not np.isnan(c) else "" for c in pire]
    df["parametres_declassants"] = declassant
    df["n_parametres_classes"] = (~np.isnan(M)).sum(axis=1)
    # Binaire « bon état » au sens DCE : classes 1-2 = bon, 3-5 = pas bon
    df["bon_etat"] = np.where(vide, np.nan, (pire <= 2).astype(float))
    df["pollue"] = np.where(vide, np.nan, (pire >= 3).astype(float))

    df, types = calculer_types_pollution(df, alterations, classes_param)
    return df.drop(columns=["__chloro_pheo__"], errors="ignore"), appliquees, alterations, types


def calculer_types_pollution(df, alterations, classes_param):
    """
    Étiquettes par type de pollution :
      - pollution_<type>          1 = présent (classe >= SEUIL_POLLUTION), 0 = absent, NaN = non mesuré
      - types_pollution           liste des types présents ("aucune" si tout est mesuré et sain,
                                  "aucune_detectee" si rien de pollué mais certains types non mesurés)
      - type_pollution_principal  type de la pire classe (égalité -> types séparés par "+")
      - signature_miniere         drainage minier acide / neutre / non / indéterminé
    """
    types = []
    for alt in alterations:
        t = TYPES_POLLUTION.get(alt, alt)
        c = df[f"classe_alt_{alt}"].to_numpy(dtype=float)
        df[f"pollution_{t}"] = np.where(np.isnan(c), np.nan, (c >= SEUIL_POLLUTION).astype(float))
        types.append((t, alt))

    noms_types = [t for t, _ in types]
    P = np.column_stack([df[f"pollution_{t}"].to_numpy(dtype=float) for t in noms_types])
    C = np.column_stack([df[f"classe_alt_{a}"].to_numpy(dtype=float) for _, a in types])
    tous_mesures = ~np.isnan(P).any(axis=1)

    liste, principal = [], []
    for p, c, complet in zip(P, C, tous_mesures):
        presents = [t for t, v in zip(noms_types, p) if v == 1]
        if presents:
            liste.append("+".join(presents))
            pire = np.nanmax(c)
            principal.append("+".join(t for t, v in zip(noms_types, c) if v == pire))
        elif np.isnan(p).all():
            liste.append("non_mesure"); principal.append("non_mesure")
        else:
            lab = "aucune" if complet else "aucune_detectee"
            liste.append(lab); principal.append(lab)
    df["types_pollution"] = liste
    df["type_pollution_principal"] = principal
    df["n_types_pollution"] = np.nansum(P == 1, axis=1)

    # --- Signature minière (combinaison pH / métaux / sulfates)
    def classe(nom):
        return classes_param.get(nom, np.full(len(df), np.nan))
    acide = classe("pH_min") >= SEUIL_POLLUTION
    metaux = (df["classe_alt_metaux"].to_numpy(dtype=float) >= SEUIL_POLLUTION
              if "classe_alt_metaux" in df.columns else np.zeros(len(df), bool))
    sulfates = classe("SO4") >= SEUIL_POLLUTION
    ph_connu = ~np.isnan(classe("pH_min"))
    indices_mine_connus = ("classe_alt_metaux" in df.columns and
                           ~np.isnan(df["classe_alt_metaux"].to_numpy(dtype=float))) | ~np.isnan(classe("SO4"))
    signature = np.full(len(df), "indetermine", dtype=object)
    signature[ph_connu & indices_mine_connus] = "non"
    signature[~acide & ph_connu & (metaux | sulfates)] = "drainage_minier_neutre"
    signature[acide & (metaux | sulfates)] = "drainage_minier_acide"
    df["signature_miniere"] = signature

    return df, noms_types


def ecrire_synthese(df, appliquees, alterations, types, chemin):
    """Tableaux récapitulatifs, un onglet par tableau."""
    def repartition(col):
        t = df[col].value_counts().reindex(range(1, 6), fill_value=0)
        t.index = [NOMS_CLASSES[i] for i in t.index]
        return t

    par_param = pd.DataFrame({n: repartition(f"classe_{n}") for n in appliquees}).T
    par_param.insert(0, "alteration", [appliquees[n]["alteration"] for n in par_param.index])
    par_param.insert(1, "pixels", [int(df[f"classe_{n}"].notna().sum()) for n in par_param.index])
    par_param.insert(2, "stations", [df.loc[df[f"classe_{n}"].notna(), "code_station"].nunique()
                                     for n in par_param.index])

    par_alt = pd.DataFrame({a: repartition(f"classe_alt_{a}") for a in alterations}).T

    par_type = pd.DataFrame([{
        "type": t,
        "present_pixels": int((df[f"pollution_{t}"] == 1).sum()),
        "absent_pixels": int((df[f"pollution_{t}"] == 0).sum()),
        "non_mesure_pixels": int(df[f"pollution_{t}"].isna().sum()),
        "stations_polluees": df.loc[df[f"pollution_{t}"] == 1, "code_station"].nunique(),
        "stations_saines": df.loc[df[f"pollution_{t}"] == 0, "code_station"].nunique(),
    } for t in types])

    def compte(col):
        return (df.groupby(col).agg(pixels=("row", "size"), stations=("code_station", "nunique"))
                  .sort_values("pixels", ascending=False))

    par_station = (df.groupby(["image_id", "code_station"])
                     .agg(pixels=("row", "size"),
                          classe_globale=("classe_globale_nom", "first"),
                          types_pollution=("types_pollution", "first"),
                          signature_miniere=("signature_miniere", "first"))
                     .reset_index())

    grilles = pd.DataFrame([{"parametre": n, **{k: (str(v) if isinstance(v, (list, dict)) else v)
                                               for k, v in g.items()}}
                            for n, g in appliquees.items()])

    with pd.ExcelWriter(chemin) as w:
        par_param.to_excel(w, sheet_name="par_parametre")
        par_alt.to_excel(w, sheet_name="par_alteration")
        compte("classe_globale_nom").to_excel(w, sheet_name="classe_globale")
        par_type.to_excel(w, sheet_name="types_pollution", index=False)
        compte("type_pollution_principal").to_excel(w, sheet_name="type_principal")
        compte("signature_miniere").to_excel(w, sheet_name="signature_miniere")
        par_station.to_excel(w, sheet_name="par_station_image", index=False)
        grilles.to_excel(w, sheet_name="grilles_appliquees", index=False)


# ============================================================
# 3) MAIN
# ============================================================

def main():
    df = pd.read_excel(XLSX_IN, dtype={"code_station": str, "image_id": str})
    print(f"Dataset : {len(df)} pixels, {df['code_station'].nunique()} stations, "
          f"{df['image_id'].nunique()} images")
    print(f"Grilles métaux : dureté {DURETE} | mesures à ±{DT_MAX_JOURS} jours max")

    df, appliquees, alterations, types = calculer_classes(df)

    print(f"\nParamètres classés ({len(appliquees)}) :")
    for nom, g in appliquees.items():
        n = int(np.sum(~np.isnan(df[f'classe_{nom}'])))
        dist = df[f"classe_{nom}"].value_counts().sort_index().to_dict()
        print(f"  {nom:14s} [{g['alteration']:22s}] {n:6d} pixels  classes {dict((int(k), v) for k, v in dist.items())}")

    print("\nClasses par altération (pixels) :")
    for alt in alterations:
        dist = df[f"classe_alt_{alt}"].value_counts().sort_index()
        print(f"  {alt:22s} " + "  ".join(f"{NOMS_CLASSES[int(k)]}={v}" for k, v in dist.items()))

    print("\nClasse globale :")
    tab = (df.groupby("classe_globale_nom")
             .agg(pixels=("row", "size"), stations=("code_station", "nunique"))
             .reindex([n for n in NOMS_CLASSES.values() if n in set(df["classe_globale_nom"])]))
    print(tab.to_string())
    print(f"Pixels sans aucune classe : {int(df['classe_globale'].isna().sum())}")
    print(f"Bon état / pas bon : {int((df['bon_etat'] == 1).sum())} / {int((df['bon_etat'] == 0).sum())} pixels")

    print(f"\nTypes de pollution (classe >= {SEUIL_POLLUTION}) : présent / absent / non mesuré")
    for t in types:
        v = df[f"pollution_{t}"]
        print(f"  {t:15s} {int((v == 1).sum()):6d} / {int((v == 0).sum()):6d} / {int(v.isna().sum()):6d}"
              f"   ({df.loc[v == 1, 'code_station'].nunique()} stations polluées)")
    print("\nType de pollution principal :")
    print(df.groupby("type_pollution_principal")
            .agg(pixels=("row", "size"), stations=("code_station", "nunique"))
            .sort_values("pixels", ascending=False).to_string())
    print("\nSignature minière :")
    print(df["signature_miniere"].value_counts().to_string())

    # --- Sauvegardes
    out_xlsx = DOSSIER_DATASET / "water_pixels_classes_ALL.xlsx"
    df.to_excel(out_xlsx, index=False, sheet_name="pixels")
    ecrire_synthese(df, appliquees, alterations, types, DOSSIER_DATASET / "synthese_classes_ALL.xlsx")
    (DOSSIER_DATASET / "grilles_classes.json").write_text(
        json.dumps({"durete": DURETE, "dt_max_jours": DT_MAX_JOURS, "classes": NOMS_CLASSES,
                    "parametres": appliquees}, ensure_ascii=False, indent=2), encoding="utf-8")

    if NPZ_IN.exists():
        d = np.load(NPZ_IN)
        # Alignement par (image, ligne, colonne) : robuste même si l'ordre diffère
        cle_npz = pd.MultiIndex.from_arrays([d["image_id"].astype(str), d["rows"], d["cols"]])
        cle_tab = pd.MultiIndex.from_arrays([df["image_id"].astype(str), df["row"], df["col"]])
        pos = pd.Series(np.arange(len(df)), index=cle_tab).reindex(cle_npz).to_numpy()
        if np.isnan(pos).any():
            print(f"ATTENTION : {int(np.isnan(pos).sum())} pixels du .npz absents du fichier Excel -> exclus")
        ok = ~np.isnan(pos)
        sel = df.iloc[pos[ok].astype(int)]

        cols_param = [f"classe_{n}" for n in appliquees]
        cols_alt = [f"classe_alt_{a}" for a in alterations]
        np.savez(
            DOSSIER_DATASET / "water_pixels_classes_ALL.npz",
            X=d["X"][ok],
            wavelengths=d["wavelengths"],
            classe_globale=sel["classe_globale"].to_numpy(np.float32),   # 1..5, NaN = non classé
            bon_etat=sel["bon_etat"].to_numpy(np.float32),               # 1 / 0 / NaN
            classes_alterations=sel[cols_alt].to_numpy(np.float32),
            alteration_names=np.array(alterations, dtype=str),
            classes_parametres=sel[cols_param].to_numpy(np.float32),
            parametre_names=np.array(list(appliquees), dtype=str),
            n_parametres_classes=sel["n_parametres_classes"].to_numpy(),
            # Types de pollution : multi-étiquettes (1 / 0 / NaN = non mesuré)
            pollution_types=sel[[f"pollution_{t}" for t in types]].to_numpy(np.float32),
            pollution_type_names=np.array(types, dtype=str),
            type_pollution_principal=sel["type_pollution_principal"].to_numpy(dtype=str),
            signature_miniere=sel["signature_miniere"].to_numpy(dtype=str),
            image_id=sel["image_id"].to_numpy(dtype=str),
            code_station=sel["code_station"].to_numpy(dtype=str),
            rows=sel["row"].to_numpy(), cols=sel["col"].to_numpy(),
            lon=sel["lon"].to_numpy(), lat=sel["lat"].to_numpy(),
        )
        print(f"\n-> {DOSSIER_DATASET / 'water_pixels_classes_ALL.npz'}")
    print(f"-> {out_xlsx}")
    print(f"-> {DOSSIER_DATASET / 'synthese_classes_ALL.xlsx'}")


if __name__ == "__main__":
    main()
