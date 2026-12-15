#!/usr/bin/env python3
"""Classification des essences EnMAP avec LightGBM.

- Split TRAIN/TEST défini par sites_config.json (image_id globaux libres).
- Validation croisée géographique avec 25 caractéristiques fixes et alpha=1.
- Aucun calcul d’importance par permutation ni optimisation des paramètres.
- Réentraînement final et évaluation unique sur TEST.

ATTENTION : les références spectrales ACE, si calculées à partir d'annotations,
 doivent être construites exclusivement avec les données d'entraînement de
 chaque fold pour éliminer toute fuite de validation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from feature_extraction import build_species_classification_dataset
from display import class_distribution, class_train_test_set_distribution_plot
from utils import subsample_by_class

# -------------------------- CONFIGURATION --------------------------
SITES_CONFIG_PATH = Path(
    "/home/sarah.laroui/Bureau/MIWARE-HYP/Python_code/configs/config_sites_2026-11-09.json"
)
EXCLUDED_LABELS = [5, 7, 9, 10, 11, 20, 21]
PIN_LABELS = [13, 14, 15, 16, 17, 18, 19]

MAX_PER_CLASS = None #30_000
N_SPLITS = 3
# SELECTED_FEATURE_IDS = [
#     14, 23, 12, 8, 0, 13, 1, 28, 6, 21, 19, 5, 27,
#     3, 17, 4, 2, 16, 29, 9, 30, 10, 15, 20, 7,
# ]

# "spectral": [
#         0, 1, 2, 3, 4, 5, 6,  # Indices de végétation
#         7, 8, 9, 10,          # Profondeurs d'absorption
#         12, 13,               # Similarité spectrale ACE
#     ],
#     "topography": [
#         14, 15, 16, 17, 19, 20,
#     ],
#     "climate": [
#         21, 23, 27, 28,
#     ],
#     "temporal": [
#         29, 30,
#     ],

SELECTED_FEATURE_IDS = [0, 1, 2, 3, 4, 5, 6,  # Indices de végétation
        7, 8, 9, 10,          # Profondeurs d'absorption
        12, 13, 14, 15, 16, 17, 19, 20]#, 21, 23, 27, 28, 29, 30 ]

ALPHA = 0.5#1.0
DEVICE_TYPE = "cpu"  # "gpu" uniquement si LightGBM supporte OpenCL

RANDOM_STATE = 42
N_JOBS = 8

# Paramètres initiaux (conservateurs). Tester la régularisation ensuite.
MODEL_PARAMS = dict(
    objective="multiclass",
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    num_leaves=31,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
    device_type=DEVICE_TYPE,
    verbosity=-1,
)

def maybe_subsample(X, y):
    """Retourne (X, y) inchangés si MAX_PER_CLASS est None."""
    if MAX_PER_CLASS is None:
        return X, y
    return subsample_by_class(X, y, max_per_class=MAX_PER_CLASS)

def create_model() -> LGBMClassifier:
    return LGBMClassifier(**MODEL_PARAMS)


def get_weights(y_encoded: np.ndarray, alpha: float):
    if alpha == 0:
        return None
    balanced = compute_sample_weight(class_weight="balanced", y=y_encoded)
    return balanced ** alpha


def assign_site_groups(groups_image, entries):
    """groups_image = indices LOCAUX selon l'ordre des fichiers chargés.

    Les image_id du JSON sont des identifiants GLOBAUX, non utilisés ici.
    """
    group_ids = np.asarray(groups_image, dtype=int)
    if group_ids.size and (group_ids.min() < 0 or group_ids.max() >= len(entries)):
        raise ValueError(
            "Les groupes d'images ne correspondent pas aux positions des "
            "fichiers chargés : vérifier build_features_dataset()."
        )
    return np.asarray([e["id_site"] for e in entries])[group_ids]


def dataframe(X, indices, feature_names):
    """Noms identiques à l'entraînement et à la prédiction."""
    return pd.DataFrame(X[:, indices], columns=feature_names[indices].tolist())


def check_config(train_entries, test_entries):
    entries = train_entries + test_entries
    ids = [e["image_id"] for e in entries]
    files = [e["config_file"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("image_id global dupliqué dans sites_config.json")
    if len(files) != len(set(files)):
        raise ValueError("config_file dupliqué dans sites_config.json")
    train_sites = {e["id_site"] for e in train_entries}
    test_sites = {e["id_site"] for e in test_entries}
    overlap = train_sites & test_sites
    if overlap:
        raise ValueError(f"Fuite entre TRAIN et TEST : sites communs {overlap}")
    if len(train_sites) < N_SPLITS:
        raise ValueError(f"Il faut au moins {N_SPLITS} sites distincts dans TRAIN")


def run():
    with SITES_CONFIG_PATH.open(encoding="utf-8") as f:
        config = json.load(f)

    train_entries = sorted(config["train"], key=lambda e: e["image_id"])
    test_entries = sorted(config["test"], key=lambda e: e["image_id"])
    check_config(train_entries, test_entries)

    X_train_all, y_train_all, groups_train, names_train = (
        build_species_classification_dataset.build_features_dataset(
            config_files=[e["config_file"] for e in train_entries],
            Path_config=config["config_dir"],
        )
    )
    X_test_all, y_test_all, groups_test, names_test = (
        build_species_classification_dataset.build_features_dataset(
            config_files=[e["config_file"] for e in test_entries],
            Path_config=config["config_dir"],
        )
    )

    # Mettre tous les Pins ensemble
    y_train_all = np.where(np.isin(y_train_all, PIN_LABELS), 14, y_train_all)
    y_test_all = np.where(np.isin(y_test_all, PIN_LABELS), 14, y_test_all)

    if list(names_train) != list(names_test):
        raise ValueError("Caractéristiques ou ordre différents entre TRAIN et TEST")
    feature_names = np.asarray(names_train, dtype=str)
    if len(np.unique(feature_names)) != len(feature_names):
        raise ValueError("Les noms de caractéristiques doivent être uniques")


    
    fig, ax = class_train_test_set_distribution_plot.plot_class_distribution(
        X_train_all,
        y_train_all,
        X_test_all,
        y_test_all,
        output_path="distribution_essences",
        save=True,
        show=True,
    )


    keep_train = ~np.isin(y_train_all, EXCLUDED_LABELS)
    keep_test = ~np.isin(y_test_all, EXCLUDED_LABELS)
    X_train_all, y_train_all = X_train_all[keep_train], y_train_all[keep_train]
    groups_train = groups_train[keep_train]
    X_test_all, y_test_all = X_test_all[keep_test], y_test_all[keep_test]
    groups_test = groups_test[keep_test]
    if not len(y_train_all) or not len(y_test_all):
        raise ValueError("TRAIN ou TEST vide après exclusion des classes")

    groups_train_site = assign_site_groups(groups_train, train_entries)
    groups_test_site = assign_site_groups(groups_test, test_entries)
    print("TRAIN:", X_train_all.shape, "sites:", np.unique(groups_train_site))
    print("TEST :", X_test_all.shape, "sites:", np.unique(groups_test_site))
    class_distribution.display_class_distribution(y_train=y_train_all, y_test=y_test_all)

    # Pour l'évaluation finale, toutes les classes du TEST doivent exister dans TRAIN.
    unknown_test = np.setdiff1d(np.unique(y_test_all), np.unique(y_train_all))
    if unknown_test.size:
        raise ValueError(f"Classes du TEST absentes du TRAIN : {unknown_test.tolist()}")

    # Caractéristiques fixées à l'avance : indices dans l'ordre d'origine.
    selected_idx = np.asarray(SELECTED_FEATURE_IDS, dtype=int)
    if selected_idx.size == 0 or len(np.unique(selected_idx)) != len(selected_idx):
        raise ValueError("Les indices de caractéristiques doivent être uniques et non vides")
    if selected_idx.min() < 0 or selected_idx.max() >= len(feature_names):
        raise ValueError(
            f"Indices hors limites : {len(feature_names)} caractéristiques disponibles "
            f"(indices 0 à {len(feature_names) - 1})"
        )
    selected_features = feature_names[selected_idx].tolist()
    print(f"\nConfiguration fixe : alpha={ALPHA:.2f}, "
          f"nombre de caractéristiques={len(selected_idx)}")
    print("Indices retenus :", selected_idx.tolist())
    print("Caractéristiques retenues :", selected_features)

    # Validation croisée géographique : un site de validation par fold.
    cv_scores = []
    oof_true, oof_pred = [], []
    logo = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(groups=groups_train_site)

    for fold, (idx_fit, idx_val) in enumerate(
        logo.split(X_train_all, y_train_all, groups=groups_train_site), start=1
    ):
        site_val = np.unique(groups_train_site[idx_val])
        print(f"\n========== FOLD {fold}/{n_folds} ==========")
        print("Sites fit :", np.unique(groups_train_site[idx_fit]))
        print("Site val  :", site_val)

        X_fit, y_fit = maybe_subsample(X_train_all[idx_fit], y_train_all[idx_fit])
        X_val, y_val = X_train_all[idx_val], y_train_all[idx_val]
        fit_classes = np.unique(y_fit)
        missing = np.setdiff1d(np.unique(y_val), fit_classes)
        val_mask = np.isin(y_val, fit_classes)
        n_excluded = int((~val_mask).sum())
        if missing.size:
            print(f"ATTENTION : classes absentes du FIT : {missing.tolist()} "
                f"| pixels VAL exclus : {n_excluded}/{len(y_val)}")
        X_val, y_val = X_val[val_mask], y_val[val_mask]
        if len(y_val) == 0:
            print(f"Fold {fold} : validation vide après filtrage, fold ignoré")
            continue

        encoder = LabelEncoder().fit(y_fit)
        y_fit_enc = encoder.transform(y_fit)
        weights = get_weights(y_fit_enc, ALPHA)
        model = create_model()
        model.fit(
            dataframe(X_fit, selected_idx, feature_names),
            y_fit_enc,
            sample_weight=weights,
        )
        pred_enc = model.predict(dataframe(X_val, selected_idx, feature_names))
        pred = encoder.inverse_transform(pred_enc.astype(int))

        val_labels = np.unique(y_val)  # seulement les classes présentes dans ce site
        result = {
            "fold": fold,
            "site_val": ", ".join(site_val),
            "classes_val": val_labels.tolist(),
            "n_val_evaluated": len(y_val),
            "n_val_excluded": n_excluded,
            "balanced_accuracy": balanced_accuracy_score(y_val, pred),
            "macro_f1": f1_score(y_val, pred, labels=val_labels,
                                average="macro", zero_division=0),
            "accuracy": accuracy_score(y_val, pred),
            }
        cv_scores.append(result)
        oof_true.append(y_val)
        oof_pred.append(pred)
        print(f"Fold {fold} | BA={result['balanced_accuracy']:.4f} "
            f"| Macro F1={result['macro_f1']:.4f} "
            f"| Accuracy={result['accuracy']:.4f}")

    scores_df = pd.DataFrame(cv_scores)
    print("\n=== Scores CV par site ===")
    print(scores_df.to_string(index=False))
    print("\n=== Moyennes CV (chaque site compte autant) ===")
    print(scores_df[["balanced_accuracy", "macro_f1", "accuracy"]].mean().to_string())

    # Toutes les prédictions hors-fold réunies : vue globale par classe.
    oof_true = np.concatenate(oof_true)
    oof_pred = np.concatenate(oof_pred)
    print("\n=== CV globale (prédictions hors-fold réunies) ===")
    print(f"Balanced accuracy : {balanced_accuracy_score(oof_true, oof_pred):.4f}")
    print(classification_report(oof_true, oof_pred, zero_division=0))

    # Entraînement final : toutes les images TRAIN, aucun pixel TEST.
    X_train_sampled, y_train_sampled = maybe_subsample(X_train_all, y_train_all)

    classes, counts = np.unique(y_train_sampled, return_counts=True)
    for classe, count in zip(classes, counts):
        print(f"Classe {classe}: {count:,} pixels TRAIN")

    label_encoder = LabelEncoder().fit(y_train_all)
    y_train_encoded = label_encoder.transform(y_train_sampled)
    weights_final = get_weights(y_train_encoded, ALPHA)
    X_train_selected = dataframe(X_train_sampled, selected_idx, feature_names)
    X_test_selected = dataframe(X_test_all, selected_idx, feature_names)
    species_classifier = create_model()
    species_classifier.fit(X_train_selected, y_train_encoded, sample_weight=weights_final)
    y_pred_encoded = species_classifier.predict(X_test_selected)
    y_species_pred = label_encoder.inverse_transform(y_pred_encoded.astype(int))

    print("\n================ TEST INDÉPENDANT ================")
    print(f"Accuracy          : {accuracy_score(y_test_all, y_species_pred):.4f}")
    print(f"Balanced accuracy : {balanced_accuracy_score(y_test_all, y_species_pred):.4f}")
    print(f"Macro F1          : {f1_score(y_test_all, y_species_pred, average='macro', zero_division=0):.4f}")
    print(classification_report(
        y_test_all, y_species_pred, labels=label_encoder.classes_, zero_division=0
    ))
    cm = confusion_matrix(y_test_all, y_species_pred, labels=label_encoder.classes_)
    print("\nMatrice de confusion :\n", cm)
    cm_norm = confusion_matrix(
        y_test_all, y_species_pred, labels=label_encoder.classes_, normalize="true"
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(
        confusion_matrix=cm_norm, display_labels=label_encoder.classes_
    ).plot(ax=ax, cmap="Blues", values_format=".2f", xticks_rotation=45, colorbar=True)
    plt.title("Matrice de confusion normalisée – LightGBM")
    plt.tight_layout()
    plt.show()

    # Analyse des performances par site TEST.
    print("\n=== Performances par site TEST ===")
    for site in np.unique(groups_test_site):
        mask = groups_test_site == site
        print(
            f"{site}: pixels={mask.sum()} | "
            f"accuracy={accuracy_score(y_test_all[mask], y_species_pred[mask]):.4f} | "
            f"balanced_accuracy={balanced_accuracy_score(y_test_all[mask], y_species_pred[mask]):.4f}"
        )
    return species_classifier, selected_features, scores_df


if __name__ == "__main__":
    run()