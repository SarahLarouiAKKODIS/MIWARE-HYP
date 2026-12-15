
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib import patheffects


def plot_class_distribution(
    X_train,
    y_train,
    X_test,
    y_test,
    class_map=None,
    output_path="distribution_classes_train_test",
    save=True,
    show=True,
):
    """
    Affiche la distribution des classes dans les ensembles
    d'entraînement et de test.

    Parameters
    ----------
    X_train, X_test : array-like
        Matrices de caractéristiques.
    y_train, y_test : array-like
        Labels des classes.
    class_map : dict, optional
        Correspondance {nom_classe: identifiant}.
    output_path : str
        Chemin de sortie sans extension.
    save : bool
        Sauvegarder en PNG et PDF.
    show : bool
        Afficher la figure.

    Returns
    -------
    fig, ax
        Figure et axe Matplotlib.
    """

    if class_map is None:
        class_map = {
            "Sapin, épicéa": 1,
            "Châtaignier": 2,
            "Chênes décidus": 3,
            "Chênes sempervirents": 4,
            "Douglas": 6,
            "Hêtre": 8,
            "Peuplier": 12,
            "Pin": 14,
        }

    # =====================================================
    # 1. Distribution des classes
    # =====================================================

    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()

    if len(X_train) != len(y_train):
        raise ValueError("X_train et y_train ont des tailles différentes.")

    if len(X_test) != len(y_test):
        raise ValueError("X_test et y_test ont des tailles différentes.")

    class_names = list(class_map.keys())
    class_ids = list(class_map.values())

    train_counts = np.array([
        np.sum(y_train == class_id)
        for class_id in class_ids
    ])

    test_counts = np.array([
        np.sum(y_test == class_id)
        for class_id in class_ids
    ])

    if len(y_train) == 0 or len(y_test) == 0:
        raise ValueError("Les ensembles train et test doivent être non vides.")

    train_pct = 100 * train_counts / len(y_train)
    test_pct = 100 * test_counts / len(y_test)

    # Filtrer uniquement les classes considérées
    train_mask = np.isin(y_train, class_ids)
    test_mask = np.isin(y_test, class_ids)

    y_train = y_train[train_mask]
    y_test = y_test[test_mask]

    # Recalculer les distributions après filtrage
    train_counts = np.array([
        np.sum(y_train == class_id)
        for class_id in class_ids
    ])

    test_counts = np.array([
        np.sum(y_test == class_id)
        for class_id in class_ids
    ])

    train_pct = 100 * train_counts / len(y_train)
    test_pct = 100 * test_counts / len(y_test)

    # Affichage des distributions
    print(f"Total TRAIN : {len(y_train):,} pixels")
    print(f"Total TEST  : {len(y_test):,} pixels")

    for i, name in enumerate(class_names):
        print(
            f"{class_ids[i]:2d} - {name:25s} | "
            f"Train: {train_counts[i]:8d} ({train_pct[i]:5.2f}%) | "
            f"Test: {test_counts[i]:8d} ({test_pct[i]:5.2f}%)"
        )

    # =====================================================
    # 2. Figure
    # =====================================================

    with plt.rc_context({"font.family": "DejaVu Sans"}):

        fig, ax = plt.subplots(
            figsize=(17, 8.5),
            facecolor="white"
        )

        fig.subplots_adjust(
            left=0.075,
            right=0.80,
            bottom=0.21,
            top=0.89
        )

        x = np.arange(len(class_ids))
        width = 0.35

        dark_blue = "#205a94"
        light_blue = "#85b8ee"

        # Axe logarithmique
        y_min = 1000
        max_count = max(train_counts.max(), test_counts.max())

        ax.set_yscale("log")
        ax.set_ylim(y_min, max(max_count * 3, y_min * 10))

        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)

        # Barres
        bars_train = ax.bar(
            x - width / 2,
            train_counts,
            width,
            color=dark_blue,
            label="Train (pixels)",
            zorder=2
        )

        bars_test = ax.bar(
            x + width / 2,
            test_counts,
            width,
            color=light_blue,
            label="Test (pixels)",
            zorder=2
        )

        # =================================================
        # 3. Effectifs et pourcentages
        # =================================================

        for bars, percentages, marker_color, text_color in [
            (bars_train, train_pct, "#08783c", "#dcf5ba"),
            (bars_test, test_pct, "#84bf56", "#175e30"),
        ]:
            for bar, pct in zip(bars, percentages):

                cx = bar.get_x() + bar.get_width() / 2
                height = bar.get_height()

                if height <= 0:
                    continue

                # Position du point à l'intérieur de la barre
                y_marker = np.exp(
                    np.log(y_min)
                    + 0.27 * (
                        np.log(max(height, y_min))
                        - np.log(y_min)
                    )
                )

                ax.scatter(
                    cx,
                    y_marker,
                    s=85,
                    color=marker_color,
                    edgecolor="white",
                    linewidth=1.3,
                    zorder=5
                )

                txt = ax.annotate(
                    f"{pct:.2f} %",
                    (cx, y_marker),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                    color=text_color,
                    zorder=6
                )

                txt.set_path_effects([
                    patheffects.withStroke(
                        linewidth=2.3,
                        foreground=(
                            dark_blue
                            if marker_color == "#08783c"
                            else "#ffffff"
                        )
                    )
                ])

                # Effectif au-dessus de la barre
                ax.annotate(
                    f"{int(height):,}".replace(",", " "),
                    (cx, height),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9.5,
                    fontweight="bold"
                )

        # =================================================
        # 4. Axes et titre
        # =================================================

        ax.set_xticks(
            x,
            [
                f"{class_id}\n{name}"
                for class_id, name in zip(
                    class_ids, class_names
                )
            ],
            fontsize=10
        )

        ax.set_ylabel(
            "Nombre de pixels (échelle logarithmique)",
            fontsize=12,
            color=dark_blue
        )

        ax.set_xlabel(
            "Classe (essence forestière)",
            fontsize=12,
            labelpad=14
        )

        ax.set_title(
            "Distribution des classes dans les splits "
            "d'entraînement et de test",
            fontsize=17,
            fontweight="bold",
            pad=23
        )

        # =================================================
        # 5. Légende
        # =================================================

        handles = [
            Patch(
                color=dark_blue,
                label="Train (pixels)"
            ),
            Patch(
                color=light_blue,
                label="Test (pixels)"
            ),
            Line2D(
                [0], [0],
                marker="o",
                linestyle="",
                markerfacecolor="#08783c",
                markeredgecolor="white",
                markersize=10,
                label="Train (%)"
            ),
            Line2D(
                [0], [0],
                marker="o",
                linestyle="",
                markerfacecolor="#84bf56",
                markeredgecolor="white",
                markersize=10,
                label="Test (%)"
            )
        ]

        fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(0.985, 0.84),
            frameon=True,
            fontsize=11
        )

        # =================================================
        # 6. Correspondance des classes
        # =================================================

        class_text = (
            "Correspondance des classes\n"
            "(considérées dans cette étude)\n\n"
            + "\n".join(
                f"{class_id} : {name}"
                for class_id, name in zip(
                    class_ids, class_names
                )
            )
        )

        fig.text(
            0.825,
            0.57,
            class_text,
            ha="left",
            va="top",
            fontsize=10,
            linespacing=1.55,
            bbox=dict(
                boxstyle="round,pad=.65",
                facecolor="#fbfcfd",
                edgecolor="#d4d8dc"
            )
        )

        # =================================================
        # 7. Sauvegarde
        # =================================================

        if save:
            fig.savefig(
                f"{output_path}.png",
                dpi=300,
                bbox_inches="tight",
                facecolor="white"
            )

            fig.savefig(
                f"{output_path}.pdf",
                bbox_inches="tight",
                facecolor="white"
            )

        if show:
            plt.show()

    return fig, ax
