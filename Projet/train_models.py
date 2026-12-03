from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")  # pas d'affichage à l'écran : sauvegarde PNG uniquement
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.pipeline import (
    load_dataset,
    build_preprocessor,
    attach_model
)

from src.evaluation_final import (
    compare_models,
    train_final_model
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_DIR = Path("data")
ARTIFACTS_DIR = Path("artifacts")

TRAIN_FINAL_PATH = DATA_DIR / "train_final.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

CV_DETAIL_PATH = ARTIFACTS_DIR / "cv_results_detail.csv"
CV_SUMMARY_PATH = ARTIFACTS_DIR / "cv_results_summary.csv"
VALIDATION_PATH_OUT = ARTIFACTS_DIR / "validation_final.csv"
CV_PLOT_PATH = ARTIFACTS_DIR / "cv_ap_comparison.png"

RANDOM_STATE = 42
N_SPLITS = 5
TOP_K = 5

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. FONCTIONS UTILITAIRES
# ==================================================


def evaluate_holdout(model, X, y, dataset_name):

    # Prédiction des classes
    y_pred = model.predict(X)

    # Probabilités de la classe positive (Purchased = 1)
    positive_index = list(model.classes_).index(1)

    y_scores = model.predict_proba(X)[:, positive_index]

    results = {
        "Dataset": dataset_name,

        "Precision": precision_score(
            y, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y, y_pred, zero_division=0
        ),

        "F1": f1_score(
            y, y_pred, zero_division=0
        ),

        "AP": average_precision_score(
            y, y_scores
        )
    }

    return results


def format_ap(row):
    """Formate AP_mean (et AP_std s'il est disponible)."""
    text = f"AP_mean = {row['AP_mean']:.4f}"
    if "AP_std" in row.index and pd.notna(row["AP_std"]):
        text += f"  (std = {row['AP_std']:.4f})"
    return text


def plot_cv_comparison(summary, best_name, path):
    """
    Graphique en points (dot plot) : une ligne par configuration,
    triée par AP_mean, la meilleure en haut.
    Barres d'erreur = AP_std si disponible.
    """
    df = summary.sort_values("AP_mean", ascending=True).reset_index(drop=True)

    colors = [
        "tab:blue" if name.startswith("ADA") else "tab:orange"
        for name in df["Model"]
    ]

    positions = list(range(len(df)))

    fig, ax = plt.subplots(figsize=(10, 0.32 * len(df) + 2))

    if "AP_std" in df.columns:
        ax.errorbar(
            df["AP_mean"], positions,
            xerr=df["AP_std"].fillna(0),
            fmt="none", ecolor="lightgray", capsize=2, zorder=1
        )

    ax.scatter(df["AP_mean"], positions, c=colors, s=45, zorder=2)

    # Entourer la meilleure configuration
    best_pos = df.index[df["Model"] == best_name][0]
    ax.scatter(
        [df.loc[best_pos, "AP_mean"]], [best_pos],
        s=190, facecolors="none", edgecolors="red",
        linewidths=2, zorder=3
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(df["Model"], fontsize=8)
    ax.set_xlabel(f"AP moyen ({N_SPLITS}-fold CV sur X_train)")
    ax.set_title("Comparaison des configurations selon AP_mean")
    ax.grid(axis="x", alpha=0.3)

    legend_items = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:blue",
               markersize=8, label="AdaBoost"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:orange",
               markersize=8, label="CatBoost"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor="red", markeredgewidth=2, markersize=11,
               label="Meilleure configuration"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ==================================================
# 3. CHARGEMENT DES DATASETS
# ==================================================

print("\n========== CHARGEMENT DES DONNEES ==========")

train_data = load_dataset(TRAIN_FINAL_PATH)

validation_data = load_dataset(VALIDATION_PATH)

X_train = train_data.X
y_train = train_data.y

X_val = validation_data.X
y_val = validation_data.y

if y_train is None:
    raise ValueError(
        "La colonne Purchased est absente de train_final.csv."
    )

if y_val is None:
    raise ValueError(
        "La colonne Purchased est absente de validation.csv."
    )

print("Train final :", X_train.shape)
print("Validation  :", X_val.shape)

print("\nDistribution de Purchased :")
print("Train final :", y_train.value_counts(normalize=True).round(4).to_dict())
print("Validation  :", y_val.value_counts(normalize=True).round(4).to_dict())

# ==================================================
# 4. CONSTRUCTION DES PREPROCESSORS
# ==================================================


def make_preprocessor():
    """
    Preprocessor pour modèles à base d'arbres (AdaBoost, CatBoost) :
    pas de standardisation nécessaire.

    Une nouvelle instance est créée pour CHAQUE configuration afin
    qu'aucun état appris ne soit partagé entre pipelines.
    Le preprocessor est intégré dans le Pipeline : il est donc
    réappris sur la partie entraînement de chaque fold.
    """
    return build_preprocessor(
        fe_level=2,
        impute_strategy="median",
        categorical_impute="most_frequent",
        scale_numeric=False,
        rare_min_frequency=0.01,
        warn_invalid=True,
        monitor_drift=True
    )


# ==================================================
# 5. DEFINITION DES CONFIGURATIONS
# ==================================================

configurations = {}

# ==============================================
# 1. ADABOOST (4 x 4 = 16 configurations)
# ==============================================

ADA_N_ESTIMATORS = [50, 100, 200, 300]
ADA_LEARNING_RATES = [0.01, 0.1, 0.5, 1.0]

for n_est in ADA_N_ESTIMATORS:
    for lr in ADA_LEARNING_RATES:

        name = f"ADA_n{n_est}_lr{lr}"

        configurations[name] = attach_model(
            make_preprocessor(),
            AdaBoostClassifier(
                n_estimators=n_est,
                learning_rate=lr,
                random_state=RANDOM_STATE
            )
        )

# ==============================================
# 2. CATBOOST (2 x 2 x 2 x 2 = 16 configurations)
# ==============================================

CAT_ITERATIONS = [200, 500]
CAT_DEPTHS = [4, 6]
CAT_LEARNING_RATES = [0.03, 0.1]
CAT_L2_LEAF_REG = [3, 10]

for iterations in CAT_ITERATIONS:
    for depth in CAT_DEPTHS:
        for lr in CAT_LEARNING_RATES:
            for l2 in CAT_L2_LEAF_REG:

                name = f"CAT_it{iterations}_d{depth}_lr{lr}_l2{l2}"

                configurations[name] = attach_model(
                    make_preprocessor(),
                    CatBoostClassifier(
                        iterations=iterations,
                        depth=depth,
                        learning_rate=lr,
                        l2_leaf_reg=l2,
                        random_seed=RANDOM_STATE,
                        thread_count=-1,
                        verbose=0,
                        allow_writing_files=False
                    )
                )

# ==================================================
# 6. CROSS-VALIDATION (X_train UNIQUEMENT)
# ==================================================

n_configs = len(configurations)
n_ada = sum(name.startswith("ADA") for name in configurations)
n_cat = sum(name.startswith("CAT") for name in configurations)

print("\n========== CROSS-VALIDATION ==========")
print(f"{n_configs} configurations testées "
      f"({n_ada} AdaBoost + {n_cat} CatBoost)")
print(f"{N_SPLITS}-fold CV sur X_train, métrique de sélection : AP_mean")
print("Lancement de la CV pour les 32 configurations...\n")

# Une seule exécution de compare_models pour toutes les configurations.
# La CV reste strictement identique : chaque configuration est évaluée
# sur les mêmes folds de X_train.
results_detail, results_summary = compare_models(
    models=configurations,
    X=X_train,
    y=y_train,
    n_splits=N_SPLITS
)

# Classement selon AP moyen
results_summary = results_summary.sort_values(
    by="AP_mean",
    ascending=False
).reset_index(drop=True)

# ==================================================
# 7. SAUVEGARDE DES RESULTATS CV
# ==================================================

results_detail.to_csv(CV_DETAIL_PATH, index=False)
results_summary.to_csv(CV_SUMMARY_PATH, index=False)

# ==================================================
# 8. TOP 5 ET MEILLEURE CONFIGURATION (CV UNIQUEMENT)
# ==================================================

print(f"\n========== TOP {TOP_K} ==========")

for rank, (_, row) in enumerate(
    results_summary.head(TOP_K).iterrows(), start=1
):
    print(f"{rank}. {row['Model']:<34} {format_ap(row)}")

best_row = results_summary.iloc[0]
best_name = best_row["Model"]
best_cv_ap = best_row["AP_mean"]

print("\n========== BEST CONFIGURATION ==========")
print("Model   :", best_name)
print(f"AP_mean : {best_cv_ap:.4f}")

if "AP_std" in results_summary.columns:
    print(f"AP_std  : {best_row['AP_std']:.4f}")

# ==================================================
# 9. GRAPHIQUE DE COMPARAISON
# ==================================================

plot_cv_comparison(results_summary, best_name, CV_PLOT_PATH)

# ==================================================
# 10. REENTRAINEMENT SUR TOUT X_train
# ==================================================

# clone() garantit un pipeline non entraîné
best_model = clone(configurations[best_name])

final_model = train_final_model(
    best_model,
    X_train,
    y_train
)

# ==================================================
# 11. EVALUATION HOLD-OUT SUR X_val (MODELE DEJA CHOISI)
# ==================================================

validation_results = evaluate_holdout(
    final_model,
    X_val,
    y_val,
    "Validation"
)

print("\n========== VALIDATION ==========")
print(f"Precision : {validation_results['Precision']:.4f}")
print(f"Recall    : {validation_results['Recall']:.4f}")
print(f"F1        : {validation_results['F1']:.4f}")
print(f"AP        : {validation_results['AP']:.4f}")

validation_df = pd.DataFrame([{
    "Model": best_name,
    "Precision": validation_results["Precision"],
    "Recall": validation_results["Recall"],
    "F1": validation_results["F1"],
    "AP": validation_results["AP"]
}])

validation_df.to_csv(VALIDATION_PATH_OUT, index=False)

# ==================================================
# 12. RESUME
# ==================================================

print("\n========== FICHIERS GENERES ==========")
print(f"- {CV_DETAIL_PATH}")
print(f"- {CV_SUMMARY_PATH}")
print(f"- {VALIDATION_PATH_OUT}")
print(f"- {CV_PLOT_PATH}")

print("\nX_val n'a servi qu'à évaluer le modèle déjà choisi.")
print("X_test n'a pas été utilisé.")
print("\n========== FIN DES EXPERIMENTATIONS ==========")