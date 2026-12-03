
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


# ==================================================
# 1. EVALUATION PAR VALIDATION CROISEE
# ==================================================

def evaluate_cv(model, X, y, n_splits=5):

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    results = []

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(X, y), start=1
    ):

        # Séparation des données du fold
        if hasattr(X, "iloc"):
            X_train_fold = X.iloc[train_idx]
            X_valid_fold = X.iloc[val_idx]
        else:
            X_train_fold = X[train_idx]
            X_valid_fold = X[val_idx]

        if hasattr(y, "iloc"):
            y_train_fold = y.iloc[train_idx]
            y_valid_fold = y.iloc[val_idx]
        else:
            y_train_fold = y[train_idx]
            y_valid_fold = y[val_idx]

        # Nouveau pipeline pour ce fold
        model_fold = clone(model)

        # Entraînement uniquement sur les données d'entraînement du fold
        model_fold.fit(X_train_fold, y_train_fold)

        # --------------------------------------------------
        # Scores sur TRAIN et VALIDATION du fold
        # --------------------------------------------------
        if hasattr(model_fold, "predict_proba"):
            positive_index = list(model_fold.classes_).index(1)

            train_scores = model_fold.predict_proba(
                X_train_fold
            )[:, positive_index]

            valid_scores = model_fold.predict_proba(
                X_valid_fold
            )[:, positive_index]

        elif hasattr(model_fold, "decision_function"):
            train_scores = model_fold.decision_function(X_train_fold)
            valid_scores = model_fold.decision_function(X_valid_fold)

        else:
            raise ValueError(
                "Le modèle doit fournir predict_proba "
                "ou decision_function"
            )

        # Prédictions de classes uniquement sur validation
        y_pred_valid = model_fold.predict(X_valid_fold)

        results.append({
            "Fold": fold,

            # Diagnostic : performance sur les données vues pendant fit
            "AP_train": average_precision_score(
                y_train_fold, train_scores
            ),

            # Performance CV utilisée pour la sélection
            "AP_valid": average_precision_score(
                y_valid_fold, valid_scores
            ),

            "Precision": precision_score(
                y_valid_fold, y_pred_valid, zero_division=0
            ),
            "Recall": recall_score(
                y_valid_fold, y_pred_valid, zero_division=0
            ),
            "F1": f1_score(
                y_valid_fold, y_pred_valid, zero_division=0
            )
        })

    return pd.DataFrame(results)


# ==================================================
# 2. COMPARAISON DE PLUSIEURS MODELES
# ==================================================

def compare_models(models, X, y, n_splits=5):

    all_results = []
    summary = []

    for name, model in models.items():

        print(f"\nEvaluation du modèle : {name}")

        scores = evaluate_cv(
            model,
            X,
            y,
            n_splits=n_splits
        )

        scores.insert(0, "Model", name)
        all_results.append(scores)

        ap_train_mean = scores["AP_train"].mean()
        ap_valid_mean = scores["AP_valid"].mean()

        summary.append({
            "Model": name,
            "AP_train_mean": ap_train_mean,
            "AP_train_std": scores["AP_train"].std(),
            "AP_valid_mean": ap_valid_mean,
            "AP_valid_std": scores["AP_valid"].std(),
            "AP_gap": ap_train_mean - ap_valid_mean,
            "Precision_mean": scores["Precision"].mean(),
            "Recall_mean": scores["Recall"].mean(),
            "F1_mean": scores["F1"].mean()
        })

    results_detail = pd.concat(
        all_results,
        ignore_index=True
    )

    results_summary = pd.DataFrame(summary)

    # AP_valid_mean est la métrique de sélection.
    # AP_gap sert au diagnostic du surapprentissage.
    results_summary = results_summary.sort_values(
        by="AP_valid_mean",
        ascending=False
    ).reset_index(drop=True)

    return results_detail, results_summary


def train_final_model(model, X, y):
    """
    Entraîner le modèle retenu sur toutes les données.
    """
    final_model = clone(model)
    final_model.fit(X, y)

    return final_model

# ==================================================
# 4. PREDICTION SUR LES DONNEES TEST
# ==================================================

def predict_test(model, X_test):

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Le modèle doit posséder predict_proba()."
        )

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X_test)[
        :, positive_index
    ]

    return probabilities


# ==================================================
# 5. GENERATION DU FICHIER SUBMISSION
# ==================================================

def create_submission(model, X_test, test_ids, output_path):

    probabilities = predict_test(model, X_test)

    submission = pd.DataFrame({
        "SessionId": test_ids,
        "Purchased_Probability": probabilities
    })

    submission.to_csv(output_path, index=False)

    return submission