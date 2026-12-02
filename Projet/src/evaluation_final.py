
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

        # Séparation des données
        if hasattr(X, "iloc"):
            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]
        else:
            X_train = X[train_idx]
            X_val = X[val_idx]

        if hasattr(y, "iloc"):
            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]
        else:
            y_train = y[train_idx]
            y_val = y[val_idx]

        # Nouveau pipeline pour chaque fold
        model_fold = clone(model)

        # Entraînement
        model_fold.fit(X_train, y_train)

        # Prédiction des classes
        y_pred = model_fold.predict(X_val)

        # Scores pour Average Precision
        if hasattr(model_fold, "predict_proba"):

            positive_index = list(
                model_fold.classes_
            ).index(1)

            y_scores = model_fold.predict_proba(X_val)[
                :, positive_index
            ]

        elif hasattr(model_fold, "decision_function"):

            y_scores = model_fold.decision_function(X_val)

        else:
            raise ValueError(
                "Le modèle doit fournir predict_proba "
                "ou decision_function"
            )

        # Métriques
        results.append({
            "Fold": fold,
            "Precision": precision_score(
                y_val, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, y_pred, zero_division=0
            ),
            "F1": f1_score(
                y_val, y_pred, zero_division=0
            ),
            "AP": average_precision_score(
                y_val, y_scores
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

        summary.append({
            "Model": name,
            "AP_mean": scores["AP"].mean(),
            "AP_std": scores["AP"].std(),
            "Precision_mean": scores["Precision"].mean(),
            "Recall_mean": scores["Recall"].mean(),
            "F1_mean": scores["F1"].mean()
        })

    results_detail = pd.concat(
        all_results,
        ignore_index=True
    )

    results_summary = pd.DataFrame(summary)

    results_summary = results_summary.sort_values(
        by="AP_mean",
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