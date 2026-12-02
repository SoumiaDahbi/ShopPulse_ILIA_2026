
from __future__ import annotations

import re
from collections import namedtuple
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from src.cleaning import (
    NUMERIC_COLS,
    LOG1P_COLS,
    InvalidToNaN,
    OutlierHandler,
)
from src.features import CAT_COLS, construction


# ==================================================
# 1. CONSTANTES
# ==================================================

TARGET = "Purchased"
ID_COL = "SessionId"

BINARY_COLS = ["Weekend"]

FEATURE_COLS = NUMERIC_COLS + CAT_COLS + BINARY_COLS

Dataset = namedtuple("Dataset", ["X", "y", "ids"])


# ==================================================
# 2. SELECTION DES FEATURES
# ==================================================

def select_features(X) -> pd.DataFrame:
    """Conserver uniquement les variables explicatives."""

    X = pd.DataFrame(X)

    missing = [c for c in FEATURE_COLS if c not in X.columns]

    if missing:
        raise KeyError(
            f"Colonnes explicatives manquantes : {missing}"
        )

    return X[FEATURE_COLS].copy()


# ==================================================
# 3. NORMALISATION DES CODES CATEGORIELS
# ==================================================

def normalize_category_codes(X: pd.DataFrame) -> pd.DataFrame:
    """Uniformiser les codes catégoriels."""

    X = X.copy()

    for col in CAT_COLS:
        text = X[col].astype("string").str.strip()

        numeric = pd.to_numeric(text, errors="coerce")

        integral = numeric.notna() & (numeric % 1 == 0)

        text = text.mask(
            integral,
            numeric.round().astype("Int64").astype("string")
        ) 

        X[col] = text.astype(object).where(text.notna(), np.nan)

    return X


# ==================================================
# 4. SELECTION DES COLONNES NUMERIQUES
# ==================================================

def numeric_columns(X: pd.DataFrame) -> list:
    """Sélectionner les colonnes numériques."""

    return [
        col for col in X.columns
        if col not in CAT_COLS and col not in BINARY_COLS
    ]


# ==================================================
# 5. FORMATAGE FINAL DES FEATURES
# ==================================================

class OutputFrameFormatter(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        sanitize=True,
        dtype="float64",
        pattern=r"[^0-9A-Za-z_]+",
        replacement="_"
    ):
        self.sanitize = sanitize
        self.dtype = dtype
        self.pattern = pattern
        self.replacement = replacement

    def fit(self, X, y=None):

        X = pd.DataFrame(X)

        names = [str(c) for c in X.columns]

        if self.sanitize:
            cleaned = [
                re.sub(self.pattern, self.replacement, name)
                for name in names
            ]
        else:
            cleaned = list(names)

        counts = {}
        unique = []
        taken = set(cleaned)

        for name in cleaned:

            if name in counts:

                counts[name] += 1
                candidate = f"{name}_{counts[name]}"

                while candidate in taken:
                    counts[name] += 1
                    candidate = f"{name}_{counts[name]}"

                taken.add(candidate)
                unique.append(candidate)

            else:
                counts[name] = 0
                unique.append(name)

        self.feature_names_in_ = np.asarray(names, dtype=object)
        self.feature_names_out_ = np.asarray(unique, dtype=object)
        self.n_features_in_ = len(names)

        return self

    def transform(self, X):

        check_is_fitted(self, "feature_names_out_")

        X = pd.DataFrame(X)

        if list(map(str, X.columns)) != list(self.feature_names_in_):
            raise ValueError(
                "Les colonnes reçues diffèrent de celles vues pendant fit"
            )

        out = X.astype(self.dtype)

        values = out.to_numpy()

        if np.isinf(values).any():

            bad = [
                str(c)
                for c, flag in zip(
                    out.columns,
                    np.isinf(values).any(axis=0)
                )
                if flag
            ]

            raise ValueError(
                f"Valeurs infinies détectées dans : {bad}"
            )

        out.columns = self.feature_names_out_

        return out

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "feature_names_out_")

        return self.feature_names_out_


# ==================================================
# 6. CHARGEMENT DES DONNEES
# ==================================================

def load_dataset(source) -> Dataset:

    df = (
        source.copy()
        if isinstance(source, pd.DataFrame)
        else pd.read_csv(source)
    )

    y = df[TARGET].copy() if TARGET in df.columns else None

    ids = df[ID_COL].copy() if ID_COL in df.columns else None

    X = df.drop(
        columns=[
            c for c in (TARGET, ID_COL)
            if c in df.columns
        ]
    )

    return Dataset(X, y, ids)


# ==================================================
# 7. CONSTRUCTION DU PREPROCESSING
# ==================================================

def build_preprocessor(
    fe_level=2,
    impute_strategy="median",
    categorical_impute="most_frequent",
    scale_numeric=True,
    rare_min_frequency=0.01,
    log_cols=None,
    warn_invalid=True,
    monitor_drift=True,
    sanitize_feature_names=True,
    output_dtype="float64"
) -> Pipeline:

    # Vérifier le niveau de Feature Engineering
    if fe_level not in (0, 1, 2):
        raise ValueError("fe_level doit être 0, 1 ou 2")

    # Colonnes à transformer avec log1p
    selected_log_cols = (
        list(LOG1P_COLS)
        if log_cols is None
        else list(log_cols)
    )

    # Préprocessing numérique
    numeric_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy=impute_strategy,
                keep_empty_features=True
            )
        )
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_transformer = Pipeline(numeric_steps)

    # Préprocessing catégoriel
    categorical_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy=categorical_impute,
                keep_empty_features=True
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=rare_min_frequency,
                sparse_output=False,
                dtype=np.float64
            )
        )
    ])

    # Préprocessing binaire
    binary_transformer = SimpleImputer(
        strategy="most_frequent",
        keep_empty_features=True
    )

    # Combinaison des transformations
    encoder = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, CAT_COLS),
            ("bin", binary_transformer, BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    ).set_output(transform="pandas")

    # Pipeline final de preprocessing
    return Pipeline([
        ("select", FunctionTransformer(select_features)),
        ("invalid", InvalidToNaN(warn=warn_invalid)),
        ("codes", FunctionTransformer(normalize_category_codes)),
        ("feature_engineering", construction(fe_level)),
        (
            "log",
            OutlierHandler(
                log_cols=selected_log_cols,
                monitor=monitor_drift
            )
        ),
        ("encode", encoder),
        (
            "format",
            OutputFrameFormatter(
                sanitize=sanitize_feature_names,
                dtype=output_dtype
            )
        )
    ])


# ==================================================
# 8. ASSOCIATION PREPROCESSING + MODELE
# ==================================================

def attach_model(preprocessor: Pipeline, estimator) -> Pipeline:

    return Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("model", clone(estimator))
    ])


# ==================================================
# 9. SAUVEGARDE DU MODELE COMPLET
# ==================================================

def save_model(model: Pipeline, path) -> Path:

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    return path


# ==================================================
# 10. CHARGEMENT DU MODELE COMPLET
# ==================================================

def load_model(path) -> Pipeline:

    return joblib.load(path)
