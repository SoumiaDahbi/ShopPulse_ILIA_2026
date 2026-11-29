from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cleaning import LOG1P_COLS, NUMERIC_COLS, InvalidToNaN, OutlierHandler, safe_divide


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Crée des variables dérivées sur l'échelle BRUTE (avant log1p et scaling)."""

    def __init__(self, add_ratios: bool = True):
        self.add_ratios = add_ratios

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X_df.columns, dtype=object)
        self.n_features_in_ = X_df.shape[1]
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        page_cols = [c for c in ["AdminPages", "InfoPages", "CatalogPages"] if c in df.columns]
        time_cols = [c for c in ["AdminTimeSec", "InfoTimeSec", "CatalogTimeSec"] if c in df.columns]

        if page_cols:
            df["total_pages"] = df[page_cols].sum(axis=1, min_count=1)
        if time_cols:
            df["total_time"] = df[time_cols].sum(axis=1, min_count=1)

        if self.add_ratios:
            if {"CatalogTimeSec", "CatalogPages"}.issubset(df.columns):
                df["time_per_page_catalog"] = safe_divide(df["CatalogTimeSec"], df["CatalogPages"], default=0.0)
            if {"ExitRate", "BounceRate"}.issubset(df.columns):
                df["exit_sur_bounce"] = safe_divide(df["ExitRate"], df["BounceRate"], default=0.0)
            if {"EngagementValue", "total_pages"}.issubset(df.columns):
                df["engagement_par_page"] = safe_divide(df["EngagementValue"], df["total_pages"], default=0.0)

        return df

    def get_feature_names_out(self, input_features=None):
        base = list(self.feature_names_in_ if input_features is None else input_features)
        extra = ["total_pages", "total_time"]
        if self.add_ratios:
            extra.extend(["time_per_page_catalog", "exit_sur_bounce", "engagement_par_page"])

        seen = set(base)
        for col in extra:
            if col not in seen:
                base.append(col)
                seen.add(col)
        return np.asarray(base, dtype=object)


def build_preprocessing_pipeline(
    num_cols=None,
    cat_cols=None,
    bin_cols=None,
    log_cols=None,
    add_ratios: bool = True,
    scale_numeric: bool = True,
    impute_numeric: bool = True,
    dense_output: bool = False,
):
    """Pipeline complet :
    InvalidToNaN -> FeatureBuilder -> OutlierHandler -> ColumnTransformer
    """
    if num_cols is None:
        num_cols = list(NUMERIC_COLS) + [
            "total_pages",
            "total_time",
            *(["time_per_page_catalog", "exit_sur_bounce", "engagement_par_page"] if add_ratios else []),
        ]
    if cat_cols is None:
        cat_cols = ["CampaignType", "CustomerType", "DeviceOS", "BrowserCode", "GeoZone", "EntryChannel"]
    if bin_cols is None:
        bin_cols = ["Weekend"]
    if log_cols is None:
        log_cols = list(LOG1P_COLS)

    num_steps = []
    if impute_numeric:
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    num_transformer = Pipeline(num_steps) if num_steps else "passthrough"

    transformers = []
    if num_cols:
        transformers.append(("num", num_transformer, list(num_cols)))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense_output), list(cat_cols))
        )
    if bin_cols:
        transformers.append(("bin", "passthrough", list(bin_cols)))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    return Pipeline(
        steps=[
            ("invalid_to_nan", InvalidToNaN()),
            ("feature_builder", FeatureBuilder(add_ratios=add_ratios)),
            ("outlier_handler", OutlierHandler(log_cols=log_cols)),
            ("preprocessor", preprocessor),
        ]
    )


if __name__ == "__main__":
    data_path = "Projet/data/train_final.csv"
    df = pd.read_csv(data_path)
    target_col = "Purchased"
    X = df.drop(columns=[target_col]) if target_col in df.columns else df

    pipe = build_preprocessing_pipeline(dense_output=True)
    X_trans = pipe.fit_transform(X)
    print("Input shape :", X.shape)
    print("Output shape:", X_trans.shape)
    print("NaN count   :", np.isnan(X_trans).sum())