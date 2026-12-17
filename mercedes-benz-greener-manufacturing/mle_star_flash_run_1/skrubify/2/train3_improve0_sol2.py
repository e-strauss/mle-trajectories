import itertools

import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from skrub import selectors as s


class CategoricalPairInteractions(TransformerMixin, BaseEstimator):
    """Append the original named pairs in source-column order."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        categorical = X.select_dtypes(exclude=["number", "bool"]).columns[:5]
        for left, right in itertools.combinations(categorical, 2):
            result[f"inter_{left}_{right}"] = (
                result[left].astype(str)
                + "_"
                + result[right].astype(str)
            )
        return result


class FoldReferenceLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder vocabulary from fold-training plus test."""

    def fit(self, X, y=None, *, test_values=None):
        def fit_column(column):
            if test_values is not None and column.name in test_values.columns:
                # Preserve the source list/set path: its dtype coercion also
                # determines how LabelEncoder treats missing string values.
                values = list(set(column).union(set(test_values[column.name])))
            else:
                values = column
            return LabelEncoder().fit(values)

        self.encoders_ = X.apply(fit_column, result_type="reduce")
        return self

    def fit_transform(self, X, y=None, *, test_values=None):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X

        def encode_column(column):
            encoder = self.encoders_[column.name]
            # LabelEncoder.transform casts to classes_.dtype before encoding.
            # Unknown outer-held-out levels keep the fold-local -1 fallback.
            values = np.asarray(column, dtype=encoder.classes_.dtype)
            codes = pd.Index(encoder.classes_).get_indexer(values)
            return pd.Series(codes, index=column.index, name=column.name)

        return X.apply(encode_column)

class GetXY(TransformerMixin, BaseEstimator):
    """Split only the current fold's training rows for early stopping."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class FullBoosterXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # The source xgb.train used DMatrix, including with tree_method="hist".
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # The original used every retained tree, including patience rounds.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Record both documented input reads. The test table contributes only
    # source reference vocabularies/counts; omit test predictions/submissions.
    # Drop the environment-only exists guard, not the reference contribution.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)
    test = test.drop(columns=["ID"], errors="ignore")

    # 2. Prepare Data — keep the raw target and reproduce the original
    #    unstratified 80/20 holdout, including its exact validation rows.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the two ensemble members.
    numeric = X.select_dtypes(include=["number", "bool"])
    matrix = numeric.fillna(0).to_numpy()
    with_sparsity = X.assign(
        row_active_sum=matrix.skb.apply_func(np.sum, axis=1),
        row_active_count=(matrix > 0).skb.apply_func(np.sum, axis=1),
        row_zero_count=(matrix == 0).skb.apply_func(np.sum, axis=1),
        row_mean=matrix.skb.apply_func(np.mean, axis=1),
        row_std=matrix.skb.apply_func(np.std, axis=1, ddof=0),
    )
    with_sparsity = (numeric.shape[1] > 0).skb.if_else(with_sparsity, X)
    features = with_sparsity.skb.apply(
        CategoricalPairInteractions(), no_wrap=True
    )

    numeric_features = features.select_dtypes(include=["number", "bool"])
    categorical_features = features.select_dtypes(exclude=["number", "bool"])
    cat_features = categorical_features.columns.tolist()
    # Preserve source astype(str), including pandas 3 missing values.
    categorical_strings = categorical_features.astype(str)
    X_cb = numeric_features.skb.concat([categorical_strings], axis=1)[
        features.columns
    ]

    # Fit the source original+pair vocabulary on outer-training plus test;
    # scored rows do not contribute. The test pairs use the same source names.
    raw_categories = X.select_dtypes(exclude=["number", "bool"])
    reference_categories = test[raw_categories.columns].astype(str)
    reference_pairs = reference_categories.skb.apply(
        CategoricalPairInteractions(), no_wrap=True
    )
    codes = categorical_strings.skb.apply(
        FoldReferenceLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": reference_pairs},
    )
    X_xgb = numeric_features.skb.concat([codes], axis=1)[features.columns]
    X_xgb = X_xgb[features.columns].apply(pd.to_numeric, errors="coerce").fillna(0)

    # The original early-stopped on the scored holdout. Keep the stopping
    # patience, but use a separate 80/20 split of the fold's training rows.
    # Using the same seed in both branches gives both models the same rows.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_pred = cb_parts["X"].skb.apply(
        CatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_pred = xgb_parts["X"].skb.apply(
        FullBoosterXGBRegressor(
            n_estimators=1500,
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.008,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=xgb_parts.get("y", y),
        fit_kwargs={
            # Validation remains last, so it drives XGBoost's early stopping.
            "eval_set": [
                (xgb_parts["X"], xgb_parts["y"]),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the original 50/50 blend with R² on the single holdout.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
