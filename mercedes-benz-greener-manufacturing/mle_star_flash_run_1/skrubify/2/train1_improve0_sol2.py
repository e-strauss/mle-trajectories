import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.random_projection import GaussianRandomProjection
from skrub import selectors as s


class AdaptiveDecomposition(TransformerMixin, BaseEstimator):
    """Fit one decomposition, with the original width check and ICA fallback."""

    def __init__(self, estimator, skip_on_error=False):
        self.estimator = estimator
        self.skip_on_error = skip_on_error

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        n_components = min(self.estimator.n_components, X.shape[1])
        if n_components < 2:
            return pd.DataFrame(index=X.index)

        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            values = estimator.fit_transform(X)
        except Exception:
            if not self.skip_on_error:
                raise
            return pd.DataFrame(index=X.index)

        self.estimator_ = estimator
        return pd.DataFrame(values, index=X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return pd.DataFrame(self.estimator_.transform(X), index=X.index)


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder casts, learning only fold-plus-test labels."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # The source fits a Python union list when test has this column.
                # LabelEncoder then casts that list (including NA) to its inferred
                # dtype; a no-test column instead keeps the pandas Series dtype.
                values = list(set(X[col]).union(set(test_values[col])))
            else:
                values = X[col]
            self.encoders_[col] = encoder.fit(values)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        columns = {}
        for col, encoder in self.encoders_.items():
            # Match the source missing-value cast without truncating unseen
            # holdout strings to the fitted Unicode width (e.g. "ax" to "a").
            dtype = (
                str if encoder.classes_.dtype.kind == "U" else encoder.classes_.dtype
            )
            values = pd.Series(np.asarray(X[col], dtype=dtype), index=X.index)
            ranks = pd.Series(
                np.arange(len(encoder.classes_)), index=encoder.classes_
            )
            # Excluding the scored fold can leave previously unseen labels.
            columns[col] = values.map(ranks).fillna(-1).astype(np.int64)
        return pd.DataFrame(columns, index=X.index, columns=X.columns)


class GetXY(TransformerMixin, BaseEstimator):
    """Split the current fold's training rows for early stopping."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class FullRoundXGBRegressor(xgb.XGBRegressor):
    """Preserve the original native DMatrix training and prediction behavior."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all retained trees, not just the best iteration.
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


concat = skrub.deferred(pd.concat)
numeric_selector = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))

with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. test.csv contributes category levels to the XGBoost
    #    vocabulary the original used when it scored. Test prediction and the
    #    submission file are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features. ShuffleSplit selects the same outer
    #    holdout rows as the original train_test_split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Learn each decomposition on the fold's training
    #    rows, not on the full table. Six is the original component cap; each
    #    transformer still checks the actual numeric width and skips widths < 2.
    numeric = X.skb.select(numeric_selector)
    categoricals = X.skb.select(~numeric_selector)
    # Preserve the source pandas string cast without adding categorical fills.
    strings = categoricals.astype(str)
    decomp_input = numeric.apply(pd.to_numeric, errors="coerce").fillna(0)

    pca = decomp_input.skb.apply(
        AdaptiveDecomposition(PCA(n_components=6, random_state=42)),
        unsupervised=True,
        no_wrap=True,
    ).add_prefix("pca_")
    svd = decomp_input.skb.apply(
        AdaptiveDecomposition(TruncatedSVD(n_components=6, random_state=42)),
        unsupervised=True,
        no_wrap=True,
    ).add_prefix("svd_")
    ica = decomp_input.skb.apply(
        AdaptiveDecomposition(
            FastICA(n_components=6, random_state=42, max_iter=500, tol=1e-3),
            skip_on_error=True,
        ),
        unsupervised=True,
        no_wrap=True,
    ).add_prefix("ica_")
    grp = decomp_input.skb.apply(
        AdaptiveDecomposition(GaussianRandomProjection(n_components=6, random_state=42)),
        unsupervised=True,
        no_wrap=True,
    ).add_prefix("grp_")

    cb_base = concat([numeric, strings], axis=1).reindex(columns=X.columns)
    X_cb = concat([cb_base, pca, svd, ica, grp], axis=1)

    # Fit the sorted category codes on the outer training rows plus the test
    # categories. The scored holdout stays out of that vocabulary; a string
    # found only there gets -1.
    shared_columns = test_data.columns.intersection(strings.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    encoded = strings.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    xgb_base = concat([numeric, encoded], axis=1).reindex(columns=X.columns)
    xgb_base = xgb_base.apply(pd.to_numeric, errors="coerce").fillna(0)
    X_xgb = concat([xgb_base, pca, svd, ica, grp], axis=1)

    # The original early-stopped on the rows it scored. Keep its patience and
    # boosting budgets, but use matching 80/20 inner splits of the outer training
    # rows for early stopping, leaving the scored holdout untouched.
    cb_split = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    cb_pred = cb_split["X"].skb.apply(
        CatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_split.get("y", y),
        fit_kwargs={
            "cat_features": categoricals.columns.tolist(),
            "eval_set": (cb_split["X_val"], cb_split["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_split = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    X_xgb_fit = xgb_split["X"]
    y_xgb_fit = xgb_split.get("y", y)
    xgb_pred = X_xgb_fit.skb.apply(
        FullRoundXGBRegressor(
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
        y=y_xgb_fit,
        fit_kwargs={
            "eval_set": [
                (X_xgb_fit, y_xgb_fit),
                (xgb_split["X_val"], xgb_split["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the original 50/50 ensemble once on the outer holdout using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
