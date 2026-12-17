from itertools import combinations

import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import KFold, ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from skrub import selectors as s


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # Series.equals requires matching dtypes. Keep the dtype in the
        # comparison key, and avoid coercing mixed numeric columns to floats.
        comparison = pd.concat(
            [X.dtypes.astype(str), X.astype(object).T],
            axis=1,
            ignore_index=True,
        )
        self.kept_columns_ = X.columns[~comparison.duplicated(keep="first")]
        return self

    def transform(self, X):
        return X.loc[:, self.kept_columns_]


class CategoricalInteractions(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # The source discovers these names from the data. Preserve the first ten
        # pairs in combinations order, and append them in that same order.
        pairs = list(combinations(X.columns, 2))[:10]
        return pd.DataFrame(
            {f"{a}_x_{b}": X[a] + "_" + X[b] for a, b in pairs},
            index=X.index,
        )


class FrequencyEncoding(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.maps_ = X.apply(
            lambda col: col.value_counts(normalize=True).to_dict(),
            result_type="reduce",
        )
        return self

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(
            lambda col: col.map(self.maps_[col.name]).fillna(0)
        ).add_suffix("_freq")


class SmoothOOFTargetEncoding(TransformerMixin, BaseEstimator):
    def __init__(self, smooth_weight=10.0, n_splits=5, random_state=42):
        self.smooth_weight = smooth_weight
        self.n_splits = n_splits
        self.random_state = random_state

    def _learn_maps(self, X, target):
        def learn_column(col):
            stats = target.groupby(col).agg(["count", "mean"])
            smoothed = (
                stats["count"] * stats["mean"]
                + self.smooth_weight * self.global_mean_
            ) / (stats["count"] + self.smooth_weight)
            return smoothed.to_dict()

        return X.apply(learn_column, result_type="reduce")

    def _encode(self, X, maps):
        if X.shape[1] == 0:
            return X
        return X.apply(
            lambda col: col.map(maps[col.name]).fillna(self.global_mean_)
        ).add_suffix("_target_enc")

    def _fit_full_maps(self, X, target):
        self.global_mean_ = target.mean()
        self.maps_ = self._learn_maps(X, target)

    def fit(self, X, y):
        target = pd.Series(np.asarray(y), index=X.index, dtype=float)
        self._fit_full_maps(X, target)
        return self

    def fit_transform(self, X, y, **fit_params):
        target = pd.Series(np.asarray(y), index=X.index, dtype=float)
        self._fit_full_maps(X, target)
        if X.shape[1] == 0:
            return X

        # These five inner folds generate encodings for the outer training rows
        # only. They are not scoring folds; the outer hold-out is set on X.
        inner_cv = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        parts = []
        for train_idx, val_idx in inner_cv.split(X, target):
            maps = self._learn_maps(X.iloc[train_idx], target.iloc[train_idx])
            parts.append(self._encode(X.iloc[val_idx], maps))
        return pd.concat(parts).reindex(X.index)

    def transform(self, X):
        return self._encode(X, self.maps_)


class NumericMedianFill(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.medians_ = X.median(numeric_only=True)
        return self

    def transform(self, X):
        return X.fillna(self.medians_).fillna(0)


class NamedDecomposition(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, skip_on_fit_error=False):
        self.estimator = estimator
        self.prefix = prefix
        self.skip_on_fit_error = skip_on_fit_error

    def _make_estimator(self, X):
        # The source's component count depends on the width after pruning.
        # Resolve that formula per fit and give the decomposition a concrete int.
        width = X.shape[1]
        n_components = min(6, max(2, width - 1)) if width > 1 else 1
        return clone(self.estimator).set_params(n_components=n_components)

    def _frame(self, X, values=None):
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        try:
            self.estimator_.fit(X)
        except Exception:
            if not self.skip_on_fit_error:
                raise
            self.estimator_ = None
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.estimator_ = self._make_estimator(X)
        try:
            values = self.estimator_.fit_transform(X)
        except Exception:
            if not self.skip_on_fit_error:
                raise
            self.estimator_ = None
            return self._frame(X)
        return self._frame(X, values)

    def transform(self, X):
        if self.estimator_ is None:
            return self._frame(X)
        return self._frame(X, self.estimator_.transform(X))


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


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    """Keep the source's DMatrix training and all-retained-trees prediction."""

    def _create_dmatrix(self, ref=None, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # xgb.train's Booster.predict uses all retained rounds by default.
        # XGBRegressor.predict would instead stop at best_iteration.
        matrix = xgb.DMatrix(X, missing=self.missing, nthread=self.n_jobs)
        return self.get_booster().predict(matrix)


def blend_predictions(catboost_values, xgboost_values, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_values + 0.5 * xgboost_values


NUMERIC = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))

with skrub.config_context(eager_data_ops=False):
    # 1. Record both documented input reads. The test table contributes only
    # source reference vocabularies/counts; omit test predictions/submissions.
    # Drop the environment-only exists guard, not the reference contribution.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)
    test = test.drop(columns=["ID"], errors="ignore")

    # 2. Prepare Data. Mark raw y and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"], errors="ignore").skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Pruning, encoding, imputation, scaling, and
    # decompositions now learn from outer training rows, not the full CSV.
    kept = X.skb.select(s.filter(lambda col: col.nunique(dropna=False) > 1))
    kept = kept.skb.apply(DropDuplicateColumns(), no_wrap=True)
    numeric = kept.skb.select(NUMERIC)
    # Preserve source astype(str) missingness for pairs/counts/target maps.
    categories = kept.skb.select(~NUMERIC).astype(str)
    interactions = categories.skb.apply(CategoricalInteractions(), no_wrap=True)
    active_categories = categories.skb.concat([interactions], axis=1)

    frequencies = active_categories.skb.apply(FrequencyEncoding(), no_wrap=True)
    target_encodings = active_categories.skb.apply(
        SmoothOOFTargetEncoding(smooth_weight=10.0, n_splits=5, random_state=42),
        y=y,
        no_wrap=True,
    )

    numeric_clean = numeric.skb.apply(NumericMedianFill(), no_wrap=True)
    zeros = numeric_clean == 0
    row_statistics = numeric_clean.iloc[:, :0].assign(
        row_sum=numeric_clean.sum(axis=1),
        row_mean=numeric_clean.mean(axis=1),
        row_std=numeric_clean.std(axis=1).fillna(0),
        row_zero_count=zeros.sum(axis=1),
        row_sparsity=zeros.mean(axis=1),
    )
    scaled = numeric_clean.skb.apply(
        StandardScaler().set_output(transform="pandas"), no_wrap=True
    )
    pca = scaled.skb.apply(
        NamedDecomposition(PCA(random_state=42), prefix="decomp_pca_"),
        no_wrap=True,
    )
    svd = scaled.skb.apply(
        NamedDecomposition(TruncatedSVD(random_state=42), prefix="decomp_svd_"),
        no_wrap=True,
    )
    ica = scaled.skb.apply(
        NamedDecomposition(
            FastICA(random_state=42, max_iter=500, tol=1e-3),
            prefix="decomp_ica_",
            skip_on_fit_error=True,
        ),
        no_wrap=True,
    )

    # Median-filled values feed only the engineered features. The original
    # numeric columns still use zero fill in both model matrices.
    numeric_base = numeric.apply(pd.to_numeric, errors="coerce").fillna(0)
    cb_base = numeric_base.skb.concat([categories], axis=1)[kept.columns]
    cb_base = cb_base.skb.concat([interactions], axis=1)

    # Fit the source vocabulary on outer-training plus the external test
    # reference, with the same first-ten categorical pair columns.
    reference_categories = test[categories.columns].astype(str)
    reference_interactions = reference_categories.skb.apply(
        CategoricalInteractions(), no_wrap=True
    )
    reference_active_categories = reference_categories.skb.concat(
        [reference_interactions], axis=1
    )
    ordinal = active_categories.skb.apply(
        FoldReferenceLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"test_values": reference_active_categories},
    )
    xgb_base = numeric_base.skb.concat([ordinal], axis=1)[cb_base.columns]
    X_cb = cb_base.skb.concat(
        [frequencies, target_encodings, row_statistics, pca, svd, ica], axis=1
    )
    X_xgb = xgb_base.skb.concat(
        [frequencies, target_encodings, row_statistics, pca, svd, ica], axis=1
    )

    # The source early-stopped on the scored hold-out. Keep the patience and
    # round limits, but carve an eval set out of the outer training rows.
    # The two GetXY nodes use the same seed and row order, so their splits align.
    cb_parts = X_cb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    cb_pred = cb_parts["X"].skb.apply(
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
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": active_categories.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = xgb_parts["X"].skb.apply(
        NativePredictionXGBRegressor(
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
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=xgb_parts.get("y", y),
        fit_kwargs={
            "eval_set": [
                (xgb_parts["X"], xgb_parts["y"]),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the single blended variant with the original R² metric.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
