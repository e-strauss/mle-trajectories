import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.random_projection import GaussianRandomProjection
from skrub import selectors as s


class DropConstantNumerics(TransformerMixin, BaseEstimator):
    """Learn only numeric constant-column removal on this fold's training rows."""

    def fit(self, X, y=None):
        numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
        constants = numeric.columns[numeric.nunique() <= 1]
        self.columns_ = X.columns.drop(constants)
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DropDuplicateNumerics(TransformerMixin, BaseEstimator):
    """Learn the source tuple-equivalent duplicate filter after constants."""

    def fit(self, X, y=None):
        numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
        # Distinct boxed float NaNs in the source tuple keys do not compare
        # equal. Retain every column with missing values, as in the raw plan.
        comparable = numeric.loc[:, numeric.notna().all(axis=0)]
        duplicates = comparable.columns[comparable.astype(object).T.duplicated()]
        self.columns_ = X.columns.drop(duplicates)
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DecompositionBlock(TransformerMixin, BaseEstimator):
    """Fit one embedding, using the original width rule on retained columns."""

    def __init__(self, estimator, prefix, optional=False):
        self.estimator = estimator
        self.prefix = prefix
        self.optional = optional

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        width = X.shape[1]
        if width == 0:
            return X.iloc[:, :0]

        # The cap is fixed at 8; the actual width depends on fold-local pruning.
        n_components = min(8, max(2, width - 1)) if width > 1 else 1
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            values = estimator.fit_transform(X)
            columns = self.prefix + "_" + pd.RangeIndex(n_components).astype(str)
            result = pd.DataFrame(values, columns=columns, index=X.index)
        except Exception:
            if not self.optional:
                raise
            # As in the original, a failed ICA fit contributes no columns.
            return X.iloc[:, :0]

        self.estimator_ = estimator
        self.columns_ = columns
        return result

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return pd.DataFrame(
            self.estimator_.transform(X), columns=self.columns_, index=X.index
        )


class CategoryCounts(TransformerMixin, BaseEstimator):
    """Learn source counts on fold-training plus the external test reference."""

    def fit(self, X, y=None, *, test_values=None):
        combined = X if test_values is None else pd.concat(
            [X, test_values.reindex(columns=X.columns)], ignore_index=True
        )
        # value_counts excludes missing categories, exactly as the source.
        self.counts_ = combined.melt(
            var_name="column", value_name="category"
        ).value_counts(sort=False)
        return self

    def fit_transform(self, X, y=None, *, test_values=None):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        keys = pd.MultiIndex.from_frame(
            X.melt(var_name="column", value_name="category")
        )
        values = self.counts_.reindex(keys, fill_value=0).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape, order="F"), index=X.index, columns=X.columns
        ).add_prefix("freq_")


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
    """Carve an early-stopping set out of the outer fold's training rows."""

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


class AllRoundsXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # Preserve source DMatrix training, rather than QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # The original Booster.predict used every retained round, including
        # rounds after best_iteration. XGBRegressor.predict defaults to fewer.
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

    # 2. Mark the raw target and reproduce the original outer 80/20 split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Learn pruning, decompositions, and categorical encodings on fold
    #    training rows only, rather than fitting them before the outer split.
    numeric_selector = s.filter(
        lambda col: pd.api.types.is_numeric_dtype(col.dtype)
    )
    # Keep independent learned filters as separate timing nodes.
    filtered = X.skb.apply(DropConstantNumerics(), no_wrap=True)
    filtered = filtered.skb.apply(DropDuplicateNumerics(), no_wrap=True)
    numeric = filtered.skb.select(numeric_selector)
    categorical = filtered.skb.select(~numeric_selector)
    # Preserve source missingness; count maps exclude missing categories.
    strings = categorical.astype(str)

    numeric_filled = numeric.fillna(0)
    empty = numeric_filled.iloc[:, :0]
    row_stats = empty.assign(
        row_active_sum=numeric_filled.sum(axis=1),
        row_active_mean=numeric_filled.mean(axis=1),
        row_active_std=numeric_filled.std(axis=1),
    )
    row_stats = (numeric_filled.shape[1] > 0).skb.if_else(row_stats, empty)

    svd = numeric_filled.skb.apply(
        DecompositionBlock(TruncatedSVD(random_state=42), "svd"), no_wrap=True
    )
    pca = numeric_filled.skb.apply(
        DecompositionBlock(PCA(random_state=42), "pca"), no_wrap=True
    )
    ica = numeric_filled.skb.apply(
        DecompositionBlock(
            FastICA(random_state=42, max_iter=500, tol=1e-3), "ica", optional=True
        ),
        no_wrap=True,
    )
    grp = numeric_filled.skb.apply(
        DecompositionBlock(
            GaussianRandomProjection(eps=0.1, random_state=42), "grp"
        ),
        no_wrap=True,
    )
    reference_categories = test[strings.columns].astype(str)
    frequencies = strings.skb.apply(
        CategoryCounts(), no_wrap=True,
        fit_transform_kwargs={"test_values": reference_categories},
    )
    engineered = row_stats.skb.concat([svd, pca, ica, grp, frequencies], axis=1)

    cb_base = numeric.skb.concat([strings], axis=1).reindex(columns=filtered.columns)
    X_cb = cb_base.skb.concat([engineered], axis=1)
    cat_features = strings.columns.tolist()

    # A category absent from this fold's training vocabulary gets the same
    # zero fallback as other unavailable numeric inputs in the XGBoost branch.
    labels = strings.skb.apply(
        FoldReferenceLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"test_values": reference_categories},
    ).replace(-1, 0)
    xgb_base = numeric.skb.concat([labels], axis=1).reindex(columns=filtered.columns)
    X_xgb = (
        xgb_base.skb.concat([engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the rows it scored. Preserve that outer
    # holdout for scoring only, and use the same inner 80/20 split for both models.
    cb_split = X_cb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_split = X_xgb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )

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
            "cat_features": cat_features,
            "eval_set": (cb_split["X_val"], cb_split["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_fit_X = xgb_split["X"]
    xgb_fit_y = xgb_split.get("y", y)
    xgb_pred = xgb_fit_X.skb.apply(
        AllRoundsXGBRegressor(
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
        y=xgb_fit_y,
        fit_kwargs={
            "eval_set": [
                (xgb_fit_X, xgb_fit_y),
                (xgb_split["X_val"], xgb_split["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_pred.skb.apply_func(
        blend_predictions, xgb_pred, skrub.eval_mode()
    )

    # 4. Score the single 50/50 ensemble on the original outer holdout using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
