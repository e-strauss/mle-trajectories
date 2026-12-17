import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder


class LatentComponents(TransformerMixin, BaseEstimator):
    """Fit one decomposition and retain its original component names."""

    def __init__(self, estimator, cap, prefix):
        self.estimator = estimator
        self.cap = cap
        self.prefix = prefix

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        width = X.shape[1]
        # The cap is fixed; the encoded width can differ between folds.
        n_components = min(self.cap, max(2, width - 1)) if width > 1 else 1
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        values = self.estimator_.fit_transform(X.to_numpy())
        self.columns_ = [f"{self.prefix}{i}" for i in range(values.shape[1])]
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.estimator_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class ClusterDistances(TransformerMixin, BaseEstimator):
    """Fit the MiniBatchKMeans model for one requested granularity."""

    def __init__(self, k):
        self.k = k

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        actual_k = min(self.k, len(X))
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=actual_k,
            batch_size=1024,
            max_iter=100,
            random_state=42 + actual_k,
            n_init="auto",
        )
        values = self.kmeans_.fit_transform(X.to_numpy())
        self.columns_ = [f"dist_kmeans_k{actual_k}_c{i}" for i in range(actual_k)]
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.kmeans_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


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
    """Split only this fold's training rows for early stopping."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class DMatrixXGBRegressor(xgb.XGBRegressor):
    """Match native xgb.train's DMatrix training and full-booster prediction."""

    def _create_dmatrix(self, ref=None, **kwargs):
        return xgb.DMatrix(**kwargs)

    def predict(self, X):
        # Booster.predict uses all retained trees, unlike the default sklearn
        # interface, which uses best_iteration when early stopping is enabled.
        return self.get_booster().predict(xgb.DMatrix(X))


def on_nonempty_columns(estimator):
    # A single estimator per node. ColumnTransformer skips it when the
    # dtype-selected block has no columns and preserves pandas row indices.
    return ColumnTransformer(
        [("selected", estimator, slice(0, None))],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


concat_frames = skrub.deferred(pd.concat)


def cluster_block(Z, k):
    distances = Z.skb.apply(ClusterDistances(k), no_wrap=True)
    actual_k = distances.shape[1].skb.apply_func(str)
    min_name = "dist_kmeans_k" + actual_k + "_min"
    minimum = distances.min(axis=1).rename(min_name).to_frame()
    return concat_frames([distances, minimum], axis=1)


def blend_predictions(cb, xgb_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * cb + 0.5 * xgb_pred


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. test.csv contributes category levels to the XGBoost
    # vocabulary the original used when it scored. Test prediction and the
    # submission file are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original outer 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Fit preprocessing and geometric representations on each fold's
    # training rows, rather than learning them before the outer split.
    numeric = X.select_dtypes(include=["number", "bool"])
    categorical = X.select_dtypes(exclude=["number", "bool"])
    categorical_names = categorical.columns
    # Preserve the source pandas string cast without adding categorical fills.
    categorical_strings = categorical.astype(str)

    numeric_clean = numeric.skb.apply(
        on_nonempty_columns(SimpleImputer(strategy="median", keep_empty_features=True)),
        no_wrap=True,
    )
    numeric_scaled = numeric_clean.skb.apply(
        on_nonempty_columns(MinMaxScaler(feature_range=(0, 1))),
        no_wrap=True,
    )
    categorical_ohe = categorical_strings.skb.apply(
        on_nonempty_columns(OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        no_wrap=True,
    )

    Z = concat_frames([numeric_scaled, categorical_ohe], axis=1, ignore_index=True)
    # As in the original, use one zero column only if both input blocks are empty.
    Z = Z.reindex(columns=Z.columns.union(pd.Index([0]), sort=False), fill_value=0.0)

    svd_features = Z.skb.apply(
        LatentComponents(TruncatedSVD(random_state=42), cap=6, prefix="latent_svd_"),
        no_wrap=True,
    )
    nmf_features = Z.clip(lower=0).skb.apply(
        LatentComponents(
            NMF(init="nndsvda", max_iter=400, random_state=42),
            cap=4,
            prefix="latent_nmf_",
        ),
        no_wrap=True,
    )
    distances_4 = cluster_block(Z, 4)
    distances_8 = cluster_block(Z, 8)
    distances_16 = cluster_block(Z, 16)
    geometry = concat_frames(
        [svd_features, nmf_features, distances_4, distances_8, distances_16],
        axis=1,
    )
    # If capped granularities coincide, the original dictionary keeps one
    # copy of each identically seeded distance column.
    geometry = geometry.loc[:, ~geometry.columns.duplicated(keep="last")]

    X_cb_raw = concat_frames([numeric, categorical_strings], axis=1)[X.columns]
    X_cb = concat_frames([X_cb_raw, geometry], axis=1)

    # Preserve the source LabelEncoder ranks and dtype conversions.
    # Fit on the outer training rows plus the test categories, and leave the
    # scored holdout out of that vocabulary. A holdout-only string gets -1.
    shared_columns = test_data.columns.intersection(
        categorical_strings.columns, sort=False
    )
    test_values = test_data[shared_columns].astype(str)
    categorical_encoded = categorical_strings.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    X_xgb_raw = concat_frames([numeric, categorical_encoded], axis=1)[X.columns]
    X_xgb = (
        concat_frames([X_xgb_raw, geometry], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on its scored hold-out. Instead, use an inner
    # 80/20 split of the outer training rows for both models, with identical
    # row indices in the two branches. The outer hold-out is only for scoring.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    X_cb_fit, y_cb_fit = cb_parts["X"], cb_parts.get("y", y)
    X_xgb_fit, y_xgb_fit = xgb_parts["X"], xgb_parts.get("y", y)

    cb_pred = X_cb_fit.skb.apply(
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
        y=y_cb_fit,
        fit_kwargs={
            "cat_features": categorical_names.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_xgb_fit.skb.apply(
        DMatrixXGBRegressor(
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
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the original equal-weight ensemble with R² on the outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
