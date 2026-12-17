from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection


class CategoryPairs(TransformerMixin, BaseEstimator):
    """Create named interactions from the first six discovered categorical columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        pairs = {
            f"{left}_{right}": X[left].astype(str) + "_" + X[right].astype(str)
            for left, right in combinations(X.columns[:6], 2)
        }
        return pd.DataFrame(pairs, index=X.index)


class OOFTargetEncoder(TransformerMixin, BaseEstimator):
    """Encode training rows out of fold and validation rows with full training maps."""

    def __init__(self, smoothing_weight=10.0, n_splits=5, random_state=42):
        self.smoothing_weight = smoothing_weight
        self.n_splits = n_splits
        self.random_state = random_state

    @staticmethod
    def _long(X):
        return (
            X.reset_index(drop=True)
            .set_axis(pd.RangeIndex(X.shape[1]), axis=1)
            .astype(object)
            .melt(var_name="feature", value_name="category", ignore_index=False)
        )

    def _mapping(self, X, targets):
        long = self._long(X)
        stats = (
            long.assign(target=targets[long.index.to_numpy()])
            .groupby(["feature", "category"], sort=False, dropna=True)["target"]
            .agg(["count", "mean"])
        )
        return (
            stats["count"] * stats["mean"]
            + self.smoothing_weight * self.global_mean_
        ) / (stats["count"] + self.smoothing_weight)

    def _encode(self, X, mapping):
        keys = pd.MultiIndex.from_frame(self._long(X)[["feature", "category"]])
        values = mapping.reindex(keys).fillna(self.global_mean_).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape[1], len(X)).T,
            index=X.index,
            columns=X.columns + "_te",
        )

    def fit(self, X, y):
        targets = np.asarray(y)
        self.global_mean_ = np.mean(targets)
        self.mapping_ = self._mapping(X, targets) if X.shape[1] else None
        return self

    def fit_transform(self, X, y):
        targets = np.asarray(y)
        self.fit(X, y)
        if not X.shape[1]:
            return X.copy()

        # This inner CV generates features for the outer training rows only.
        # As in the original, its smoothing prior is the outer training mean.
        inner_cv = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        inner_splits = inner_cv.split(X)
        parts = []
        for fit_rows, held_rows in inner_splits:
            mapping = self._mapping(X.take(fit_rows), targets.take(fit_rows))
            parts.append(self._encode(X.take(held_rows), mapping))
        return pd.concat(parts).reindex(X.index)

    def transform(self, X):
        if self.mapping_ is None:
            return X.copy()
        return self._encode(X, self.mapping_)


class OptionalOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Preserve the original branch that skips encoding when there are no categories."""

    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).set_output(transform="pandas").fit(X)
        return self

    def transform(self, X):
        return X.copy() if self.encoder_ is None else self.encoder_.transform(X)


class BinaryDecomposition(TransformerMixin, BaseEstimator):
    """Fit one decomposition with the original width-dependent component count."""

    def __init__(self, estimator):
        self.estimator = estimator

    def _make_estimator(self, X):
        if not X.shape[1]:
            return None
        n_components = min(10, max(2, X.shape[1] // 10))
        return clone(self.estimator).set_params(n_components=n_components)

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        if self.estimator_ is not None:
            self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        if self.estimator_ is None:
            return X.copy()
        return pd.DataFrame(self.estimator_.fit_transform(X), index=X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return X.copy()
        return pd.DataFrame(self.estimator_.transform(X), index=X.index)


def build_stacking_ensemble():
    encoder = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_include=["object", "category"]),
            ),
            ("num", "passthrough", make_column_selector(dtype_include=["number"])),
        ],
        remainder="passthrough",
    )

    decomp_union = FeatureUnion(
        [
            ("identity", Pipeline([("passthrough", "passthrough")])),
            ("pca", PCA(n_components=10, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
            ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
            ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
            ("srp", SparseRandomProjection(n_components=10, random_state=42)),
        ]
    )

    linear_prep = Pipeline(
        [("encode", encoder), ("decomp", decomp_union), ("scale", RobustScaler())]
    )
    tree_prep = Pipeline([("decomp", decomp_union)])

    return StackingRegressor(
        estimators=[
            (
                "lgb",
                Pipeline(
                    [
                        ("prep", tree_prep),
                        (
                            "model",
                            lgb.LGBMRegressor(
                                n_estimators=300,
                                learning_rate=0.02,
                                max_depth=3,
                                num_leaves=7,
                                colsample_bytree=0.6,
                                subsample=0.8,
                                reg_alpha=1.0,
                                reg_lambda=1.0,
                                random_state=42,
                                verbose=-1,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "xgb",
                Pipeline(
                    [
                        ("prep", tree_prep),
                        (
                            "model",
                            xgb.XGBRegressor(
                                n_estimators=300,
                                learning_rate=0.02,
                                max_depth=3,
                                colsample_bytree=0.6,
                                subsample=0.8,
                                reg_alpha=1.0,
                                reg_lambda=1.0,
                                random_state=42,
                                verbosity=0,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "cb",
                Pipeline(
                    [
                        ("prep", tree_prep),
                        (
                            "model",
                            CatBoostRegressor(
                                iterations=500,
                                learning_rate=0.02,
                                depth=3,
                                l2_leaf_reg=5.0,
                                random_seed=42,
                                verbose=False,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "krr",
                Pipeline(
                    [
                        ("prep", linear_prep),
                        (
                            "model",
                            KernelRidge(
                                alpha=0.6, kernel="polynomial", degree=2, coef0=2.5
                            ),
                        ),
                    ]
                ),
            ),
            (
                "huber",
                Pipeline(
                    [
                        ("prep", linear_prep),
                        ("model", HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000)),
                    ]
                ),
            ),
            (
                "bayesian_ridge",
                Pipeline(
                    [
                        ("prep", linear_prep),
                        (
                            "model",
                            BayesianRidge(
                                max_iter=1000,
                                alpha_1=1e-6,
                                alpha_2=1e-6,
                                lambda_1=1e-6,
                                lambda_2=1e-6,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Record the CSV read without opening the file at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original single 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"], errors="ignore").skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features within the outer split and fit the original stack.
    concat = skrub.deferred(pd.concat)
    X_rows = X.reset_index(drop=True)
    base_cat = X_rows.select_dtypes(include=["object", "category"])
    base_bin = X_rows.drop(columns=base_cat.columns)
    pairs = base_cat.skb.apply(CategoryPairs(), no_wrap=True)
    all_cat = concat([base_cat, pairs], axis=1)

    target_encoder = OOFTargetEncoder(smoothing_weight=10.0, n_splits=5, random_state=42)
    target_encoded = all_cat.skb.apply(target_encoder, no_wrap=True, y=y)
    ordinal = all_cat.astype(str).skb.apply(OptionalOrdinalEncoder(), no_wrap=True)

    # Preserve original columns in order, followed by interactions and encodings.
    base_order = X_rows.columns.append(pairs.columns)
    encoded = concat([base_bin, ordinal], axis=1)[base_order]

    binary = base_bin.astype(np.float32)
    binary_stats = binary.iloc[:, :0].assign(
        bin_sum=binary.sum(axis=1),
        bin_mean=binary.mean(axis=1),
        bin_std=binary.std(axis=1),
    )
    binary_stats = (binary.shape[1] > 0).skb.if_else(
        binary_stats, binary_stats.iloc[:, :0]
    )

    pca = binary.skb.apply(BinaryDecomposition(PCA(random_state=42)), no_wrap=True)
    svd = binary.skb.apply(
        BinaryDecomposition(TruncatedSVD(random_state=42)), no_wrap=True
    )
    ica = binary.skb.apply(
        BinaryDecomposition(FastICA(random_state=42, max_iter=1000, tol=1e-3)),
        no_wrap=True,
    )

    # Match the original interleaving: pca_i, svd_i, ica_i for each component i.
    latent = (
        concat([pca, svd, ica], axis=1, keys=[0, 1, 2])
        .swaplevel(0, 1, axis=1)
        .sort_index(axis=1)
        .rename(columns={0: "pca", 1: "svd", 2: "ica"}, level=1)
    )
    latent_names = (
        latent.columns.get_level_values(1).astype(str)
        + "_"
        + latent.columns.get_level_values(0).astype(str)
    )
    latent = latent.set_axis(latent_names, axis=1)
    features = concat(
        [encoded, target_encoded, binary_stats, latent], axis=1
    ).astype(np.float32)

    # Only the features are cast; the model receives the raw marked target.
    model = build_stacking_ensemble()
    pred = features.skb.apply(model, y=y)

    # 4. Score R² on the hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
