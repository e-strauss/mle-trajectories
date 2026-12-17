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
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
)
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
)


class PositiveVarianceColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns[X.std(axis=0) > 0].tolist()
        return self

    def transform(self, X):
        return X[self.columns_]


class UniqueColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.T.drop_duplicates().index.tolist()
        return self

    def transform(self, X):
        return X[self.columns_]


class NamedProjection(TransformerMixin, BaseEstimator):
    """Fit one projection with the original cap on component count."""

    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _make_estimator(self, X):
        # The original cap is five; the fitted width depends on pruning.
        n_components = min(self.estimator.n_components, X.shape[1])
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)

    def fit(self, X, y=None):
        self._make_estimator(X)
        self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self._make_estimator(X)
        values = self.estimator_.fit_transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.estimator_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class CategoricalInteractions(TransformerMixin, BaseEstimator):
    """Append named pairwise interactions in discovered column order."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        columns = X.columns.tolist()
        for left, right in combinations(columns, 2):
            name = f"{left}_{right}"
            X = X.assign(**{name: X[left].astype(str) + "_" + X[right].astype(str)})
        return X


class OptionalOrdinalEncoder(OrdinalEncoder):
    """Preserve the empty categorical block when no columns qualify."""

    def fit(self, X, y=None):
        self.empty_ = X.shape[1] == 0
        if not self.empty_:
            super().fit(X, y)
        return self

    def transform(self, X):
        if self.empty_:
            return X
        values = super().transform(X)
        return pd.DataFrame(values, index=X.index, columns=X.columns)


class SmoothedOOFTargetEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, smoothing_weight=10.0, n_splits=5, random_state=42):
        self.smoothing_weight = smoothing_weight
        self.n_splits = n_splits
        self.random_state = random_state

    @staticmethod
    def _long_categories(X):
        return X.melt(var_name="feature", value_name="category", ignore_index=False)

    def _mapping(self, X, targets):
        # Melt is column-major, so each column gets a copy of the row targets.
        long = self._long_categories(X).assign(
            target=np.tile(targets, X.shape[1])
        )
        stats = long.groupby(["feature", "category"])["target"].agg(["count", "mean"])
        return (
            stats["count"] * stats["mean"] + self.smoothing_weight * self.global_mean_
        ) / (stats["count"] + self.smoothing_weight)

    def _encode(self, X, mapping):
        long = self._long_categories(X)
        keys = pd.MultiIndex.from_frame(long[["feature", "category"]])
        values = mapping.reindex(keys).fillna(self.global_mean_).to_numpy(dtype=np.float32)
        return pd.DataFrame(
            values.reshape(X.shape[1], len(X)).T,
            index=X.index,
            columns=X.columns + "_te",
        )

    def fit(self, X, y):
        if X.shape[1] > 0:
            targets = pd.Series(y).to_numpy()
            self.global_mean_ = float(np.mean(targets))
            self.mapping_ = self._mapping(X, targets)
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        if X.shape[1] == 0:
            return X

        targets = pd.Series(y).to_numpy()
        encoding_cv = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        # This is the encoder's internal CV, restricted to the outer training
        # rows. Each inner split uses the full outer training mean, as before.
        oof_parts = []
        for mapping_rows, encoded_rows in encoding_cv.split(X, targets):
            mapping = self._mapping(X.take(mapping_rows), targets.take(mapping_rows))
            oof_parts.append(self._encode(X.take(encoded_rows), mapping))
        return pd.concat(oof_parts, axis=0).reindex(X.index)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return self._encode(X, self.mapping_)


def build_stacking_ensemble():
    encoder_ct = ColumnTransformer(
        transformers=[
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
            ("identity", FunctionTransformer()),
            ("pca", PCA(n_components=10, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
            ("ica", FastICA(n_components=10, random_state=42, max_iter=1000, tol=0.01)),
            ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
            ("srp", SparseRandomProjection(n_components=10, random_state=42)),
        ]
    )

    # Keep these preprocessors inside the base estimators so stacking's
    # internal CV refits them on each of its own training splits.
    linear_preprocessor = Pipeline(
        [
            ("encode", encoder_ct),
            ("decomp", decomp_union),
            ("scale", RobustScaler()),
        ]
    )
    tree_preprocessor = Pipeline([("decomp", decomp_union)])

    estimators = [
        (
            "lgb",
            Pipeline(
                [
                    ("prep", tree_preprocessor),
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
                    ("prep", tree_preprocessor),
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
                    ("prep", tree_preprocessor),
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
                    ("prep", linear_preprocessor),
                    ("model", KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5)),
                ]
            ),
        ),
        (
            "huber",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000)),
                ]
            ),
        ),
        (
            "bayesian_ridge",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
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
    ]

    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Record the CSV read without opening the file at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original single hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"], errors="ignore").skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )
    X = X.reset_index(drop=True)

    # 3. Record the feature blocks in their original order. The float32 casts
    # apply only to features; both the stack and scorer use the marked target.
    cat_raw = X.select_dtypes(include=["object", "category"])
    binary = X.drop(columns=cat_raw.columns).astype(np.float32)
    binary = binary.skb.apply(PositiveVarianceColumns(), no_wrap=True)
    binary = binary.skb.apply(UniqueColumns(), no_wrap=True)

    binary_stats = binary.iloc[:, :0].assign(
        bin_row_sum=binary.sum(axis=1),
        bin_row_mean=binary.mean(axis=1),
        bin_row_std=binary.std(axis=1),
    )
    pca = binary.skb.apply(
        NamedProjection(PCA(n_components=5, random_state=42), "pca"),
        no_wrap=True,
    )
    svd = binary.skb.apply(
        NamedProjection(TruncatedSVD(n_components=5, random_state=42), "svd"),
        no_wrap=True,
    )

    cat_features = cat_raw.skb.apply(CategoricalInteractions(), no_wrap=True).astype(str)
    ordinal = cat_features[cat_raw.columns].skb.apply(
        OptionalOrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        no_wrap=True,
    )
    target_encoded = cat_features.skb.apply(
        SmoothedOOFTargetEncoder(smoothing_weight=10.0, n_splits=5, random_state=42),
        y=y,
        no_wrap=True,
    )

    features = skrub.deferred(pd.concat)(
        [binary, binary_stats, pca, svd, ordinal, target_encoded], axis=1
    ).astype(np.float32)
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score R² on the original hold-out using the splitter on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
