import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
)


class NonzeroVarianceColumns(TransformerMixin, BaseEstimator):
    """Fit the source's first numeric pruning step independently."""

    def fit(self, X, y=None):
        variances = X.var()
        self.kept_columns_ = variances[variances > 0].index
        return self

    def transform(self, X):
        return X[self.kept_columns_]


class UniqueBinaryColumns(TransformerMixin, BaseEstimator):
    """Keep the first duplicate-column representative after variance pruning."""

    def fit(self, X, y=None):
        self.kept_columns_ = X.T.drop_duplicates().T.columns
        return self

    def transform(self, X):
        return X[self.kept_columns_]


class OptionalOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Fit the original ordinal encoder when object columns are present."""

    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).fit(X)
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X
        return pd.DataFrame(
            self.encoder_.transform(X), index=X.index, columns=X.columns
        )


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Learn normalized frequencies of each ordinal code on training rows."""

    def fit(self, X, y=None):
        self.frequencies_ = (
            X.apply(pd.Series.value_counts, normalize=True)
            if X.shape[1]
            else pd.DataFrame()
        )
        return self

    def transform(self, X):
        if not X.shape[1]:
            return X
        return (
            X.apply(lambda col: col.map(self.frequencies_[col.name]))
            .fillna(0)
            .astype(np.float32)
            .add_suffix("_freq")
        )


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
            ("identity", Pipeline([("passthrough", "passthrough")])),
            ("pca", PCA(n_components=10, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
            ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
            ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
            ("srp", SparseRandomProjection(n_components=10, random_state=42)),
        ]
    )

    # Keep these steps inside each base pipeline so stacking refits them
    # within its own five-fold out-of-fold prediction procedure.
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
    # 1. Load Data — record the read without opening the file at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Discover the original column groups before adding
    #    summaries, and compute the summaries before pruning any binary columns.
    cat_cols = X.select_dtypes(include=["object"]).columns
    binary_cols = X.columns.difference(cat_cols, sort=False)
    binary = X[binary_cols]
    with_summaries = X.assign(
        bin_row_sum=binary.sum(axis=1),
        bin_row_mean=binary.mean(axis=1),
        bin_row_std=binary.std(axis=1).fillna(0),
        bin_active_count=(binary > 0).sum(axis=1),
    )
    summarized = (binary_cols.size > 0).skb.if_else(with_summaries, X)

    # Keep variance filtering and duplicate detection as independent learned
    # nodes, in the same order and with the same pandas predicates as the source.
    nonconstant_binary = summarized[binary_cols].skb.apply(
        NonzeroVarianceColumns(), no_wrap=True
    )
    kept_binary = nonconstant_binary.skb.apply(UniqueBinaryColumns(), no_wrap=True)
    dropped_binary_cols = binary_cols.difference(kept_binary.columns, sort=False)
    pruned = summarized.drop(columns=dropped_binary_cols)

    ordinal = pruned[cat_cols].astype(str).skb.apply(
        OptionalOrdinalEncoder(), no_wrap=True
    )
    frequencies = ordinal.skb.apply(FrequencyEncoder(), no_wrap=True)

    # Restore the original order after ordinal replacement. Frequency columns
    # are appended in categorical-column order, unless replacing an existing name.
    numeric_and_summaries = pruned.drop(columns=cat_cols)
    encoded = numeric_and_summaries.skb.concat([ordinal], axis=1)[pruned.columns]
    feature_cols = encoded.columns.union(frequencies.columns, sort=False)
    replaced_cols = encoded.columns.intersection(frequencies.columns, sort=False)
    features = (
        encoded.drop(columns=replaced_cols)
        .skb.concat([frequencies], axis=1)[feature_cols]
        .astype(np.float32)
    )
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score the single hold-out with R². The splitter on mark_as_X drives.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
