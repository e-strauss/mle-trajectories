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
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Learn frequencies of the ordinal codes on the training rows."""

    def fit(self, X, y=None):
        self.frequencies_ = X.apply(pd.Series.value_counts, normalize=True)
        return self

    def transform(self, X):
        # The input schema determines the new names and their append order.
        return pd.DataFrame(
            {
                f"{col}_freq": X[col].map(self.frequencies_[col]).fillna(0)
                for col in X.columns
            },
            index=X.index,
        )


class WidthLimitedReduction(TransformerMixin, BaseEstimator):
    """Apply one reducer, capping its component count at the input width."""

    def __init__(self, reducer):
        self.reducer = reducer

    def _make_reducer(self, X):
        return clone(self.reducer).set_params(
            n_components=min(self.reducer.n_components, X.shape[1])
        )

    def fit(self, X, y=None):
        self.reducer_ = self._make_reducer(X).fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.reducer_ = self._make_reducer(X)
        reduced = self.reducer_.fit_transform(X.to_numpy())
        return pd.DataFrame(reduced, index=X.index)

    def transform(self, X):
        return pd.DataFrame(self.reducer_.transform(X.to_numpy()), index=X.index)


def build_stacking_ensemble():
    # Keep these preprocessors inside the base pipelines so stacking's
    # internal five-fold fits re-fit them on their own training partitions.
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
    linear_preprocessor = Pipeline(
        [("encode", encoder_ct), ("decomp", decomp_union), ("scale", RobustScaler())]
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
                        # Same CatBoost fit, with cloning support for stacking.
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
    # 1. Load Data — record the CSV read without opening the file at import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original 80/20 split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — select by the original dtypes and preserve both
    #    empty-subset branches. Fit the ordinal and frequency encoders separately.
    categorical = X.select_dtypes(include=["object", "category"])
    binary = X.select_dtypes(exclude=["object", "category"])
    ordinal = categorical.astype(str).skb.apply(
        OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    frequencies = ordinal.skb.apply(FrequencyEncoder(), no_wrap=True)
    # Replace categorical columns in their original positions, then append frequencies.
    encoded = binary.skb.concat([ordinal], axis=1).reindex(columns=X.columns)
    encoded = encoded.skb.concat([frequencies], axis=1)
    base = (categorical.shape[1] > 0).skb.if_else(encoded, X)

    aggregates = base.assign(
        nonzero_count=(binary != 0).sum(axis=1),
        sparsity_ratio=(binary == 0).mean(axis=1),
        row_sum=binary.sum(axis=1),
        row_std=binary.std(axis=1),
    )

    # Ten is the original cap, not an assumed column count. Each reducer
    # determines min(10, input width) at fit time and is a separate plan node.
    pca = binary.skb.apply(
        WidthLimitedReduction(PCA(n_components=10, random_state=42)),
        no_wrap=True,
    ).add_prefix("pca_")
    tsvd = binary.skb.apply(
        WidthLimitedReduction(TruncatedSVD(n_components=10, random_state=42)),
        no_wrap=True,
    ).add_prefix("tsvd_")
    ica = binary.skb.apply(
        WidthLimitedReduction(FastICA(n_components=10, random_state=42, max_iter=1000)),
        no_wrap=True,
    ).add_prefix("ica_")
    grp = binary.skb.apply(
        WidthLimitedReduction(GaussianRandomProjection(n_components=10, random_state=42)),
        no_wrap=True,
    ).add_prefix("grp_")

    augmented = aggregates.skb.concat([pca, tsvd, ica, grp], axis=1)
    features = (binary.shape[1] > 0).skb.if_else(augmented, base).astype(np.float32)
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score the single hold-out with R². The splitter on mark_as_X drives scoring.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
