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
from sklearn.linear_model import BayesianRidge, LassoCV, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection


class OptionalOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Fit the ordinal mapping only when the input has object columns."""

    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1] > 0:
            self.encoder_ = (
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )
                .set_output(transform="pandas")
                .fit(X)
            )
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X
        return self.encoder_.transform(X)


def build_stacking_ensemble():
    # Keep these preprocessors inside the base pipelines so stacking fits them
    # anew on each of its internal training splits.
    encoder_ct = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_include=["object", "category"]),
            ),
            (
                "num",
                "passthrough",
                make_column_selector(dtype_include=["number"]),
            ),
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

    tree_preprocessor = Pipeline(
        [("encode", encoder_ct), ("decomp", decomp_union)]
    )
    linear_preprocessor = Pipeline(
        [("encode", encoder_ct), ("decomp", decomp_union), ("scale", StandardScaler())]
    )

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
            "lasso",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    (
                        "model",
                        LassoCV(cv=5, positive=True, random_state=42, max_iter=2000),
                    ),
                ]
            ),
        ),
        (
            "ridge",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5)),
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
        final_estimator=RidgeCV(alphas=np.logspace(0, 5, 50), cv=5),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data: record the CSV read without reading it on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Encode object columns only, restore the original feature order, and
    # cast to float32. Fit the ordinal mapping on training rows only; the
    # original leaked validation categories by fitting before the split.
    object_columns = X.select_dtypes(include=["object"]).columns
    object_text = X[object_columns].astype(str)
    encoded = object_text.skb.apply(
        OptionalOrdinalEncoder(), no_wrap=True, unsupervised=True
    )
    other_features = X.drop(columns=object_columns)
    features = (
        skrub.deferred(pd.concat)([other_features, encoded], axis=1)
        .reindex(columns=X.columns)
        .astype(np.float32)
    )
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score R² on the hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
