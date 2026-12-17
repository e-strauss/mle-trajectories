import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LassoCV, Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection


def build_stacking_ensemble():
    # Keep these preprocessors inside the base pipelines so stacking refits
    # them on each of its own five training folds.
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
        ]
    )

    tree_preprocessor = Pipeline(
        [
            ("encode", encoder_ct),
            ("var_thresh", VarianceThreshold(threshold=0.0)),
            ("decomp", decomp_union),
        ]
    )
    linear_preprocessor = Pipeline(
        [
            ("encode", encoder_ct),
            ("var_thresh", VarianceThreshold(threshold=0.0)),
            ("decomp", decomp_union),
            ("scale", StandardScaler()),
        ]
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
                            n_estimators=400,
                            learning_rate=0.01,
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
                            n_estimators=400,
                            learning_rate=0.01,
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
                            iterations=600,
                            learning_rate=0.01,
                            depth=3,
                            l2_leaf_reg=5.0,
                            subsample=0.8,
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
                    (
                        "model",
                        KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
                    ),
                ]
            ),
        ),
        (
            "ridge",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", Ridge(alpha=100.0, random_state=42)),
                ]
            ),
        ),
        (
            "lasso_cv",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    (
                        "model",
                        LassoCV(
                            alphas=np.logspace(-3, 1, 50),
                            max_iter=2000,
                            cv=5,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]

    return StackingRegressor(
        estimators=estimators,
        final_estimator=LassoCV(
            alphas=np.logspace(-3, 1, 50),
            positive=True,
            cv=5,
            random_state=42,
        ),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load data: record the CSV read without executing it on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Stringify only the original object columns. Cast them back to object
    #    storage so the dtype selector still identifies them on pandas versions
    #    where astype(str) produces a dedicated string dtype.
    categorical = X.select_dtypes(include=["object"]).astype(str).astype(object)
    other = X.select_dtypes(exclude=["object"])
    prepared = other.skb.concat([categorical], axis=1)

    # An empty object selection skips the encoder. Otherwise it learns its
    # vocabulary on the training rows only, fixing the original hold-out leak.
    ordinal = ColumnTransformer(
        [
            (
                "ordinal",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                make_column_selector(dtype_include=["object"]),
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    encoded = prepared.skb.apply(ordinal, no_wrap=True)
    features = encoded[X.columns].astype(np.float32)
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score R² on the one hold-out defined by mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
