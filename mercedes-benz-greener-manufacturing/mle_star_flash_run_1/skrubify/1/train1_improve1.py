import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection


def build_stacking_ensemble():
    # Keep preprocessing in the base-estimator pipelines so the stack refits
    # it in each of its five internal folds when generating out-of-fold inputs.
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
            ("pca", PCA(n_components=12, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=12, random_state=42)),
            ("ica", FastICA(n_components=12, random_state=42, max_iter=1000)),
            ("grp", GaussianRandomProjection(n_components=12, random_state=42)),
        ]
    )

    linear_preprocessor = Pipeline(
        [
            ("encode", encoder_ct),
            ("variance_thresh", VarianceThreshold()),
            ("decomp", decomp_union),
            ("scale", RobustScaler()),
        ]
    )
    tree_preprocessor = Pipeline(
        [
            ("variance_thresh", VarianceThreshold()),
            ("decomp", decomp_union),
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
                            n_estimators=300,
                            learning_rate=0.02,
                            max_depth=3,
                            num_leaves=7,
                            colsample_bytree=0.6,
                            subsample=0.8,
                            reg_alpha=1.0,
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
            "et",
            Pipeline(
                [
                    ("prep", tree_preprocessor),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=200,
                            max_depth=6,
                            min_samples_split=4,
                            min_samples_leaf=2,
                            random_state=42,
                            n_jobs=-1,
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
                    ("prep", linear_preprocessor),
                    ("model", HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000)),
                ]
            ),
        ),
        (
            "enet",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    (
                        "model",
                        ElasticNetCV(
                            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95],
                            cv=5,
                            random_state=42,
                            max_iter=2000,
                        ),
                    ),
                ]
            ),
        ),
    ]

    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(
            alphas=[1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
            cv=5,
        ),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without opening the file at import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the single 80/20 split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit the stack. Stringify only the original object
    # columns, retaining object dtype so the encoder selects exactly that block.
    object_columns = X.select_dtypes(include=["object"]).astype(str).astype(object)
    other_columns = X.select_dtypes(exclude=["object"])
    encoding_input = other_columns.skb.concat([object_columns], axis=1)

    # ColumnTransformer skips the encoder when no object columns exist. When
    # they do, it learns the vocabulary only from outer training rows, fixing
    # the original's pre-split fit. Restore original feature order before fitting.
    ordinal_encoding = ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                make_column_selector(dtype_include=["object"]),
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    features = (
        encoding_input.skb.apply(ordinal_encoding, no_wrap=True)
        .reindex(columns=X.columns)
        .astype(np.float32)
    )
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score R² on the single hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
