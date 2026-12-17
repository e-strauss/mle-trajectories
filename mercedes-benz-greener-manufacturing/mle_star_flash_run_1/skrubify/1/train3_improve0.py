from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler


def build_stacking_ensemble():
    encoder_ct = ColumnTransformer(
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
            ("pca", PCA(n_components=12, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=12, random_state=42)),
            ("ica", FastICA(n_components=12, random_state=42, max_iter=1000)),
        ]
    )

    # Keep these preprocessors inside the base pipelines so stacking refits
    # them on its own training partitions when generating out-of-fold predictions.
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
    # 1. Load data lazily.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Cast only the original object columns to strings. Cast their containers
    # back to object so the encoder's selector also works when pandas infers a
    # dedicated string dtype. An empty selection leaves the frame unchanged.
    object_columns = X.select_dtypes(include=["object"]).columns
    string_dtypes = object_columns.skb.apply_func(dict.fromkeys, str)
    object_dtypes = object_columns.skb.apply_func(dict.fromkeys, object)
    X_strings = X.astype(string_dtypes).astype(object_dtypes)

    # Fit the ordinal vocabulary only on training rows, fixing the original
    # pre-split fit. Restore the original column order before converting to float32.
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
    encoded = X_strings.skb.apply(ordinal, no_wrap=True)
    features = encoded[X.columns].astype(np.float32)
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
