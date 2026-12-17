import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection


def get_decomp_union():
    return FeatureUnion(
        [
            ("identity", FunctionTransformer()),
            ("pca", PCA(n_components=10, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
            ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
            ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
            ("srp", SparseRandomProjection(n_components=10, random_state=42)),
        ]
    )


def build_stacking_ensemble(
    tree_use_decomp=True,
    scaler_type="robust",
    passthrough_meta=False,
):
    # Keep each base learner's preprocessing inside its pipeline so stacking
    # refits it when generating its five folds of out-of-fold predictions.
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

    decomp_union = get_decomp_union()

    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = FunctionTransformer()

    linear_preprocessor = Pipeline(
        [("encode", encoder_ct), ("decomp", decomp_union), ("scale", scaler)]
    )
    if tree_use_decomp:
        tree_preprocessor = Pipeline([("decomp", decomp_union)])
    else:
        tree_preprocessor = Pipeline([("identity", FunctionTransformer())])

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
        passthrough=passthrough_meta,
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

    # 3. Preprocess and fit — learn ordinal categories on the outer training
    # rows only, rather than on the full table before splitting.
    # Keep the stringified values in object columns so the encoder selects
    # exactly the original object columns, even with pandas' string dtype.
    object_strings = X.select_dtypes(include=["object"]).astype(str).astype(object)
    non_object = X.select_dtypes(exclude=["object"])
    encoding_input = skrub.deferred(pd.concat)([object_strings, non_object], axis=1)

    # ColumnTransformer skips the encoder when no object columns are present.
    upstream_encoder = ColumnTransformer(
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

    encoded = encoding_input.skb.apply(upstream_encoder, no_wrap=True)
    features = encoded.reindex(columns=X.columns).astype(np.float32)

    variants = {
        "Baseline": features.skb.apply(build_stacking_ensemble(), y=y),
        "Tree Models without Decomposition": features.skb.apply(build_stacking_ensemble(
                tree_use_decomp=False, scaler_type="robust", passthrough_meta=False
            ), y=y),
        "Meta-Learner Passthrough True": features.skb.apply(build_stacking_ensemble(
                tree_use_decomp=True, scaler_type="robust", passthrough_meta=True
            ), y=y),
        "Linear Preprocessor StandardScaler": features.skb.apply(build_stacking_ensemble(
                tree_use_decomp=True, scaler_type="standard", passthrough_meta=False
            ), y=y),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score the four original configurations by R² on the same holdout.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}"
        )
