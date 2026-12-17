import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


def get_decomp_union(n_components=10, include_random_projections=True):
    transformers = [
        ("identity", Pipeline([("passthrough", "passthrough")])),
        ("pca", PCA(n_components=n_components, random_state=42)),
        ("tsvd", TruncatedSVD(n_components=n_components, random_state=42)),
        (
            "ica",
            FastICA(
                n_components=n_components,
                random_state=42,
                max_iter=1000,
                tol=1e-3,
            ),
        ),
    ]
    if include_random_projections:
        transformers.extend(
            [
                (
                    "grp",
                    GaussianRandomProjection(
                        n_components=n_components, random_state=42
                    ),
                ),
                (
                    "srp",
                    SparseRandomProjection(
                        n_components=n_components, random_state=42
                    ),
                ),
            ]
        )
    return FeatureUnion(transformers)


def build_stacking_ensemble(
    n_decomp_components=10,
    include_random_projections=True,
    model_family="hybrid",
):
    # Keep decomposition and scaling inside the base pipelines so they are
    # refit on the training portion of each of stacking's five internal folds.
    decomp_union = get_decomp_union(
        n_components=n_decomp_components,
        include_random_projections=include_random_projections,
    )
    linear_preprocessor = Pipeline(
        [("decomp", decomp_union), ("scale", RobustScaler())]
    )
    tree_preprocessor = Pipeline([("decomp", decomp_union)])

    def tree_pipeline(model):
        return Pipeline([("prep", tree_preprocessor), ("model", model)])

    def linear_pipeline(model):
        return Pipeline([("prep", linear_preprocessor), ("model", model)])

    estimators = [
        (
            "lgb",
            tree_pipeline(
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
                )
            ),
        ),
        (
            "xgb",
            tree_pipeline(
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
                )
            ),
        ),
        (
            "cb",
            tree_pipeline(
                CatBoostRegressor(
                    iterations=500,
                    learning_rate=0.02,
                    depth=3,
                    l2_leaf_reg=5.0,
                    random_seed=42,
                    verbose=False,
                )
            ),
        ),
    ]

    if model_family != "tree_only":
        estimators.extend(
            [
                (
                    "krr",
                    linear_pipeline(
                        KernelRidge(
                            alpha=0.6, kernel="polynomial", degree=2, coef0=2.5
                        )
                    ),
                ),
                (
                    "huber",
                    linear_pipeline(
                        HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000)
                    ),
                ),
                (
                    "bayesian_ridge",
                    linear_pipeline(
                        BayesianRidge(
                            max_iter=1000,
                            alpha_1=1e-6,
                            alpha_2=1e-6,
                            lambda_1=1e-6,
                            lambda_2=1e-6,
                        )
                    ),
                ),
            ]
        )

    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features. ShuffleSplit reproduces the original
    # single, unstratified 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Stringify only the original object columns. Keep their dtype as object
    # for selection even when pandas represents astype(str) as a string dtype.
    # Fit the ordinal encoder on the outer training rows only, fixing the
    # original's pre-split encoding leak. Restore the source feature order.
    categorical = X.select_dtypes(include=["object"]).astype(str).astype(object)
    other = X.select_dtypes(exclude=["object"])
    combined = other.skb.concat([categorical], axis=1)
    encoded = combined.skb.apply(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        cols=s.has_dtype(np.dtype("object")),
    )
    features = encoded[X.columns].astype(np.float32)

    variants = {
        "Baseline (Full Ensemble: Hybrid + All Decomps @ 10)": features.skb.apply(build_stacking_ensemble(10, True, "hybrid"), y=y),
        "Ablation 1 (Without Random Projections: PCA/TSVD/ICA only)": features.skb.apply(build_stacking_ensemble(10, False, "hybrid"), y=y),
        "Ablation 2 (Tree Models Only: LGB + XGB + CB)": features.skb.apply(build_stacking_ensemble(10, True, "tree_only"), y=y),
        "Ablation 3 (Low Decomposition Capacity: n_components=4)": features.skb.apply(build_stacking_ensemble(4, True, "hybrid"), y=y),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score all four original configurations on the same hold-out using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
