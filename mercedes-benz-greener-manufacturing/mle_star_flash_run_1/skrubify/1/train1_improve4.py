import lightgbm as lgb
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection


def build_stacking_ensemble():
    encoder = ColumnTransformer(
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

    decomposition = FeatureUnion(
        [
            ("identity", FunctionTransformer()),
            ("pca", PCA(n_components=8, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
            ("ica", FastICA(n_components=8, random_state=42, max_iter=1000, tol=1e-2)),
            ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
        ]
    )

    base_preprocessor = Pipeline(
        [
            ("encode", encoder),
            ("var_thresh", VarianceThreshold(threshold=0.0)),
            ("decomp", decomposition),
        ]
    )
    tree_preprocessor = Pipeline([("prep", base_preprocessor)])
    linear_preprocessor = Pipeline(
        [("prep", base_preprocessor), ("scale", RobustScaler())]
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
                            colsample_bytree=0.5,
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
                            colsample_bytree=0.5,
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
                            rsm=0.5,
                            subsample=0.8,
                            bootstrap_type="Bernoulli",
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
                        KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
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

    meta_learner = LassoCV(
        alphas=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
        positive=True,
        cv=5,
        random_state=42,
        max_iter=2000,
    )

    return StackingRegressor(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original single 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Keep preprocessing in each base estimator's pipeline so the stack
    #    refits it on each inner training fold when generating out-of-fold predictions.
    pred = X.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Report R² on the single outer validation split.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
