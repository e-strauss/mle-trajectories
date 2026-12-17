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
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection


class OptionalOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Fit the ordinal encoder only when the input has object columns."""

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


def build_pipeline_ensemble(use_decomp=True, use_ohe=True, meta_learner_type="lasso_pos"):
    # Keep these preprocessors inside the base estimators so stacking refits
    # them on each of its internal training splits, as in the original.
    linear_steps = []
    if use_ohe:
        linear_steps.append(
            (
                "encode",
                ColumnTransformer(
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
                ),
            )
        )

    if use_decomp:
        decomp_union = FeatureUnion(
            [
                ("identity", Pipeline([("passthrough", "passthrough")])),
                ("pca", PCA(n_components=8, random_state=42)),
                ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
                ("ica", FastICA(n_components=8, random_state=42, max_iter=1000)),
                ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
            ]
        )
        linear_steps.append(("decomp", decomp_union))
        tree_preprocessor = Pipeline([("decomp", decomp_union)])

    linear_steps.append(("scale", RobustScaler()))
    linear_preprocessor = Pipeline(linear_steps)

    def make_tree_pipeline(model):
        if use_decomp:
            return Pipeline([("prep", tree_preprocessor), ("model", model)])
        return model

    estimators = [
        (
            "lgb",
            make_tree_pipeline(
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
                )
            ),
        ),
        (
            "xgb",
            make_tree_pipeline(
                xgb.XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    subsample=0.8,
                    reg_alpha=1.0,
                    random_state=42,
                    verbosity=0,
                )
            ),
        ),
        (
            "cb",
            make_tree_pipeline(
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

    if meta_learner_type == "lasso_pos":
        meta_learner = LassoCV(
            alphas=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
            positive=True,
            cv=5,
            random_state=42,
            max_iter=2000,
        )
    elif meta_learner_type == "ridge":
        meta_learner = RidgeCV(alphas=np.logspace(-2, 3, 30))

    return StackingRegressor(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without opening the file at import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the raw target and reproduce the single 80/20 split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and model — learn the ordinal mapping on the outer training
    #    rows only, rather than before the hold-out split. Restore the original
    #    column order and float32 dtype before passing features to the stack.
    object_cols = X.select_dtypes(include=["object"])
    encoded = object_cols.astype(str).skb.apply(
        OptionalOrdinalEncoder(), no_wrap=True, unsupervised=True
    )
    features = (
        X.drop(columns=object_cols.columns)
        .skb.concat([encoded], axis=1)
        .reindex(columns=X.columns)
        .astype(np.float32)
    )

    variants = {
        "Full Baseline (Decomp + OHE + LassoCV Positive)": features.skb.apply(build_pipeline_ensemble(
                use_decomp=True, use_ohe=True, meta_learner_type="lasso_pos"
            ), y=y),
        "Ablation 1 (Without Decomposition Features)": features.skb.apply(build_pipeline_ensemble(
                use_decomp=False, use_ohe=True, meta_learner_type="lasso_pos"
            ), y=y),
        "Ablation 2 (Meta-Learner: RidgeCV instead of LassoCV Positive)": features.skb.apply(build_pipeline_ensemble(
                use_decomp=True, use_ohe=True, meta_learner_type="ridge"
            ), y=y),
        "Ablation 3 (Without One-Hot Encoding in Linear Preprocessor)": features.skb.apply(build_pipeline_ensemble(
                use_decomp=True, use_ohe=False, meta_learner_type="lasso_pos"
            ), y=y),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score the four exact variants on the same hold-out using R².
    #    Report the scores directly rather than reprinting them as baseline deltas.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
