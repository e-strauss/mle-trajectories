import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_regression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from sklearn.svm import SVR
from skrub import selectors as s


def build_stacking_ensemble():
    # Keep feature selection and scaling inside each base estimator's pipeline:
    # StackingRegressor must refit them on each of its internal training splits.
    estimators = [
        (
            "lgb",
            lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.02,
                max_depth=3,
                num_leaves=7,
                colsample_bytree=0.6,
                subsample=0.8,
                subsample_freq=1,
                reg_alpha=1.0,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1,
            ),
        ),
        (
            "xgb",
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
        (
            "cb",
            CatBoostRegressor(
                iterations=500,
                learning_rate=0.02,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=42,
                verbose=False,
            ),
        ),
        (
            "krr",
            make_pipeline(
                VarianceThreshold(threshold=0.0),
                SelectPercentile(score_func=f_regression, percentile=60),
                RobustScaler(),
                KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
            ),
        ),
        (
            "lasso",
            make_pipeline(
                VarianceThreshold(threshold=0.0),
                SelectPercentile(score_func=f_regression, percentile=60),
                RobustScaler(),
                LassoCV(alphas=np.logspace(-3, 1, 50), cv=5, random_state=42),
            ),
        ),
        (
            "svr",
            make_pipeline(
                VarianceThreshold(threshold=0.0),
                SelectPercentile(score_func=f_regression, percentile=60),
                RobustScaler(),
                SVR(C=10.0, epsilon=0.1, kernel="rbf"),
            ),
        ),
        (
            "enet",
            make_pipeline(
                VarianceThreshold(threshold=0.0),
                SelectPercentile(score_func=f_regression, percentile=60),
                RobustScaler(),
                ElasticNetCV(
                    l1_ratio=[0.1, 0.5, 0.7, 0.9], cv=5, random_state=42
                ),
            ),
        ),
    ]
    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 30)),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Cast and ordinal-encode only object columns. Fit the encoder on the
    #    holdout's training rows, rather than leaking categories from validation.
    categorical = X.select_dtypes(include=["object"])
    other = X.select_dtypes(exclude=["object"])
    encoded = categorical.astype(str).skb.apply(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        cols=s.all(),
    )
    reordered = other.skb.concat([encoded], axis=1).reindex(columns=X.columns)
    features = (categorical.shape[1] > 0).skb.if_else(reordered, X).astype(np.float32)
    pred = features.skb.apply(build_stacking_ensemble(), y=y)

    # 4. Score the single holdout with R²; the stack's internal CV is unchanged.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
