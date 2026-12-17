import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, LinearRegression, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read. Test prediction and submission writing
    # are omitted because they do not contribute to the validation score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Encode only object columns, and skip encoding when none are present.
    # Fit the encoder on the outer training rows only; the original fit it
    # before splitting. Restore the original column order before casting.
    categorical = X.select_dtypes(include=["object"])
    other = X.select_dtypes(exclude=["object"])
    encoded = categorical.astype(str).skb.apply(
        OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    ordered = other.skb.concat([encoded], axis=1)[X.columns]
    features = (categorical.shape[1] > 0).skb.if_else(ordered, X).astype(np.float32)

    # Keep the stack's internal five-fold CV and each base learner's pipeline.
    model = StackingRegressor(
        estimators=[
            (
                "lgb",
                lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    subsample=0.8,
                    reg_alpha=1.0,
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
                    random_seed=42,
                    verbose=False,
                ),
            ),
            (
                "krr",
                make_pipeline(
                    VarianceThreshold(),
                    RobustScaler(),
                    KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
                ),
            ),
            (
                "enet",
                make_pipeline(
                    VarianceThreshold(),
                    RobustScaler(),
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9], cv=5, random_state=42
                    ),
                ),
            ),
            (
                "ridge",
                make_pipeline(
                    VarianceThreshold(),
                    RobustScaler(),
                    RidgeCV(alphas=np.logspace(-2, 3, 20)),
                ),
            ),
        ],
        final_estimator=LinearRegression(positive=True),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    pred = features.skb.apply(model, y=y)

    # 4. Report R² on the single holdout declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
