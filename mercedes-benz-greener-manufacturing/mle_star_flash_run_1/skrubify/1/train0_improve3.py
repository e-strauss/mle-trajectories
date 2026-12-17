import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from sklearn.svm import SVR


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without executing it on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — retain the object-dtype check and string cast.
    # Learn the ordinal mapping on the outer training rows only; the original
    # fitted it before splitting. Restore the original feature order after encoding.
    categorical = X.select_dtypes(include=["object"])
    categorical_columns = categorical.columns
    encoded = categorical.astype(str).skb.apply(
        OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    encoded_features = (
        X.drop(columns=categorical_columns)
        .skb.concat([encoded], axis=1)
        .reindex(columns=X.columns)
    )
    features = (categorical_columns.size > 0).skb.if_else(
        encoded_features, X
    ).astype(np.float32)

    # Keep the stack's internal five-fold CV and the preprocessing fitted
    # independently inside each SVR, kernel ridge, and ElasticNet pipeline.
    model = StackingRegressor(
        estimators=[
            (
                "lgb",
                lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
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
                "et",
                ExtraTreesRegressor(
                    n_estimators=300,
                    max_depth=5,
                    min_samples_leaf=4,
                    max_features=0.6,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
            (
                "svr",
                make_pipeline(
                    VarianceThreshold(),
                    RobustScaler(),
                    SVR(C=1.0, epsilon=0.1, kernel="rbf"),
                ),
            ),
            (
                "krr",
                make_pipeline(
                    VarianceThreshold(),
                    RobustScaler(),
                    KernelRidge(
                        alpha=0.6,
                        kernel="polynomial",
                        degree=2,
                        coef0=2.5,
                    ),
                ),
            ),
            (
                "enet",
                make_pipeline(
                    VarianceThreshold(),
                    RobustScaler(),
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9],
                        cv=5,
                        random_state=42,
                    ),
                ),
            ),
        ],
        final_estimator=LinearRegression(positive=True),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    pred = features.skb.apply(model, y=y)

    # 4. Score R² on the single holdout declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
