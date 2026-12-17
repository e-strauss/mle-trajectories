import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from skrub import selectors as s


def get_base_estimators():
    return {
        "lgb": lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.02,
            max_depth=3,
            colsample_bytree=0.6,
            reg_alpha=1.0,
            random_state=42,
            verbose=-1,
        ),
        "xgb": xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.02,
            max_depth=3,
            colsample_bytree=0.6,
            reg_alpha=1.0,
            random_state=42,
            verbosity=0,
        ),
        "cb": CatBoostRegressor(
            iterations=500,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=False,
        ),
        "krr": make_pipeline(
            RobustScaler(),
            KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
        ),
        "enet": make_pipeline(
            RobustScaler(),
            ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9], cv=5, random_state=42),
        ),
    }


def make_stack(base_estimators, omit=None):
    return StackingRegressor(
        estimators=[
            (name, estimator)
            for name, estimator in base_estimators.items()
            if name != omit
        ],
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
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

    # 3. Stringify only the columns the original selected by object dtype.
    # Keep their dtype as object after stringification so the encoder selector
    # still matches them on pandas versions with a dedicated string dtype.
    # An empty object subset leaves no columns for the encoder to transform.
    categorical = X.select_dtypes(include=["object"])
    categorical_text = categorical.astype(str).astype(object)
    prepared = skrub.deferred(pd.concat)(
        [X.drop(columns=categorical.columns), categorical_text], axis=1
    )
    # Fit the ordinal vocabulary on training rows only; the original fit it
    # before the holdout split. Restore the original feature order.
    encoded = prepared.skb.apply(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        cols=s.has_dtype(np.dtype("object")),
    )
    features = encoded[X.columns].astype(np.float32)

    # Keep the stack's internal five-fold CV and score exactly the baseline
    # and the five leave-one-estimator-out ablations.
    base = get_base_estimators()
    variants = {
        "Baseline (All Estimators)": features.skb.apply(make_stack(base), y=y),
        "Without lgb": features.skb.apply(make_stack(base, omit="lgb"), y=y),
        "Without xgb": features.skb.apply(make_stack(base, omit="xgb"), y=y),
        "Without cb": features.skb.apply(make_stack(base, omit="cb"), y=y),
        "Without krr": features.skb.apply(make_stack(base, omit="krr"), y=y),
        "Without enet": features.skb.apply(make_stack(base, omit="enet"), y=y),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score each variant with R² on the same holdout rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
