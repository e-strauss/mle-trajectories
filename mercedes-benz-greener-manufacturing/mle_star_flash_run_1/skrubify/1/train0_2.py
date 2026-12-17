import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from skrub import selectors as s


class ObjectToCategory(TransformerMixin, BaseEstimator):
    """Learn category levels on the training rows and reuse them on the holdout."""

    def fit(self, X, y=None):
        self.category_dtypes_ = (
            X.select_dtypes(include=["object"]).astype("category").dtypes.to_dict()
        )
        return self

    def transform(self, X):
        return X.astype(self.category_dtypes_)


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


def build_stacking_ensemble():
    return StackingRegressor(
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
                "krr",
                make_pipeline(
                    RobustScaler(),
                    KernelRidge(
                        alpha=0.6, kernel="polynomial", degree=2, coef0=2.5
                    ),
                ),
            ),
            (
                "enet",
                make_pipeline(
                    RobustScaler(),
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9], cv=5, random_state=42
                    ),
                ),
            ),
        ],
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


def blend_predictions(stack_pred, ref_pred, mode):
    if mode == "fit":
        return None
    return 0.6 * stack_pred + 0.4 * ref_pred


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the read without opening the file on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — both branches share the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit the two branches of the original blend.
    object_cols = X.select_dtypes(include=["object"])
    other_cols = X.select_dtypes(exclude=["object"])

    # Preserve the original string conversion. The object cast keeps the same
    # columns selectable even when pandas stores astype(str) as a string dtype.
    stack_strings = other_cols.join(object_cols.astype(str).astype(object))
    # Fit the ordinal vocabulary on training rows only, not on the whole table.
    X_stack = (
        stack_strings.skb.apply(
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            cols=s.has_dtype(object),
        )
        .reindex(columns=X.columns)
        .astype(np.float32)
    )
    pred_stack = X_stack.skb.apply(build_stacking_ensemble(), y=y)

    # Learn the reference category levels on the outer training rows and apply
    # that dtype to the holdout. A fresh astype("category") on each split
    # would rebuild the codes from that split's own values.
    X_ref = (
        other_cols.join(object_cols)
        .reindex(columns=X.columns)
        .skb.apply(ObjectToCategory(), no_wrap=True)
    )
    # The original used the scored hold-out for early stopping. Keep its
    # 50-round patience, but take an inner 80/20 split of the training rows
    # so the scored hold-out does not influence the stopping point.
    ref_split = X_ref.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    ref_model = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.01,
        max_depth=4,
        num_leaves=15,
        subsample=0.7,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=5.0,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    pred_ref = ref_split["X"].skb.apply(
        ref_model,
        y=ref_split.get("y", y),
        fit_kwargs={
            "eval_set": [(ref_split["X_val"], ref_split["y_val"])],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    pred = pred_stack.skb.apply_func(blend_predictions, pred_ref, skrub.eval_mode())

    # 4. Score the blend with R² on the hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
