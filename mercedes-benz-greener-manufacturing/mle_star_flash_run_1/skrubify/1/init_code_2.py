import lightgbm as lgb
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split


class ObjectToCategory(TransformerMixin, BaseEstimator):
    """Learn category levels for object columns and preserve feature order."""

    def fit(self, X, y=None):
        self.category_dtypes_ = (
            X.select_dtypes(include=["object"]).astype("category").dtypes.to_dict()
        )
        return self

    def transform(self, X):
        return X.astype(self.category_dtypes_)


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer training rows into fitting and early-stopping sets."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without opening the file at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original holdout rows.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — retain LightGBM's native categorical handling.
    #    Learn category levels on the outer training rows rather than the full table.
    features = X.skb.apply(ObjectToCategory(), no_wrap=True)

    #    The original used the scored holdout for early stopping. Keep the
    #    20% fraction and 50-round patience, but draw the eval set from the
    #    outer training rows so the scored holdout does not guide training.
    split = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = split["X"]
    y_fit = split.get("y", y)
    X_val, y_val = split["X_val"], split["y_val"]

    model = lgb.LGBMRegressor(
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
    pred = X_fit.skb.apply(
        model,
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    # 4. Score R² on the single outer holdout declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
