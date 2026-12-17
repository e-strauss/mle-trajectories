import pandas as pd
import skrub
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer fold's training rows into fit and early-stopping sets."""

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
    # 1. Load data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Cast only the object columns to str, preserving column order.
    # Pass the data-derived categorical names to CatBoost at fit time.
    cat_index = X.select_dtypes(include=["object"]).columns
    cat_cols = cat_index.tolist()
    cat_dtypes = cat_index.skb.apply_func(dict.fromkeys, str)
    features = X.astype(cat_dtypes)

    # The original early-stopped on the scored hold-out. Keep the split fraction
    # and patience, but take the eval set only from the outer training rows.
    parts = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    y_fit = parts.get("y", y)
    model = CatBoostRegressor(
        iterations=1500,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=5.0,
        loss_function="RMSE",
        eval_metric="R2",
        random_seed=42,
        verbose=False,
    )
    pred = parts["X"].skb.apply(
        model,
        y=y_fit,
        fit_kwargs={
            "cat_features": cat_cols,
            "eval_set": (parts["X_val"], parts["y_val"]),
            "early_stopping_rounds": 50,
        },
    )

    # 4. Score R² on the original outer hold-out using the splitter on X.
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
