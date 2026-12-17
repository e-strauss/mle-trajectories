import pandas as pd
import skrub
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from skrub import selectors as s


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the outer fold's training rows."""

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
    # 1. Load Data. Omit the optional test-file read and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Cast nonnumeric columns to strings without changing column order.
    # Supply the dtype-derived categorical column names to CatBoost at fit time.
    nonnumeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cat_columns = X.skb.select(nonnumeric).columns
    cat_features = cat_columns.tolist()
    features = X.astype(cat_columns.skb.apply_func(dict.fromkeys, str))

    # The original early-stopped on the scored hold-out. Keep the 50-round
    # patience, but reserve an inner 20% of the training rows for early stopping.
    split = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)

    # Select the raw labels aligned to the inner fit rows. No target values are
    # transformed, and scoring still uses the original mark_as_y node.
    y = split.get("y", y)
    model = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=5.0,
        subsample=0.8,
        random_seed=42,
        eval_metric="RMSE",
        verbose=False,
    )
    pred = split["X"].skb.apply(
        model,
        y=y,
        fit_kwargs={
            "cat_features": cat_features,
            "eval_set": (split["X_val"], split["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    # 4. Score R² on the single outer hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
