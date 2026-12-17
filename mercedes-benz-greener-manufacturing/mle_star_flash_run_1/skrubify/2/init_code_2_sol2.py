import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Learn sorted string-label codes from the fold and external vocabulary."""

    def fit(self, X, y=None, *, test_values):
        self.encoder_ = None
        if X.shape[1] == 0:
            return self

        combined = pd.concat(
            [X, test_values.reindex(columns=X.columns)], ignore_index=True
        )
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ).fit(combined.to_numpy(dtype=object, na_value=np.nan))

        # A genuine missing value sorts last, as in LabelEncoder. NaNs added
        # only to align absent test columns must not become learned labels.
        seen_missing = X.isna().any() | test_values.isna().any().reindex(
            X.columns, fill_value=False
        )
        last_codes = pd.Series(self.encoder_.categories_, index=X.columns).str.len() - 1
        self.missing_codes_ = last_codes.where(seen_missing, -1)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if self.encoder_ is None:
            return X
        codes = self.encoder_.transform(X.to_numpy(dtype=object, na_value=np.nan))
        return (
            pd.DataFrame(codes, index=X.index, columns=X.columns)
            .fillna(self.missing_codes_)
            .astype(np.int64)
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Carve an early-stopping evaluation set out of the outer training rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class DMatrixRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # Match xgb.train's original DMatrix input rather than QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # The original Booster.predict used all fitted rounds, including the
        # rounds after best_iteration. XGBRegressor.predict would stop at it.
        return self.get_booster().predict(xgb.DMatrix(X))


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Read the documented test file directly, without the
    #    existence guard: its values affect the encoding used in validation.
    #    Test prediction and submission generation are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Encode exactly the nonnumeric columns and restore the original order.
    #    Fit the vocabulary without the scored rows, fixing the original leak.
    #    A label found only in those rows gets the reserved code -1.
    nonnumeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
    categorical = X.skb.select(nonnumeric).astype(str)
    shared_columns = test_data.columns.intersection(categorical.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    encoded = categorical.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    features = (
        X.drop(columns=categorical.columns)
        .skb.concat([encoded], axis=1)
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    #    The original early-stopped on the scored rows. Keep the 50-round
    #    patience and 1,500-round cap, but use an inner 80/20 split instead.
    parts = features.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit, y_fit = parts["X"], parts.get("y", y)
    X_val, y_val = parts["X_val"], parts["y_val"]

    pred = X_fit.skb.apply(
        DMatrixRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.008,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "verbose": False,
        },
    )

    # 4. Score R² on the original holdout, using the splitter on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
