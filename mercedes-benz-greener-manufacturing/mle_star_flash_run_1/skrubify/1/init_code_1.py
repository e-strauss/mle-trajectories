import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split


class FrozenDummyEncoder(TransformerMixin, BaseEstimator):
    """Keep the training dummy vocabulary and dropped baseline for scored rows."""

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(include=["object"]).columns.tolist()
        self.category_dtypes_ = {
            col: pd.Categorical(X[col]).dtype for col in self.cat_cols_
        }
        # Preserve the source's training names, order, dtypes, and drop-first rule.
        encoded = pd.get_dummies(X, columns=self.cat_cols_, drop_first=True)
        self.encoded_columns_ = encoded.columns
        return encoded

    def transform(self, X):
        # The source re-fit dummies on the scored batch, letting its categories
        # choose a different baseline. Freeze that mapping to fix the leak.
        categorical = X.astype(self.category_dtypes_)
        return pd.get_dummies(
            categorical, columns=self.cat_cols_, drop_first=True
        ).reindex(columns=self.encoded_columns_, fill_value=0)


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer training rows into XGBoost fit and early-stopping rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without opening the file at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and preserve the single 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — retain the encoded columns first, followed by the
    # PCA, ICA, and SVD blocks in the original FeatureUnion order.
    encoded = X.skb.apply(FrozenDummyEncoder(), no_wrap=True)
    pca = encoded.skb.apply(
        PCA(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    )
    ica = encoded.skb.apply(
        FastICA(
            n_components=10, random_state=42, max_iter=1000, tol=1e-3
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    tsvd = encoded.skb.apply(
        TruncatedSVD(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    )
    features = encoded.skb.concat([pca, ica, tsvd], axis=1)
    # Match the original float32, unnamed input to XGBoost.
    design = features.to_numpy(dtype=np.float32)

    # The original used the scored holdout for early stopping. Instead, reserve
    # 20% of the outer training rows for stopping, after fitting preprocessing
    # on the outer training fold. The scored holdout is not used for stopping.
    fit_parts = design.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = fit_parts["X"]
    y_fit = fit_parts.get("y", y)
    X_val, y_val = fit_parts["X_val"], fit_parts["y_val"]

    model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.005,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42,
        early_stopping_rounds=50,
        eval_metric="rmse",
    )
    pred = X_fit.skb.apply(
        model,
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # 4. Score — report R² on the single holdout declared by mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
