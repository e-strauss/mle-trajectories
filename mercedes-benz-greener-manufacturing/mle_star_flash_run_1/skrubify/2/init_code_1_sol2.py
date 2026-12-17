import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer fold's training rows for early stopping."""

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
    # 1. Load Data. Test prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the original model.
    # Select by the original CSV dtypes, before encoding changes them.
    numeric_raw = X.select_dtypes(include=["number", "bool"])
    category_strings = X.drop(columns=numeric_raw.columns).astype(str)
    # Preserve lexical order. If astype(str) preserves missing values
    # (pandas 3), sort them after strings, as LabelEncoder does.
    category_strings = ("0" + category_strings).fillna("1")
    typed = skrub.deferred(pd.concat)([numeric_raw, category_strings], axis=1)

    # Match LabelEncoder's per-column lexical ordering for known categories.
    # Fit only on the fold's training rows to fix the full-table encoding leak;
    # categories seen only at validation get -1.
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                make_column_selector(dtype_exclude=["number", "bool"]),
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    encoded = typed.skb.apply(encoder, no_wrap=True, unsupervised=True)
    encoded = (
        encoded.reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float64)
    )

    # Decompose only the originally numeric columns and append the results
    # in the original FeatureUnion order.
    numeric = encoded[numeric_raw.columns]
    pca = numeric.skb.apply(
        PCA(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
        unsupervised=True,
    )
    ica = numeric.skb.apply(
        FastICA(n_components=10, random_state=42, max_iter=1000).set_output(
            transform="pandas"
        ),
        no_wrap=True,
        unsupervised=True,
    )
    tsvd = numeric.skb.apply(
        TruncatedSVD(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
        unsupervised=True,
    )
    features = skrub.deferred(pd.concat)(
        [encoded, pca, ica, tsvd], axis=1, ignore_index=True
    )

    # The original early-stopped on the rows it scored. Keep the 50-round
    # patience, but draw the eval set from the outer training rows instead.
    parts = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit, X_val = parts["X"], parts["X_val"]
    # These nodes select rows from the raw target without changing its values.
    y_fit, y_val = parts["y"], parts["y_val"]

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=2.0,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    pred = X_fit.skb.apply(
        model,
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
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
        print(
            f"Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
