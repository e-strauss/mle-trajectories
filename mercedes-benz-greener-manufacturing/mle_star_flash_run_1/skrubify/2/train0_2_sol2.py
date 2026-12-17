import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder branches; learn from fold plus test only."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # A Python list makes sklearn coerce missing values to the
                # string "nan". The source's test-present branch does this too.
                encoder.fit(list(set(X[col]).union(set(test_values[col]))))
            else:
                # Fitting the Series keeps genuine missing values distinct
                # from a literal "nan", with the missing label sorted last.
                encoder.fit(X[col])
            self.encoders_[col] = encoder
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        encoded = pd.DataFrame(index=X.index, columns=X.columns)
        for col, encoder in self.encoders_.items():
            # Preserve the source Unicode coercion without truncating unseen
            # fold-only strings to the fitted vocabulary's fixed character width.
            dtype = str if encoder.classes_.dtype.kind == "U" else encoder.classes_.dtype
            values = np.asarray(X[col], dtype=dtype)
            ranks = pd.Series(np.arange(len(encoder.classes_)), index=encoder.classes_)
            encoded[col] = (
                pd.Series(values, index=X.index).map(ranks).fillna(-1).astype(np.int64)
            )
        return encoded


class GetXY(TransformerMixin, BaseEstimator):
    """Split only the outer fold's training rows for early stopping."""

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


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # The original used DMatrix for both training and evaluation.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict uses all retained trees, including the rounds
        # after best_iteration. The default sklearn predict would truncate them.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(cb, xgb_pred, lgb_pred, mode):
    if mode == "fit":
        return None
    return cb * (1 / 3) + xgb_pred * (1 / 3) + lgb_pred * (1 / 3)


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. test.csv contributes category levels to the encoded matrix
    #    the original scored. Test prediction and the submission file are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features. Both original train_test_split calls
    #    selected the same rows; this single ShuffleSplit reproduces them.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Prepare the three model inputs and record the early-stopped ensemble.
    concat = skrub.deferred(pd.concat)
    numeric = X.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
    categorical = X.drop(columns=numeric.columns)
    strings = categorical.astype(str)
    X_cb = concat([numeric, strings], axis=1)[X.columns]

    # Fit the original sorted category codes on the outer training rows plus
    # the test categories. The scored holdout stays out of that vocabulary;
    # a string found only there gets -1.
    shared_columns = test_data.columns.intersection(strings.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    codes = strings.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    X_encoded = (
        concat([numeric, codes], axis=1)[X.columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    binary_encoded = X_encoded[numeric.columns].astype(np.float64)
    pca = binary_encoded.skb.apply(
        PCA(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    )
    ica = binary_encoded.skb.apply(
        FastICA(n_components=10, random_state=42, max_iter=1000).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    )
    tsvd = binary_encoded.skb.apply(
        TruncatedSVD(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    )
    X_lgb = concat([X_encoded.astype(np.float64), pca, ica, tsvd], axis=1)

    # The original used the scored hold-out for early stopping. Keep that
    # hold-out for scoring only, and take a shared 20% stopping split from the
    # outer training rows (identical row order and seed in all three branches).
    cb_xy = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_xy = X_encoded.skb.apply(GetXY(), y=y, no_wrap=True)
    lgb_xy = X_lgb.skb.apply(GetXY(), y=y, no_wrap=True)

    pred_cb = cb_xy["X"].skb.apply(
        CatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_xy.get("y", y),
        fit_kwargs={
            "cat_features": categorical.columns.to_list(),
            "eval_set": (cb_xy["X_val"], cb_xy["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    pred_xgb = xgb_xy["X"].skb.apply(
        NativePredictionXGBRegressor(
            n_estimators=1500,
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
            early_stopping_rounds=50,
        ),
        y=xgb_xy.get("y", y),
        fit_kwargs={
            "eval_set": [
                (xgb_xy["X"], xgb_xy["y"]),
                (xgb_xy["X_val"], xgb_xy["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred_lgb = lgb_xy["X"].skb.apply(
        lgb.LGBMRegressor(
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
        ),
        y=lgb_xy.get("y", y),
        fit_kwargs={
            "eval_set": [(lgb_xy["X_val"], lgb_xy["y_val"])],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
        },
    )

    pred = pred_cb.skb.apply_func(
        blend_predictions, pred_xgb, pred_lgb, skrub.eval_mode()
    )

    # 4. Score the single blended prediction on the original hold-out using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
