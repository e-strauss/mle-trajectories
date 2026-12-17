import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler
from skrub import selectors as s


class GetXY(TransformerMixin, BaseEstimator):
    """Split an outer fold's training rows into booster fit and eval sets."""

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


class DummyVocabulary(TransformerMixin, BaseEstimator):
    """Learn pandas' drop-first dummy columns from the fold plus test rows."""

    def fit(self, X, y=None, *, test_values):
        extra = test_values.reindex(columns=X.columns)
        combined = pd.concat([X, extra], ignore_index=True)
        self.columns_ = pd.get_dummies(combined, drop_first=True).columns
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        # Do not drop the first observed level again on the validation rows.
        # Missing and unseen levels have no fitted dummy column and encode as zero.
        return pd.get_dummies(X, drop_first=False).reindex(
            columns=self.columns_, fill_value=0
        )


class NativeMatrixXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # xgb.train received ordinary DMatrix objects, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict used all retained trees, including those built after
        # the best iteration. XGBRegressor.predict would truncate by default.
        matrix = xgb.DMatrix(X, missing=self.missing, nthread=self.n_jobs)
        return self.get_booster().predict(matrix)


def average_predictions(catboost_pred, xgboost_pred, stacking_pred, mode):
    if mode == "fit":
        return None
    return (catboost_pred + xgboost_pred + stacking_pred) / 3.0


NON_NUMERIC = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
DUMMY_DTYPES = ["object", "string", "category"]

with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. test.csv contributes levels to the XGBoost codes and the
    #    stacking dummy columns the original scored. Test prediction and the
    #    submission file are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the shared 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit the three original ensemble members.
    #    CatBoost receives categorical strings in the original column order.
    cat_strings = X.skb.select(NON_NUMERIC).astype(str)
    X_cb = X.skb.drop(NON_NUMERIC).skb.concat([cat_strings], axis=1)
    X_cb = X_cb.reindex(columns=X.columns)
    cat_features = cat_strings.columns.tolist()

    # The original LabelEncoders used sorted string levels from the training
    # table union test.csv. Learn that mapping on the outer training rows plus
    # the test categories, and leave the scored holdout out. A holdout-only
    # string receives -1.
    shared_columns = test_data.columns.intersection(cat_strings.columns, sort=False)
    test_cat_values = test_data[shared_columns].astype(str)
    encoded = cat_strings.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_cat_values},
    )
    X_xgb = (
        X_cb.drop(columns=cat_strings.columns)
        .skb.concat([encoded], axis=1)
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # Match get_dummies' layout: untouched columns first, then dummy blocks.
    # Fit the drop-first vocabulary on the outer training rows plus test rows,
    # not on the scored holdout.
    stack_plain = X.select_dtypes(exclude=DUMMY_DTYPES)
    stack_cats = X.select_dtypes(include=DUMMY_DTYPES)
    test_dummy_values = test_data[stack_cats.columns]
    stack_dummies = stack_cats.skb.apply(
        DummyVocabulary(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_dummy_values},
    )
    X_ohe = stack_plain.skb.concat([stack_dummies], axis=1).to_numpy(dtype=np.float64)

    # Both boosters originally early-stopped on the scored holdout. Use an
    # inner 80/20 split of the outer training rows instead, so that the scored
    # rows cannot influence early stopping. The stacking model still fits on
    # the full outer training fold.
    cb_xy = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_xy = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_pred = cb_xy["X"].skb.apply(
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
            "cat_features": cat_features,
            "eval_set": (cb_xy["X_val"], cb_xy["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_pred = xgb_xy["X"].skb.apply(
        NativeMatrixXGBRegressor(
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

    base_models = [
        (
            "elastic",
            Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("pca", PCA(n_components=25, random_state=42)),
                    ("reg", ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=42)),
                ]
            ),
        ),
        (
            "kernel_ridge",
            Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("pca", PCA(n_components=20, random_state=42)),
                    ("reg", KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01)),
                ]
            ),
        ),
    ]
    stack_pred = X_ohe.skb.apply(
        StackingRegressor(
            estimators=base_models,
            final_estimator=ElasticNetCV(cv=5, random_state=42),
            cv=5,
            n_jobs=-1,
        ),
        y=y,
    )

    pred = cb_pred.skb.apply_func(
        average_predictions, xgb_pred, stack_pred, skrub.eval_mode()
    )

    # 4. Score the averaged predictions with R² on the original holdout rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
