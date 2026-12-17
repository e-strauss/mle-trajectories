import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from skrub import selectors as s


def _union_frames(keys, values, test_keys, test_values):
    """Stack fold rows over test rows, aligned by index within each table."""
    values = values.reindex(index=keys.index)
    test_keys = test_keys.reindex(columns=keys.columns)
    test_values = test_values.reindex(columns=values.columns, index=test_keys.index)
    return (
        pd.concat([keys, test_keys], ignore_index=True),
        pd.concat([values, test_values], ignore_index=True),
    )


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Normalized category counts from the fold union test.csv."""

    def fit(self, X, y=None, *, test_values):
        extra = test_values.reindex(columns=X.columns)
        combined = pd.concat([X, extra], ignore_index=True)
        self.frequencies_ = {
            col: combined[col].value_counts(normalize=True) for col in X.columns
        }
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        columns = {
            f"{col}_freq": X[col].map(freq).fillna(0).astype(np.float32)
            for col, freq in self.frequencies_.items()
        }
        return pd.DataFrame(columns, index=X.index)


class GroupCategorySelector(TransformerMixin, BaseEstimator):
    """Freeze the first four raw categories with <100 fold-plus-test levels."""

    def fit(self, X, y=None, *, test_values):
        extra = test_values.reindex(columns=X.columns)
        cardinalities = pd.concat([X, extra], ignore_index=True).nunique()
        self.columns_ = cardinalities[cardinalities < 100].index[:4].tolist()
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        return X.loc[:, self.columns_]


class _GroupStatistic(TransformerMixin, BaseEstimator):
    """One per-category statistic from the fold union test.csv."""

    def fit(self, X, y=None, *, numbers, test_categories, test_numbers):
        self.statistics_ = {}
        self.pairs_ = []
        if X.shape[1] == 0 or numbers.shape[1] == 0:
            return self
        cats, nums = _union_frames(X, numbers, test_categories, test_numbers)
        for col in X.columns:
            grouped = nums.groupby(cats[col])
            statistics = getattr(grouped, self.statistic)()
            if self.statistic == "std":
                statistics = statistics.fillna(0)
            for num in numbers.columns:
                self.statistics_[(col, num)] = statistics[num]
                self.pairs_.append((col, num))
        return self

    def fit_transform(self, X, y=None, *, numbers, test_categories, test_numbers):
        return self.fit(
            X,
            y,
            numbers=numbers,
            test_categories=test_categories,
            test_numbers=test_numbers,
        ).transform(X)

    def transform(self, X):
        columns = {}
        for col, num in self.pairs_:
            columns[f"grp_{col}_{num}_{self.statistic}"] = (
                X[col].map(self.statistics_[(col, num)]).fillna(0).astype(np.float32)
            )
        return pd.DataFrame(columns, index=X.index)


class GroupMean(_GroupStatistic):
    statistic = "mean"


class GroupStd(_GroupStatistic):
    statistic = "std"


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder casts, learning only fold-plus-test labels."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # The source fits a Python union list when test has this column.
                # LabelEncoder then casts that list (including NA) to its inferred
                # dtype; a no-test column instead keeps the pandas Series dtype.
                values = list(set(X[col]).union(set(test_values[col])))
            else:
                values = X[col]
            self.encoders_[col] = encoder.fit(values)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        columns = {}
        for col, encoder in self.encoders_.items():
            # Match the source missing-value cast without truncating unseen
            # holdout strings to the fitted Unicode width (e.g. "ax" to "a").
            dtype = (
                str if encoder.classes_.dtype.kind == "U" else encoder.classes_.dtype
            )
            values = pd.Series(np.asarray(X[col], dtype=dtype), index=X.index)
            ranks = pd.Series(
                np.arange(len(encoder.classes_)), index=encoder.classes_
            )
            # Excluding the scored fold can leave previously unseen labels.
            columns[col] = values.map(ranks).fillna(-1).astype(np.int64)
        return pd.DataFrame(columns, index=X.index, columns=X.columns)


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class DMatrixXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # Preserve the native script's DMatrix rather than using QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict uses all retained rounds, including any rounds
        # after the best iteration. XGBRegressor.predict would stop at the best.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. test.csv contributes to frequency maps, group mean/std, and
    #    the XGBoost vocabulary. Test prediction and the submission are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features. Frequency maps, group mean/std, and label codes are
    #    fit on the outer training rows union test.csv. The scored hold-out is
    #    not part of that fit. Row-wise numeric summaries stay row-local.
    numeric = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    raw_cats = X.skb.select(~numeric)
    numbers = X.skb.select(numeric).apply(pd.to_numeric, errors="coerce")
    # Preserve the source pandas string cast and its missing-value behavior.
    cats = raw_cats.astype(str)
    test_cats = test_data[cats.columns].astype(str)
    test_numbers = test_data[numbers.columns].apply(pd.to_numeric, errors="coerce")

    frequency = cats.skb.apply(
        FrequencyEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_cats},
    )

    row_stats = numbers.iloc[:, :0].assign(
        row_mean=numbers.mean(axis=1).astype(np.float32),
        row_std=numbers.std(axis=1).fillna(0).astype(np.float32),
        row_sum=numbers.sum(axis=1).astype(np.float32),
        row_min=numbers.min(axis=1).astype(np.float32),
        row_max=numbers.max(axis=1).astype(np.float32),
        row_nonzero_count=(numbers != 0).sum(axis=1).astype(np.float32),
        row_null_count=numbers.isna().sum(axis=1).astype(np.float32),
    )
    row_stats = row_stats.iloc[:, : (7 * (numbers.shape[1] > 1))]

    # Keep the original raw <100-level predicate and test contribution, while
    # excluding the scored hold-out and freezing the selected columns at fit.
    key_cats = raw_cats.skb.apply(
        GroupCategorySelector(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_data[raw_cats.columns]},
    ).astype(str)
    key_numbers = numbers.iloc[:, :4]
    group_means = key_cats.skb.apply(
        GroupMean(),
        no_wrap=True,
        fit_transform_kwargs={
            "numbers": key_numbers,
            "test_categories": test_cats[key_cats.columns],
            "test_numbers": test_numbers[key_numbers.columns],
        },
    )
    group_stds = key_cats.skb.apply(
        GroupStd(),
        no_wrap=True,
        fit_transform_kwargs={
            "numbers": key_numbers,
            "test_categories": test_cats[key_cats.columns],
            "test_numbers": test_numbers[key_numbers.columns],
        },
    )
    # Keep mean, std adjacent for every category/number pair, as in the source.
    # The tuple node preserves NumPy's grouped argument on both engines.
    group_column_pairs = skrub.deferred(tuple)(
        [group_means.columns, group_stds.columns]
    )
    group_order = group_column_pairs.skb.apply_func(np.column_stack).ravel()
    group_features = group_means.skb.concat([group_stds], axis=1).reindex(
        columns=group_order
    )
    engineered = frequency.skb.concat([row_stats, group_features], axis=1)

    raw_numeric = X.drop(columns=raw_cats.columns)
    cb_base = raw_numeric.skb.concat([cats], axis=1).reindex(columns=X.columns)
    X_cb = cb_base.skb.concat([engineered], axis=1)

    # Preserve per-column LabelEncoder ranks and casts. A hold-out-only string,
    # absent from the fold and test.csv, gets -1.
    encoded = cats.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_cats},
    )
    xgb_base = raw_numeric.skb.concat([encoded], axis=1).reindex(columns=X.columns)
    X_xgb = (
        xgb_base.skb.concat([engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored hold-out. Keep that hold-out
    # untouched and use the same inner 80/20 split for both models, drawn only
    # from the outer training rows.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    cb_fit, cb_y_fit = cb_parts["X"], cb_parts.get("y", y)
    xgb_fit, xgb_y_fit = xgb_parts["X"], xgb_parts.get("y", y)

    cb_pred = cb_fit.skb.apply(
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
        y=cb_y_fit,
        fit_kwargs={
            "cat_features": raw_cats.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = xgb_fit.skb.apply(
        DMatrixXGBRegressor(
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
        y=xgb_y_fit,
        fit_kwargs={
            "eval_set": [
                (xgb_fit, xgb_y_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the equal-weight ensemble by R² on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
