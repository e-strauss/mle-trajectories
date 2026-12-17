import itertools

import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.frequencies_ = X.apply(pd.Series.value_counts, normalize=True)
        return self

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(
            lambda col: col.map(self.frequencies_[col.name]).fillna(0)
        ).add_suffix("_freq")


class CategoricalInteractions(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Both the inputs and the names of the new columns depend on the schema.
        return pd.DataFrame(
            {
                f"{left}_x_{right}": X[left] + "_" + X[right]
                for left, right in itertools.combinations(X.columns[:5], 2)
            },
            index=X.index,
        )


class GroupStatistics(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.statistics_ = None
        if X.shape[1] == 2:
            key, value = X.columns
            self.statistics_ = X.groupby(key)[value].agg(["mean", "std"])
        return self

    def transform(self, X):
        if self.statistics_ is None:
            return pd.DataFrame(np.nan, index=X.index, columns=["mean", "std"])
        # The groupby index is unique. Reindexing does a left lookup without
        # adding or reordering rows, including when a group was unseen in fit.
        keys = pd.Index(X.iloc[:, 0])
        return self.statistics_.reindex(keys).set_axis(X.index, axis=0)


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

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class AllTreesXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # Use DMatrix for training and evaluation, as in the original xgb.train
        # call, rather than the sklearn interface's histogram matrix default.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict(DMatrix) uses all retained trees, including those
        # after best_iteration. XGBRegressor.predict would use the best prefix.
        return self.get_booster().predict(xgb.DMatrix(X))


concat = skrub.deferred(pd.concat)


def group_features(
    categorical, numeric, cat_names, num_names, empty, missing, cat_slot, num_slot
):
    """Build recorded nodes for one of the original's possible group pairs."""
    category = categorical.iloc[:, cat_slot : cat_slot + 1]
    number = numeric.iloc[:, num_slot : num_slot + 1]
    pair = concat([category, number], axis=1)
    stats = pair.skb.apply(GroupStatistics(), no_wrap=True)

    # A missing slot produces no columns. The fallback keeps the intermediate
    # arithmetic valid even when the input has fewer than three cats or six nums.
    value = concat([number, missing], axis=1).iloc[:, 0]
    mean = stats["mean"]
    base_name = num_names[num_slot] + "_grp_" + cat_names[cat_slot]
    diff_name = num_names[num_slot] + "_diff_grp_" + cat_names[cat_slot]
    ratio_name = num_names[num_slot] + "_ratio_grp_" + cat_names[cat_slot]
    block = empty.assign(
        mean=mean,
        std=stats["std"].fillna(0),
        diff=value - mean,
        ratio=value / (mean.abs() + 1e-6),
    ).set_axis(
        [base_name + "_mean", base_name + "_std", diff_name, ratio_name],
        axis=1,
    )
    present = (categorical.shape[1] > cat_slot) & (numeric.shape[1] > num_slot)
    return block.loc[:, present.skb.apply_func(np.repeat, 4)]


def average_predictions(cb, xgb_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * cb + 0.5 * xgb_pred


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. test.csv contributes category and interaction strings to the
    #    XGBoost vocabulary. Test prediction and the submission file are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data. The original split both feature tables with the same seed
    #    and row order; this single hold-out selects those exact rows for both.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the two members of the original ensemble.
    #    Apply the original dtype predicate to the schema, not to the rows.
    is_numeric = X.dtypes.map(pd.api.types.is_numeric_dtype)
    numeric = X[is_numeric[is_numeric].index]
    categorical = X[is_numeric[~is_numeric].index]
    empty = X.iloc[:, :0]
    missing = empty.assign(missing=np.nan)

    summaries = empty.assign(
        row_null_count=numeric.isna().sum(axis=1),
        row_num_mean=numeric.mean(axis=1),
        row_num_std=numeric.std(axis=1).fillna(0),
        row_num_l2=((numeric.fillna(0) ** 2).sum(axis=1)).skb.apply_func(np.sqrt),
    )
    summaries = summaries.loc[
        :, (numeric.shape[1] > 0).skb.apply_func(np.repeat, 4)
    ]

    # Preserve missing values through the source pandas string cast. Frequency
    # maps and group statistics were fit on training only, so they stay on the
    # outer training rows and do not see test.csv. The scored hold-out stays
    # out of both.
    cat_strings = categorical.astype(str)
    frequencies = cat_strings.skb.apply(FrequencyEncoder(), no_wrap=True)
    interactions = cat_strings.skb.apply(CategoricalInteractions(), no_wrap=True)

    cat_names = categorical.columns.to_series().reset_index(drop=True).reindex(
        range(3), fill_value=""
    )
    num_names = numeric.columns.to_series().reset_index(drop=True).reindex(
        range(6), fill_value=""
    )

    def group_at(cat_slot, num_slot):
        return group_features(
            categorical, numeric, cat_names, num_names, empty, missing,
            cat_slot, num_slot,
        )

    # Keep the original category-major order and expose each pair's learned
    # statistics as a separate node. Nonexistent positional slots emit nothing.
    features = concat(
        [
            X, summaries, frequencies, interactions,
            group_at(0, 0), group_at(0, 1), group_at(0, 2),
            group_at(0, 3), group_at(0, 4), group_at(0, 5),
            group_at(1, 0), group_at(1, 1), group_at(1, 2),
            group_at(1, 3), group_at(1, 4), group_at(1, 5),
            group_at(2, 0), group_at(2, 1), group_at(2, 2),
            group_at(2, 3), group_at(2, 4), group_at(2, 5),
        ],
        axis=1,
    )
    string_features = concat([cat_strings, interactions], axis=1)
    cat_columns = string_features.columns
    other_features = features.drop(columns=cat_columns)

    X_cb = concat([other_features, string_features], axis=1).reindex(
        columns=features.columns
    )

    # LabelEncoder saw the original categoricals and the pairwise interactions
    # on the training table union test.csv. Fit that vocabulary on the outer
    # training rows plus the same test strings, not on the scored hold-out.
    shared_columns = test_data.columns.intersection(cat_strings.columns, sort=False)
    test_cats = (
        test_data[shared_columns]
        .reindex(columns=cat_strings.columns)
        .astype(str)
    )
    test_interactions = test_cats.skb.apply(CategoricalInteractions(), no_wrap=True)
    test_label_values = concat([test_cats, test_interactions], axis=1)
    label_codes = string_features.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_label_values},
    )
    X_xgb = (
        concat([other_features, label_codes], axis=1)
        .reindex(columns=features.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the very rows it scored. Both models now
    # early-stop on the same inner 20% of the outer training rows, so the outer
    # hold-out remains untouched.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    X_cb_fit, y_cb_fit = cb_parts["X"], cb_parts.get("y", y)
    X_xgb_fit, y_xgb_fit = xgb_parts["X"], xgb_parts.get("y", y)

    cb_pred = X_cb_fit.skb.apply(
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
        y=y_cb_fit,
        fit_kwargs={
            "cat_features": cat_columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_xgb_fit.skb.apply(
        AllTreesXGBRegressor(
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
        y=y_xgb_fit,
        fit_kwargs={
            "eval_set": [
                (X_xgb_fit, y_xgb_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(average_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the 50/50 ensemble once, using R² on the original hold-out rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
