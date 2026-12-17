from itertools import combinations

import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from skrub import selectors as s


class CategoryStatistic(TransformerMixin, BaseEstimator):
    def __init__(self, normalize=False):
        self.normalize = normalize

    def fit(self, X, y=None, *, test_values):
        combined = pd.concat(
            [X, test_values.reindex(columns=X.columns)], ignore_index=True
        )
        self.lookups_ = {
            col: combined[col].value_counts(normalize=self.normalize)
            for col in X.columns
        }
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        return pd.DataFrame(
            {
                col: X[col].map(lookup).astype(np.float32)
                for col, lookup in self.lookups_.items()
            },
            index=X.index,
            columns=X.columns,
        )


class PairKeys(TransformerMixin, BaseEstimator):
    """Build the original named interactions from the first six categoricals."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"inter_{a}_{b}_freq": X[a] + "___" + X[b]
                for a, b in combinations(X.columns[:6], 2)
            },
            index=X.index,
        )


class GroupCategorySelector(TransformerMixin, BaseEstimator):
    """Freeze first-four nonconstant RAW categories on fold union test.csv."""

    def fit(self, X, y=None, *, test_values):
        combined = pd.concat(
            [X, test_values.reindex(columns=X.columns)], ignore_index=True
        )
        cardinalities = combined.nunique()
        self.columns_ = cardinalities[cardinalities > 1].index[:4].tolist()
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        return X[self.columns_]


class GroupStatistic(TransformerMixin, BaseEstimator):
    """Estimate one group statistic from the fold's training rows only."""

    def __init__(self, statistic):
        self.statistic = statistic

    def fit(self, X, y=None, *, numbers):
        self.lookups_ = {}
        numbers = numbers.reindex(index=X.index)
        for cat in X.columns:
            stats = numbers.groupby(X[cat].astype(str)).agg(self.statistic)
            for num in numbers.columns:
                self.lookups_[cat, num] = stats[num]
        self.columns_ = pd.MultiIndex.from_tuples(
            list(self.lookups_), names=["cat", "num"]
        )
        return self

    def fit_transform(self, X, y=None, *, numbers):
        return self.fit(X, y, numbers=numbers).transform(X)

    def transform(self, X):
        values = {
            (cat, num): X[cat].astype(str).map(lookup)
            for (cat, num), lookup in self.lookups_.items()
        }
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class LatentSVD(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        width = X.shape[1]
        self.n_components_ = min(5, max(2, width - 1)) if width > 1 else 1
        self.columns_ = [f"latent_svd_{i}" for i in range(self.n_components_)]
        # The source always fits SVD, including width one (which sklearn rejects).
        self.svd_ = TruncatedSVD(
            n_components=self.n_components_, random_state=42
        )
        return pd.DataFrame(
            self.svd_.fit_transform(X.to_numpy()),
            index=X.index,
            columns=self.columns_,
        )

    def transform(self, X):
        values = self.svd_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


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


class AllRoundsXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # The original trained on DMatrix, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict used all fitted trees, including the rounds
        # after best_iteration. XGBRegressor.predict would stop at best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


def all_columns(frame):
    return frame.columns.tolist()


def on_nonempty_block(transformer):
    # A single-estimator ColumnTransformer skips zero-column blocks and
    # returns a pandas frame with the same row index.
    return ColumnTransformer(
        [("transform", transformer, all_columns)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


concat = skrub.deferred(pd.concat)
multi_index_from_product = skrub.deferred(pd.MultiIndex.from_product)

with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Test rows supply the source category reference, while test
    #    predictions and submission writing are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the exact outer holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the two original ensemble members.
    #    Keep test contributions to categorical references and group selection.
    #    Group values, imputation, scaling, OHE and SVD use outer training only;
    #    the scored rows are excluded from every learned reference.
    numeric_selector = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    numeric = X.skb.select(numeric_selector)
    raw_categorical = X.skb.select(~numeric_selector)
    categorical = raw_categorical.astype(str)
    test_raw_categories = test_data.reindex(columns=raw_categorical.columns)
    test_categories = test_raw_categories.astype(str)

    freq = categorical.skb.apply(
        CategoryStatistic(normalize=True), no_wrap=True,
        fit_transform_kwargs={"test_values": test_categories},
    )
    count = categorical.skb.apply(
        CategoryStatistic(), no_wrap=True,
        fit_transform_kwargs={"test_values": test_categories},
    )
    cat_stat_order = multi_index_from_product([categorical.columns, ["freq", "count"]])
    cat_stats = (
        concat([freq, count], axis=1, keys=["freq", "count"])
        .swaplevel(0, 1, axis=1)
        .reindex(columns=cat_stat_order)
    )
    cat_stats = cat_stats.set_axis(
        cat_stat_order.get_level_values(0) + "_" + cat_stat_order.get_level_values(1),
        axis=1,
    )

    pair_keys = categorical.skb.apply(PairKeys(), no_wrap=True)
    test_pair_keys = test_categories.skb.apply(PairKeys(), no_wrap=True)
    pair_freq = pair_keys.skb.apply(
        CategoryStatistic(normalize=True), no_wrap=True,
        fit_transform_kwargs={"test_values": test_pair_keys},
    )

    # Select on raw union cardinality; estimate values from fold training only.
    group_categories = raw_categorical.skb.apply(
        GroupCategorySelector(), no_wrap=True,
        fit_transform_kwargs={"test_values": test_raw_categories},
    )
    group_numbers = numeric.iloc[:, :8]
    group_mean = group_categories.skb.apply(
        GroupStatistic("mean"), no_wrap=True,
        fit_transform_kwargs={"numbers": group_numbers},
    ).astype(np.float32)
    group_std = (
        group_categories.skb.apply(
            GroupStatistic("std"), no_wrap=True,
            fit_transform_kwargs={"numbers": group_numbers},
        )
        .fillna(0.0)
        .astype(np.float32)
    )
    # Give each learned pair an ordinary column name before row-wise math.
    group_pairs = group_mean.columns
    group_names = (
        "grp_" + group_pairs.get_level_values("cat")
        + "_" + group_pairs.get_level_values("num")
    )
    group_means = group_mean.set_axis(group_names, axis=1)
    group_stds = group_std.set_axis(group_names, axis=1)

    # Repeat each original numeric column for the categories that use it.
    # Use an array while repeating, so no frame has duplicate column names.
    group_numeric = numeric[
        group_pairs.get_level_values("num").unique()
    ].astype(np.float32)
    group_numeric_positions = group_numeric.columns.get_indexer(
        group_pairs.get_level_values("num")
    )
    group_original_values = group_numeric.to_numpy().skb.apply_func(
        np.take, group_numeric_positions, axis=1
    )
    group_original = skrub.deferred(pd.DataFrame)(
        group_original_values, index=X.index, columns=group_names
    )
    group_diffs = group_original - group_means
    group_ratios = group_original / (group_means.abs() + 1e-5)

    mean_features = group_means.add_suffix("_mean")
    std_features = group_stds.add_suffix("_std")
    diff_features = group_diffs.add_suffix("_diff")
    ratio_features = group_ratios.add_suffix("_ratio")
    # Keep mean, std, diff, ratio adjacent for every pair, as in the source.
    # The tuple node preserves NumPy's grouped argument on both engines.
    group_column_blocks = skrub.deferred(tuple)([
        mean_features.columns, std_features.columns,
        diff_features.columns, ratio_features.columns,
    ])
    group_order = group_column_blocks.skb.apply_func(np.column_stack).ravel()
    group_features = concat(
        [mean_features, std_features, diff_features, ratio_features], axis=1
    ).reindex(columns=group_order)

    numeric_clean = numeric.skb.apply(
        on_nonempty_block(SimpleImputer(strategy="median", keep_empty_features=True)),
        no_wrap=True,
    ).fillna(0)
    numeric_scaled = numeric_clean.skb.apply(
        on_nonempty_block(MinMaxScaler(feature_range=(0, 1))),
        no_wrap=True,
    )
    categorical_onehot = categorical.skb.apply(
        on_nonempty_block(OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        no_wrap=True,
    )
    latent_input = concat([numeric_scaled, categorical_onehot], axis=1)
    latent = latent_input.skb.apply(LatentSVD(), no_wrap=True)

    engineered = concat([cat_stats, pair_freq, group_features, latent], axis=1)
    cb_base = concat([numeric, categorical], axis=1).reindex(columns=X.columns)
    X_cb = concat([cb_base, engineered], axis=1)

    # Keep the source LabelEncoder casts and test vocabulary, excluding the
    # scored holdout. Labels absent from both fit references receive -1.
    shared_columns = test_data.columns.intersection(categorical.columns, sort=False)
    test_label_values = test_data[shared_columns].astype(str)
    categorical_codes = categorical.skb.apply(
        FoldLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"test_values": test_label_values},
    )
    xgb_base = concat([numeric, categorical_codes], axis=1).reindex(columns=X.columns)
    X_xgb = (
        concat([xgb_base, engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored holdout. Use the same 20% split
    # fraction and seed inside the outer training fold instead, with identical
    # inner row indices for both models. The outer holdout is used only to score.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_pred = cb_parts["X"].skb.apply(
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
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": categorical.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_fit = xgb_parts["X"]
    xgb_y_fit = xgb_parts.get("y", y)
    xgb_pred = xgb_fit.skb.apply(
        AllRoundsXGBRegressor(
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

    # 4. Score the single 50/50 ensemble with R² on the original holdout.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
