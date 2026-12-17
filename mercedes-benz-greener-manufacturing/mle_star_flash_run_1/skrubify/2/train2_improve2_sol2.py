# Faithfulness corrections: preserve source missing-value semantics and
# external test references; keep permitted preprocessing/early-stopping leak fixes.
import numpy as np
import pandas as pd
import skrub
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import KBinsDiscretizer, PowerTransformer
from skrub import selectors as s


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Reproduce the source's Series or list-union LabelEncoder call per column."""

    def __init__(self, unknown_value=-1):
        self.unknown_value = unknown_value

    def fit(self, X, y=None, *, reference=None):
        self.vocabularies_ = {}
        for col in X.columns:
            if reference is not None and col in reference.columns:
                # Match the source call literally. LabelEncoder coerces this
                # mixed string/NaN list to Unicode; do not replace it by concat.
                values = list(set(X[col]).union(set(reference[col])))
            else:
                # The source's no-reference fit_transform receives a Series;
                # under pandas 3 an observed missing label stays distinct/last.
                values = X[col]
            self.vocabularies_[col] = LabelEncoder().fit(values).classes_
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        output = {}
        for col in X.columns:
            classes = self.vocabularies_[col]
            # LabelEncoder.transform casts to its fitted classes dtype too.
            values = np.asarray(X[col], dtype=classes.dtype)
            codes = pd.Index(classes).get_indexer(values)
            if self.unknown_value != -1:
                codes = np.where(codes == -1, self.unknown_value, codes)
            output[col] = codes
        return pd.DataFrame(output, index=X.index)



class MedianFill(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.medians_ = X.median(numeric_only=True).fillna(0)
        return self

    def transform(self, X):
        return X.fillna(self.medians_)


class PowerOrLogFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.power_ = None
        if X.shape[1] == 0:
            return X.copy()

        try:
            power = PowerTransformer(method="yeo-johnson", standardize=True)
            values = power.fit_transform(X)
        except Exception:
            # One failure switches the whole numeric block to the log fallback.
            self.shifts_ = (-X.min() + 1e-5).clip(lower=0.0).fillna(0.0)
            return self.transform(X)

        self.power_ = power
        return pd.DataFrame(values, index=X.index, columns=X.columns).add_suffix(
            "_yj"
        )

    def transform(self, X):
        if X.shape[1] == 0:
            return X.copy()
        if self.power_ is None:
            return np.log1p(X + self.shifts_).add_suffix("_log1p")
        values = self.power_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=X.columns).add_suffix(
            "_yj"
        )


class PercentileRankFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.sorted_values_ = np.sort(X.to_numpy(), axis=0)
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return X.rank(pct=True).add_suffix("_pct_rank")

    def transform(self, X):
        # Preserve the original unseen-row mapping (left insertion rank), not
        # the average rank used for ties among the training rows.
        return pd.DataFrame(
            {
                f"{col}_pct_rank": np.searchsorted(
                    self.sorted_values_[:, i], X[col].to_numpy(), side="left"
                )
                / float(self.sorted_values_.shape[0])
                for i, col in enumerate(X.columns)
            },
            index=X.index,
        )


class QuantileBinFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, n_bins):
        self.discretizer_ = None
        if X.shape[1]:
            try:
                self.discretizer_ = KBinsDiscretizer(
                    n_bins=int(n_bins),
                    encode="ordinal",
                    strategy="quantile",
                    random_state=42,
                ).fit(X)
            except Exception:
                # The original omits the entire bin block if fitting fails.
                pass
        return self

    def fit_transform(self, X, y=None, *, n_bins):
        self.fit(X, y, n_bins=n_bins)
        try:
            return self.transform(X)
        except Exception:
            self.discretizer_ = None
            return X.iloc[:, :0].copy()

    def transform(self, X):
        if self.discretizer_ is None:
            return X.iloc[:, :0].copy()
        values = self.discretizer_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=X.columns).add_suffix(
            "_qbin"
        )


class PairwiseNumericFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # The names and order depend on the first five discovered numeric columns.
        top_cols = X.columns[:5]
        features = {}
        for i, col1 in enumerate(top_cols):
            for col2 in top_cols[i + 1 :]:
                features[f"{col1}_sub_{col2}"] = X[col1] - X[col2]
                features[f"{col1}_ratio_{col2}"] = X[col1] / (X[col2].abs() + 1e-6)
        return pd.DataFrame(features, index=X.index)


class EngineeredVarianceFilter(TransformerMixin, BaseEstimator):
    def __init__(self, threshold=1e-4):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.selected_columns_ = X.columns
        if X.shape[1]:
            selector = VarianceThreshold(threshold=self.threshold).fit(X)
            self.selected_columns_ = X.columns[selector.get_support()]
        return self

    def transform(self, X):
        return X.loc[:, self.selected_columns_]




class GetXY(TransformerMixin, BaseEstimator):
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


class AllRoundsXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # Preserve source xgb.train DMatrix construction for hist training.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X, **kwargs):
        # Native Booster.predict used every retained tree. The sklearn API
        # otherwise defaults to best_iteration after early stopping.
        kwargs.setdefault(
            "iteration_range", (0, self.get_booster().num_boosted_rounds())
        )
        return super().predict(X, **kwargs)


def is_numeric_column(column):
    return pd.api.types.is_numeric_dtype(column.dtype)


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. The optional test-file guard,
    #    test predictions, and submission output are not needed for scoring.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original 80/20
    #    hold-out for both model branches.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — all learned feature statistics now use only the
    #    outer fold's training rows, rather than the full table.
    numeric = s.filter(is_numeric_column)
    raw_num = X.skb.select(numeric)
    raw_cat = X.skb.select(~numeric)
    num = raw_num.skb.apply(MedianFill(), no_wrap=True)

    power = num.skb.apply(PowerOrLogFeatures(), no_wrap=True)
    ranks = num.skb.apply(PercentileRankFeatures(), no_wrap=True)

    # Keep the original bin-count rule based on the number of loaded rows.
    # Only this sizing rule uses the full row count; bin edges are fit per fold.
    n_bins = (data.shape[0] // 100).skb.apply_func(np.clip, 3, 8)
    bins = num.skb.apply(
        QuantileBinFeatures(),
        no_wrap=True,
        fit_transform_kwargs={"n_bins": n_bins},
    )
    pairs = num.skb.apply(PairwiseNumericFeatures(), no_wrap=True)

    concat_columns = skrub.deferred(pd.concat)
    engineered = concat_columns([power, ranks, bins, pairs], axis=1)
    engineered = engineered.replace([np.inf, -np.inf], np.nan).fillna(0)
    engineered = engineered.skb.apply(
        EngineeredVarianceFilter(threshold=1e-4), no_wrap=True
    )

    # Preserve raw columns in their original order ahead of the engineered block.
    # Preserve source categorical missing values without a new imputation.
    cat_strings = raw_cat.astype(str)
    cb_raw = concat_columns([raw_num, cat_strings], axis=1).reindex(
        columns=X.columns
    )
    X_cb = concat_columns([cb_raw, engineered], axis=1)

    # Exclude scored rows while retaining the source external test vocabulary.
    shared_columns = cat_strings.columns.intersection(test_data.columns, sort=False)
    test_categories = test_data[shared_columns].astype(str)
    cat_codes = cat_strings.skb.apply(
        FoldLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"reference": test_categories},
    )
    xgb_raw = concat_columns([raw_num, cat_codes], axis=1).reindex(
        columns=X.columns
    )
    X_xgb = (
        concat_columns([xgb_raw, engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the same rows it scored. Instead, both
    # boosters use the same inner 80/20 split of the outer training rows, so
    # neither booster sees the scored hold-out during fitting.
    cb_parts = X_cb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_parts = X_xgb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )

    cb_model = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=5.0,
        subsample=0.8,
        random_seed=42,
        eval_metric="RMSE",
        verbose=False,
    )
    pred_cb = cb_parts["X"].skb.apply(
        cb_model,
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": raw_cat.columns.to_list(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_model = AllRoundsXGBRegressor(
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
    )
    xgb_fit_y = xgb_parts.get("y", y)
    pred_xgb = xgb_parts["X"].skb.apply(
        xgb_model,
        y=xgb_fit_y,
        fit_kwargs={
            "eval_set": [
                (xgb_parts["X"], xgb_fit_y),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = pred_cb.skb.apply_func(blend_predictions, pred_xgb, skrub.eval_mode())

    # 4. Score the original 50/50 ensemble with R² on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
