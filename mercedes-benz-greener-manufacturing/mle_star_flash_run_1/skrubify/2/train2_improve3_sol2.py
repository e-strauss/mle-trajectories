# Faithfulness corrections: preserve source missing-value semantics and
# external test references; keep permitted preprocessing/early-stopping leak fixes.
import itertools

import numpy as np
import pandas as pd
import skrub
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.model_selection import KFold, ShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from skrub import selectors as s


class UnionFrequencyEncoding(TransformerMixin, BaseEstimator):
    """One source frequency map per column, retaining an external reference."""

    def fit(self, X, y=None, *, reference=None):
        self.maps_ = {}
        for col in X.columns:
            values = X[col]
            if reference is not None and col in reference.columns:
                values = pd.concat([values, reference[col]], ignore_index=True)
            # value_counts normalizes over nonmissing rows, as in the source.
            self.maps_[col] = values.value_counts(normalize=True)
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        return pd.DataFrame(
            {col: X[col].map(self.maps_[col]).fillna(0) for col in X.columns},
            index=X.index,
        ).add_suffix("_freq")



class MissingIndicatorColumns(TransformerMixin, BaseEstimator):
    """Freeze source indicator eligibility from fold training OR test nulls."""

    def fit(self, X, y=None, *, reference):
        self.columns_ = X.columns[X.isna().any() | reference[X.columns].isna().any()]
        return self

    def fit_transform(self, X, y=None, *, reference):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        return X.loc[:, self.columns_]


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
        self.medians_ = X.median(numeric_only=True)
        return self

    def transform(self, X):
        return X.fillna(self.medians_).fillna(0)


class NumericInteractions(TransformerMixin, BaseEstimator):
    """Generate names and columns from the selected numeric feature names."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        columns = {}
        for left, right in itertools.combinations(X.columns, 2):
            a, b = X[left], X[right]
            columns[f"poly_prod_{left}_{right}"] = a * b
            columns[f"poly_diff_{left}_{right}"] = a - b
            columns[f"poly_ratio_{left}_{right}"] = a / (b.abs() + 1e-5)
        return pd.DataFrame(columns, index=X.index)


class CategoricalPairs(TransformerMixin, BaseEstimator):
    """Generate pair columns in combinations order from discovered names."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        columns = {
            f"{left}_x_{right}": X[left] + "_" + X[right]
            for left, right in itertools.combinations(X.columns, 2)
        }
        return pd.DataFrame(columns, index=X.index)


def long_categories(X):
    return (
        X.reset_index(drop=True)
        .rename_axis(index="row", columns="feature")
        .stack()
        .rename("value")
        .reset_index()
    )


def category_lookup(X, mapping, default, suffix):
    if X.shape[1] == 0:
        return X.copy()
    keys = pd.MultiIndex.from_frame(long_categories(X)[["feature", "value"]])
    values = mapping.reindex(keys).fillna(default).to_numpy().reshape(X.shape)
    return pd.DataFrame(values, index=X.index, columns=X.columns).add_suffix(suffix)




class OOFTargetEncoding(TransformerMixin, BaseEstimator):
    def __init__(self, smoothing_weight=10.0, n_splits=5, random_state=42):
        self.smoothing_weight = smoothing_weight
        self.n_splits = n_splits
        self.random_state = random_state

    def _learn_mapping(self, X, y):
        long = long_categories(X)
        long = long.assign(target=y[long["row"].to_numpy(dtype=np.intp)])
        stats = long.groupby(["feature", "value"], sort=False)["target"].agg(
            ["count", "mean"]
        )
        return (
            stats["count"] * stats["mean"] + self.smoothing_weight * self.global_mean_
        ) / (stats["count"] + self.smoothing_weight)

    def fit(self, X, y):
        target = np.asarray(y)
        self.global_mean_ = float(pd.Series(target).mean())
        self.mapping_ = self._learn_mapping(X, target) if X.shape[1] else None
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        if X.shape[1] == 0:
            return X.copy()

        target = np.asarray(y)
        oof = np.full(X.shape, self.global_mean_, dtype=float)
        folds = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        for train_idx, val_idx in folds.split(X, target):
            mapping = self._learn_mapping(X.iloc[train_idx], target[train_idx])
            oof[val_idx] = category_lookup(
                X.iloc[val_idx], mapping, self.global_mean_, "_te"
            ).to_numpy()
        return pd.DataFrame(oof, index=X.index, columns=X.columns).add_suffix("_te")

    def transform(self, X):
        return category_lookup(X, self.mapping_, self.global_mean_, "_te")


class LatentProjection(TransformerMixin, BaseEstimator):
    def __init__(self, kind, max_components):
        self.kind = kind
        self.max_components = max_components

    def _make_estimator(self, width):
        # The caps are literal; the original component-count rule depends
        # on the fitted one-hot width, which can differ between folds.
        n_components = min(self.max_components, max(2, width - 1)) if width > 1 else 1
        if self.kind == "svd":
            return TruncatedSVD(n_components=n_components, random_state=42)
        return NMF(
            n_components=n_components, init="nndsvda", max_iter=400, random_state=42
        )

    def _frame(self, X, values):
        names = [f"latent_{self.kind}_{i}" for i in range(values.shape[1])]
        return pd.DataFrame(values, index=X.index, columns=names)

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X.shape[1]).fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._make_estimator(X.shape[1])
        return self._frame(X, self.estimator_.fit_transform(X))

    def transform(self, X):
        return self._frame(X, self.estimator_.transform(X))


class ClusterDistances(TransformerMixin, BaseEstimator):
    def __init__(self, k):
        self.k = k

    def fit(self, X, y=None):
        # Preserve the original row-count cap and seed formula.
        k = min(self.k, len(X))
        self.estimator_ = MiniBatchKMeans(
            n_clusters=k,
            batch_size=1024,
            max_iter=100,
            random_state=42 + k,
            n_init="auto",
        ).fit(X)
        return self

    def transform(self, X):
        k = self.estimator_.n_clusters
        names = [f"dist_kmeans_k{k}_c{i}" for i in range(k)]
        return pd.DataFrame(self.estimator_.transform(X), index=X.index, columns=names)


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


class AllTreesXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # Preserve source xgb.train DMatrix construction for hist training.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # The original Booster.predict uses all built trees, unlike the
        # sklearn XGBoost interface's default after early stopping.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


def is_numeric(column):
    return pd.api.types.is_numeric_dtype(column.dtype)


concat = skrub.deferred(pd.concat)

with skrub.config_context(eager_data_ops=False):
    # 1. Load data. The test-file guard, test predictions, and submission are
    #    omitted. Retain the source test reference for encodings and indicator selection.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original scored 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record the feature blocks in their original order. Missing-indicator
    #    selection, median filling, vocabularies, and manifold fits now use only
    #    outer training rows plus the source test reference where applicable.
    numeric = s.filter(is_numeric)
    num = X.skb.select(numeric)
    cat = X.skb.select(~numeric).astype(str)
    empty = X.iloc[:, :0]
    has_num = num.shape[1] > 0
    has_cat = cat.shape[1] > 0

    row_stats = has_num.skb.if_else(
        empty.assign(
            row_null_count=num.isna().sum(axis=1),
            row_mean=num.mean(axis=1),
            row_std=num.std(axis=1).fillna(0),
            row_min=num.min(axis=1),
            row_max=num.max(axis=1),
            row_skew=num.skew(axis=1).fillna(0),
        ),
        empty,
    )
    indicator_columns = num.skb.apply(
        MissingIndicatorColumns(), no_wrap=True,
        fit_transform_kwargs={"reference": test_data[num.columns]},
    )
    missing = indicator_columns.isna().astype(float).add_suffix("_isnan")
    num_clean = num.skb.apply(MedianFill(), no_wrap=True)
    interactions = num_clean.iloc[:, :5].skb.apply(
        NumericInteractions(), no_wrap=True
    )

    test_raw_categories = test_data[cat.columns].astype(str)
    frequencies = cat.skb.apply(
        UnionFrequencyEncoding(), no_wrap=True,
        fit_transform_kwargs={"reference": test_raw_categories},
    )
    pairs = cat.iloc[:, :4].skb.apply(CategoricalPairs(), no_wrap=True)
    all_categories = concat([cat, pairs], axis=1)
    target_encodings = all_categories.skb.apply(
        OOFTargetEncoding(smoothing_weight=10.0, n_splits=5, random_state=42),
        y=y,
        no_wrap=True,
    )

    num_scaled = has_num.skb.if_else(
        num_clean.skb.apply(
            MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas"),
            no_wrap=True,
        ),
        empty,
    )
    cat_ohe = has_cat.skb.if_else(
        cat.skb.apply(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
                transform="pandas"
            ),
            no_wrap=True,
        ),
        empty,
    )
    Z = (has_num | has_cat).skb.if_else(
        concat([num_scaled, cat_ohe], axis=1),
        empty.assign(_geometry_zero=0.0),
    )

    svd = Z.skb.apply(LatentProjection("svd", max_components=6), no_wrap=True)
    nmf = Z.clip(lower=0).skb.apply(
        LatentProjection("nmf", max_components=4), no_wrap=True
    )
    dist4 = Z.skb.apply(ClusterDistances(k=4), no_wrap=True)
    dist8 = Z.skb.apply(ClusterDistances(k=8), no_wrap=True)
    dist16 = Z.skb.apply(ClusterDistances(k=16), no_wrap=True)
    min4 = dist4.min(axis=1).to_frame(dist4.columns[0].rsplit("_", 1)[0] + "_min")
    min8 = dist8.min(axis=1).to_frame(dist8.columns[0].rsplit("_", 1)[0] + "_min")
    min16 = dist16.min(axis=1).to_frame(dist16.columns[0].rsplit("_", 1)[0] + "_min")

    geometry = concat([svd, nmf, dist4, min4, dist8, min8, dist16, min16], axis=1)
    # A source dict keeps first insertion order and the last value for
    # repeated capped-cluster names. All three KMeans fits remain in the graph.
    geometry_order = geometry.columns.drop_duplicates(keep="first")
    geometry = geometry.loc[:, ~geometry.columns.duplicated(keep="last")]
    geometry = geometry.reindex(columns=geometry_order)
    base = concat([num, cat], axis=1).reindex(columns=X.columns)
    X_cb = concat(
        [
            base, row_stats, missing, interactions, frequencies, pairs,
            target_encodings, geometry,
        ],
        axis=1,
    )
    cat_names = all_categories.columns.tolist()
    test_pairs = test_raw_categories.iloc[:, :4].skb.apply(CategoricalPairs(), no_wrap=True)
    test_categories = concat([test_raw_categories, test_pairs], axis=1)
    # Preserve the source Series/list-union LabelEncoder semantics.
    # -1 handles hold-out-only categories now that the vocabulary is fold-local.
    encoded = all_categories.skb.apply(
        FoldLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"reference": test_categories},
    )
    X_xgb = (
        concat([X_cb.drop(columns=cat_names), encoded], axis=1)
        .reindex(columns=X_cb.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored rows. Both models now use the
    # same inner 80/20 split of the outer training rows, never the scored rows.
    cb_parts = X_cb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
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
            "cat_features": cat_names,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_xgb_fit.skb.apply(
        AllTreesXGBRegressor(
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
        y=y_xgb_fit,
        fit_kwargs={
            "eval_set": [
                (X_xgb_fit, y_xgb_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the original 50/50 ensemble by R² on the marked hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
