import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from itertools import combinations
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, PCA, FactorAnalysis, FastICA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.utils.validation import column_or_1d
from sklearn.random_projection import GaussianRandomProjection


concat = skrub.deferred(pd.concat)


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source's two label-fitting branches, excluding scored rows."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # Preserve the source's Python-list coercion of the union,
                # including its missing-label behavior, in this branch only.
                values = list(set(X[col]).union(set(test_values[col])))
                encoder.fit(values)
            else:
                encoder.fit(X[col])
            self.encoders_[col] = encoder
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        result = {}
        for col, encoder in self.encoders_.items():
            # Keep source missing-label coercion, using unbounded strings so
            # an unknown long label cannot truncate to a known class prefix.
            dtype = str if encoder.classes_.dtype.kind in "US" else object
            values = column_or_1d(X[col], dtype=dtype)
            result[col] = pd.Index(encoder.classes_).get_indexer(values)
        return pd.DataFrame(result, index=X.index, columns=X.columns, dtype=np.int64)


class OptionalColumns(TransformerMixin, BaseEstimator):
    """Apply one encoder or scaler, skipping it if its dtype block is empty."""

    def __init__(self, estimator, preserve_names=True):
        self.estimator = estimator
        self.preserve_names = preserve_names

    def _to_frame(self, values, X):
        columns = X.columns if self.preserve_names else pd.RangeIndex(values.shape[1])
        return pd.DataFrame(values, columns=columns, index=X.index)

    def fit(self, X, y=None):
        self.estimator_ = clone(self.estimator).fit(X) if X.shape[1] else None
        return self

    def fit_transform(self, X, y=None):
        if not X.shape[1]:
            self.estimator_ = None
            return X.copy()
        self.estimator_ = clone(self.estimator)
        return self._to_frame(self.estimator_.fit_transform(X), X)

    def transform(self, X):
        if self.estimator_ is None:
            return X.copy()
        return self._to_frame(self.estimator_.transform(X), X)


class GroupRowSum(TransformerMixin, BaseEstimator):
    """Learn one row-sum lookup for each discovered categorical column."""

    def __init__(self, statistic):
        self.statistic = statistic

    def fit(self, X, y=None, *, row_sum):
        self.lookups_ = {}
        self.defaults_ = {}
        for col in X.columns:
            groups = row_sum.groupby(X[col])
            if self.statistic == "mean":
                lookup = groups.mean()
                default = lookup.mean()
            else:
                lookup = groups.std().fillna(0)
                default = 0
            self.lookups_[col] = lookup
            self.defaults_[col] = default
        return self

    def fit_transform(self, X, y=None, *, row_sum):
        return self.fit(X, y, row_sum=row_sum).transform(X)

    def transform(self, X):
        return pd.DataFrame(
            {
                f"grp_{col}_rowsum_{self.statistic}": X[col]
                .map(lookup)
                .fillna(self.defaults_[col])
                for col, lookup in self.lookups_.items()
            },
            index=X.index,
        )


class CategoricalPairKeys(TransformerMixin, BaseEstimator):
    """Create the original named interaction keys in discovered column order."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"freq_inter_{left}_{right}": X[left] + "_" + X[right]
                for left, right in combinations(X.columns[:6], 2)
            },
            index=X.index,
        )


class PairFrequency(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.frequencies_ = {
            col: values.value_counts(normalize=True) for col, values in X.items()
        }
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                col: X[col].map(frequencies).fillna(0)
                for col, frequencies in self.frequencies_.items()
            },
            index=X.index,
        )


class LatentView(TransformerMixin, BaseEstimator):
    """Fit one decomposition at the width implied by the fold's encoding."""

    def __init__(self, estimator, cap, prefix, optional=False):
        self.estimator = estimator
        self.cap = cap
        self.prefix = prefix
        self.optional = optional

    def _new_estimator(self, X):
        width = X.shape[1]
        n_components = min(self.cap, max(2, width - 1)) if width > 1 else 1
        return clone(self.estimator).set_params(n_components=n_components)

    def _to_frame(self, values, index):
        columns = self.prefix + pd.RangeIndex(values.shape[1]).astype(str)
        return pd.DataFrame(values, columns=columns, index=index)

    def fit(self, X, y=None):
        self.estimator_ = self._new_estimator(X)
        try:
            self.estimator_.fit(X.to_numpy())
        except Exception:
            if not self.optional:
                raise
            self.estimator_ = None
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._new_estimator(X)
        try:
            values = self.estimator_.fit_transform(X.to_numpy())
        except Exception:
            if not self.optional:
                raise
            self.estimator_ = None
            return pd.DataFrame(index=X.index)
        return self._to_frame(values, X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return self._to_frame(self.estimator_.transform(X.to_numpy()), X.index)


class ClusterDistances(TransformerMixin, BaseEstimator):
    def __init__(self, k):
        self.k = k

    def _new_estimator(self, X):
        actual_k = min(self.k, len(X))
        return MiniBatchKMeans(
            n_clusters=actual_k,
            batch_size=1024,
            max_iter=100,
            random_state=42 + actual_k,
            n_init="auto",
        )

    def _to_frame(self, values, index):
        columns = (
            f"dist_kmeans_k{self.estimator_.n_clusters}_c"
            + pd.RangeIndex(values.shape[1]).astype(str)
        )
        return pd.DataFrame(values, columns=columns, index=index)

    def fit(self, X, y=None):
        self.estimator_ = self._new_estimator(X).fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._new_estimator(X)
        return self._to_frame(self.estimator_.fit_transform(X.to_numpy()), X.index)

    def transform(self, X):
        return self._to_frame(self.estimator_.transform(X.to_numpy()), X.index)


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


class DMatrixXGBRegressor(xgb.XGBRegressor):
    """Keep native DMatrix training and native Booster prediction semantics."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # The original Booster.predict uses all trained rounds, not best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(cb_prediction, xgb_prediction, mode):
    if mode == "fit":
        return None
    return 0.5 * cb_prediction + 0.5 * xgb_prediction


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. Keep the external test vocabulary used during scoring;
    #    omit test predictions and submission code.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original single 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Build the two feature representations and fit the two boosters.
    # Learn preprocessing on the outer training rows rather than on the full
    # table. Include booleans in the numeric block, as is_numeric_dtype does.
    numeric = X.select_dtypes(include=[np.number, "bool"], exclude=["timedelta"])
    categorical = X.drop(columns=numeric.columns)
    # Keep source pandas 3 missingness for OHE, group keys and pair keys.
    cat_strings = categorical.astype(str)

    num_clean = numeric.skb.apply(
        OptionalColumns(SimpleImputer(strategy="median", keep_empty_features=True)),
        no_wrap=True,
    )
    num_scaled = num_clean.skb.apply(
        OptionalColumns(MinMaxScaler(feature_range=(0, 1))), no_wrap=True
    )
    cat_ohe = cat_strings.skb.apply(
        OptionalColumns(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            preserve_names=False,
        ),
        no_wrap=True,
    )
    Z = concat([num_scaled, cat_ohe], axis=1)
    # Keep the populated frame on the true branch. stratum took the first
    # branch of `shape == 0` and handed TruncatedSVD a one-column fallback.
    Z = (Z.shape[1] > 0).skb.if_else(Z, X.iloc[:, :0].assign(_zero=0.0))
    z_values = Z.to_numpy()

    row_stats = Z.iloc[:, :0].assign(
        row_active_sum=z_values.sum(axis=1),
        row_active_mean=z_values.mean(axis=1),
        row_active_std=z_values.std(axis=1),
        row_active_nonzero_cnt=(z_values.skb.apply_func(np.abs) > 1e-5).sum(axis=1),
        row_active_skew=z_values.skb.apply_func(skew, axis=1, nan_policy="omit"),
        row_active_kurt=z_values.skb.apply_func(kurtosis, axis=1, nan_policy="omit"),
    )
    row_sum = row_stats["row_active_sum"]
    group_means = cat_strings.skb.apply(
        GroupRowSum("mean"),
        fit_transform_kwargs={"row_sum": row_sum},
        no_wrap=True,
    )
    group_stds = cat_strings.skb.apply(
        GroupRowSum("std"),
        fit_transform_kwargs={"row_sum": row_sum},
        no_wrap=True,
    )
    # The original inserts mean and std consecutively for each category column.
    group_order = (
        group_means.columns.to_frame(index=False, name="mean")
        .assign(std=group_stds.columns)
        .to_numpy()
        .ravel()
    )
    group_stats = concat([group_means, group_stds], axis=1)[group_order]

    pair_keys = cat_strings.skb.apply(CategoricalPairKeys(), no_wrap=True)
    pair_frequencies = pair_keys.skb.apply(PairFrequency(), no_wrap=True)

    svd = Z.skb.apply(
        LatentView(TruncatedSVD(random_state=42), 6, "latent_svd_"), no_wrap=True
    )
    nmf = Z.clip(lower=0).skb.apply(
        LatentView(
            NMF(init="nndsvda", max_iter=400, random_state=42), 4, "latent_nmf_"
        ),
        no_wrap=True,
    )
    pca = Z.skb.apply(
        LatentView(PCA(random_state=42), 4, "latent_pca_"), no_wrap=True
    )
    ica = Z.skb.apply(
        LatentView(
            FastICA(random_state=42, max_iter=300, tol=1e-3),
            4,
            "latent_ica_",
            optional=True,
        ),
        no_wrap=True,
    )
    fa = Z.skb.apply(
        LatentView(
            FactorAnalysis(random_state=42, max_iter=200),
            4,
            "latent_fa_",
            optional=True,
        ),
        no_wrap=True,
    )
    grp = Z.skb.apply(
        LatentView(GaussianRandomProjection(random_state=42), 4, "latent_grp_"),
        no_wrap=True,
    )

    dist4 = Z.skb.apply(ClusterDistances(4), no_wrap=True)
    dist8 = Z.skb.apply(ClusterDistances(8), no_wrap=True)
    dist16 = Z.skb.apply(ClusterDistances(16), no_wrap=True)
    min4 = dist4.min(axis=1).to_frame(
        name=dist4.columns[0].rsplit("_", 1)[0] + "_min"
    )
    min8 = dist8.min(axis=1).to_frame(
        name=dist8.columns[0].rsplit("_", 1)[0] + "_min"
    )
    min16 = dist16.min(axis=1).to_frame(
        name=dist16.columns[0].rsplit("_", 1)[0] + "_min"
    )
    distances = concat([dist4, min4, dist8, min8, dist16, min16], axis=1)
    # If two granularities cap to the same k, their seeded outputs are identical;
    # the original dictionary keeps only one block in its first insertion position.
    distances = distances.loc[:, ~distances.columns.duplicated()]

    geometry = concat(
        [row_stats, group_stats, pair_frequencies, svd, nmf, pca, ica, fa, grp, distances],
        axis=1,
    ).fillna(0)

    cb_raw = concat([numeric, cat_strings], axis=1)[X.columns]
    X_cb = concat([cb_raw, geometry], axis=1)

    # Preserve external test levels but exclude outer scored rows from the
    # labeled vocabulary. Keep both missing-label branches; unknowns get -1.
    shared_columns = test_data.columns.intersection(cat_strings.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    cat_labels = cat_strings.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    xgb_raw = concat([numeric, cat_labels], axis=1)[X.columns]
    X_xgb = concat([xgb_raw, geometry], axis=1).apply(pd.to_numeric, errors="coerce").fillna(0)

    # Both originals early-stopped on the scored hold-out. Use identical inner
    # splits of the outer training rows instead, keeping the scored rows untouched.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    cb_fit, cb_y_fit = cb_parts["X"], cb_parts.get("y", y)
    cb_val, cb_y_val = cb_parts["X_val"], cb_parts["y_val"]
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
            "cat_features": cat_strings.columns.tolist(),
            "eval_set": (cb_val, cb_y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_fit, xgb_y_fit = xgb_parts["X"], xgb_parts.get("y", y)
    xgb_val, xgb_y_val = xgb_parts["X_val"], xgb_parts["y_val"]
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
            "eval_set": [(xgb_fit, xgb_y_fit), (xgb_val, xgb_y_val)],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score only the original 50/50 ensemble, using hold-out R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
