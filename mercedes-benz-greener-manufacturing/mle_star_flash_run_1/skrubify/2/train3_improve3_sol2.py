import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from skrub import selectors as s


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns[~X.T.duplicated()]
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class MedianFill(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.medians_ = X.median(numeric_only=True)
        return self

    def transform(self, X):
        return X.fillna(self.medians_).fillna(0)


class FrameEncoder(TransformerMixin, BaseEstimator):
    """Preserve the row index and accept a feature group with no columns."""

    def __init__(self, estimator, preserve_columns=True):
        self.estimator = estimator
        self.preserve_columns = preserve_columns

    def fit(self, X, y=None):
        self.estimator_ = clone(self.estimator).fit(X) if X.shape[1] else None
        return self

    def transform(self, X):
        if self.estimator_ is None:
            return X
        values = self.estimator_.transform(X)
        columns = X.columns if self.preserve_columns else None
        return pd.DataFrame(values, index=X.index, columns=columns)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.frequencies_ = (
            X.stack().groupby(level=1, sort=False).value_counts(normalize=True)
            if X.shape[1]
            else None
        )
        return self

    def transform(self, X):
        if self.frequencies_ is None:
            return X
        keys = pd.MultiIndex.from_arrays(
            [X.columns.repeat(len(X)), X.to_numpy().T.ravel()]
        )
        values = self.frequencies_.reindex(keys).fillna(0).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape[1], len(X)).T, index=X.index, columns=X.columns
        ).add_suffix("_freq")


class LatentProjection(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _make_estimator(self, X):
        width = X.shape[1]
        n_components = min(6, max(2, width - 1)) if width > 1 else 1
        return clone(self.estimator).set_params(n_components=n_components)

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X).fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        values = self.estimator_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)

    def transform(self, X):
        values = self.estimator_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)


class KMeansDistances(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.estimator_ = MiniBatchKMeans(
            n_clusters=min(6, len(X)),
            batch_size=1024,
            max_iter=100,
            random_state=42,
            n_init="auto",
        ).fit(X.to_numpy())
        return self

    def transform(self, X):
        distances = self.estimator_.transform(X.to_numpy())
        return pd.DataFrame(distances, index=X.index).add_prefix("dist_kmeans_c")


class FoldReferenceLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder vocabulary from fold-training plus test."""

    def fit(self, X, y=None, *, test_values=None):
        def fit_column(column):
            if test_values is not None and column.name in test_values.columns:
                # Preserve the source list/set path: its dtype coercion also
                # determines how LabelEncoder treats missing string values.
                values = list(set(column).union(set(test_values[column.name])))
            else:
                values = column
            return LabelEncoder().fit(values)

        self.encoders_ = X.apply(fit_column, result_type="reduce")
        return self

    def fit_transform(self, X, y=None, *, test_values=None):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X

        def encode_column(column):
            encoder = self.encoders_[column.name]
            # LabelEncoder.transform casts to classes_.dtype before encoding.
            # Unknown outer-held-out levels keep the fold-local -1 fallback.
            values = np.asarray(column, dtype=encoder.classes_.dtype)
            codes = pd.Index(encoder.classes_).get_indexer(values)
            return pd.Series(codes, index=column.index, name=column.name)

        return X.apply(encode_column)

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
    def _create_dmatrix(self, ref, **kwargs):
        # The original xgb.train call used DMatrix, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X, **kwargs):
        # Booster.predict uses every retained round, including those after the
        # best iteration. XGBRegressor.predict would default to the best one.
        kwargs.setdefault(
            "iteration_range", (0, self.get_booster().num_boosted_rounds())
        )
        return super().predict(X, **kwargs)


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Record both documented input reads. The test table contributes only
    # source reference vocabularies/counts; omit test predictions/submissions.
    # Drop the environment-only exists guard, not the reference contribution.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)
    test = test.drop(columns=["ID"], errors="ignore")

    # 2. Prepare Data — keep the raw target and reproduce the original hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — learn pruning, encodings, and decompositions on
    #    outer training rows only, rather than on the full training CSV.
    concat = skrub.deferred(pd.concat)
    nonconstant = X.skb.select(s.filter(lambda c: c.nunique(dropna=False) > 1))
    pruned = nonconstant.skb.apply(DropDuplicateColumns(), no_wrap=True)

    numeric_selector = s.filter(pd.api.types.is_numeric_dtype)
    numeric = pruned.skb.select(numeric_selector)
    categoricals = pruned.skb.select(~numeric_selector).astype(str)

    frequencies = categoricals.skb.apply(FrequencyEncoder(), no_wrap=True)
    scaled = numeric.skb.apply(MedianFill(), no_wrap=True).skb.apply(
        FrameEncoder(MinMaxScaler(feature_range=(0, 1))), no_wrap=True
    )
    one_hot = categoricals.skb.apply(
        FrameEncoder(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            preserve_columns=False,
        ),
        no_wrap=True,
    )

    Z = concat([scaled, one_hot], axis=1, ignore_index=True)
    # Match the original one-column zero fallback when both groups are empty.
    Z = Z.reindex(columns=Z.columns.union(pd.RangeIndex(1), sort=False), fill_value=0.0)

    z_values = Z.to_numpy()
    stats = Z[[]].assign(
        row_active_sum=(z_values > 0).sum(axis=1),
        row_mean=z_values.mean(axis=1),
        row_var=z_values.var(axis=1),
        row_sparsity=(z_values == 0).mean(axis=1),
    )

    svd = Z.skb.apply(
        LatentProjection(TruncatedSVD(random_state=42), "latent_svd_"),
        no_wrap=True,
    )
    pca = Z.skb.apply(
        LatentProjection(PCA(random_state=42), "latent_pca_"),
        no_wrap=True,
    )
    distances = Z.skb.apply(KMeansDistances(), no_wrap=True)
    distances = distances.assign(dist_kmeans_min=distances.min(axis=1))
    engineered = concat([frequencies, stats, svd, pca, distances], axis=1)

    cb_raw = concat([numeric, categoricals], axis=1)[pruned.columns]
    cb_features = concat([cb_raw, engineered], axis=1)

    # Preserve the source external test vocabulary after the fold-fitted
    # hygiene, while excluding scored rows from that vocabulary.
    reference_categories = test[categoricals.columns].astype(str)
    label_encoded = categoricals.skb.apply(
        FoldReferenceLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"test_values": reference_categories},
    )
    xgb_raw = concat([numeric, label_encoded], axis=1)[pruned.columns]
    xgb_features = (
        concat([xgb_raw, engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the rows it scored. Both boosters now use
    # the same inner 80/20 split of the outer training rows for early stopping.
    cb_parts = cb_features.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = xgb_features.skb.apply(GetXY(), y=y, no_wrap=True)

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
    cb_pred = cb_parts["X"].skb.apply(
        cb_model,
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": categoricals.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_model = DMatrixXGBRegressor(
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
    xgb_fit_X = xgb_parts["X"]
    xgb_fit_y = xgb_parts.get("y", y)
    xgb_pred = xgb_fit_X.skb.apply(
        xgb_model,
        y=xgb_fit_y,
        fit_kwargs={
            "eval_set": [
                (xgb_fit_X, xgb_fit_y),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the original 50/50 blend by R² on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
