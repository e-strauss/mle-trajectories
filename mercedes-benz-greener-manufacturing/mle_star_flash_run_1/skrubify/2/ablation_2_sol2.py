# Faithfulness corrections: preserve source missing-value semantics and
# external test references; keep permitted preprocessing/early-stopping leak fixes.
import numpy as np
import pandas as pd
import skrub
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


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



class LatentFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, max_components, prefix):
        self.estimator = estimator
        self.max_components = max_components
        self.prefix = prefix

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        # The encoded width is fold-dependent, so resolve the original formula here.
        width = X.shape[1]
        n_components = min(self.max_components, max(2, width - 1)) if width > 1 else 1
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        self.columns_ = self.prefix + pd.RangeIndex(n_components).astype(str)
        values = self.estimator_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.estimator_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class ClusterDistances(TransformerMixin, BaseEstimator):
    def __init__(self, k):
        self.k = k

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        actual_k = min(self.k, len(X))
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=actual_k,
            batch_size=1024,
            max_iter=100,
            random_state=42 + actual_k,
            n_init="auto",
        )
        self.columns_ = f"dist_kmeans_k{actual_k}_c" + pd.RangeIndex(actual_k).astype(str)
        values = self.kmeans_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.kmeans_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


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


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # The original xgb.train call used DMatrix, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict uses all fitted trees, including any rounds
        # after best_iteration. The sklearn wrapper's default does not.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_pred, xgboost_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_pred + 0.5 * xgboost_pred


def add_minimum_distance(distances):
    # This helper adds recorded operations, not an opaque transformer.
    prefix = distances.columns[0].rsplit("c", 1)[0]
    minimum = distances.min(axis=1).to_frame(name=prefix + "min")
    return distances.skb.concat([minimum], axis=1)


def make_blend(augmented, categorical_text, categorical_codes, categorical_names, y):
    # Restore the original raw-then-geometric column order in both model inputs.
    noncategorical = augmented.drop(columns=categorical_names)
    X_cb = noncategorical.skb.concat([categorical_text], axis=1)[augmented.columns]
    X_xgb = noncategorical.skb.concat([categorical_codes], axis=1)[augmented.columns]
    X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)

    # The original stopped on the scored hold-out. Keep the stopping patience,
    # but split off 20% of the outer training rows for early stopping instead.
    # Identical seeds and row order give both models the same inner split.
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
            "cat_features": categorical_names,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_fit = xgb_parts["X"]
    xgb_y_fit = xgb_parts.get("y", y)
    xgb_pred = xgb_fit.skb.apply(
        NativePredictionXGBRegressor(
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

    return cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without opening the file on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the single 80/20 split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and the four original feature-set variants.
    # Match the original numeric dtype test, including bool but not timedelta.
    numeric = X.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
    categorical = X.drop(columns=numeric.columns)
    categorical_names = categorical.columns.tolist()
    categorical_text = categorical.astype(str)
    has_numeric = numeric.shape[1] > 0
    has_categorical = categorical.shape[1] > 0

    # Fit imputation, scaling, and encoders on the fold's training rows rather
    # than on the whole table. Keep the original zero fill for all-missing columns.
    numeric_scaled = numeric.skb.apply(
        SimpleImputer(strategy="median", keep_empty_features=True).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    ).skb.apply(
        MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas"),
        no_wrap=True,
    )
    numeric_geometry = has_numeric.skb.if_else(numeric_scaled, numeric)

    categorical_ohe = categorical_text.skb.apply(
        OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    )
    categorical_geometry = has_categorical.skb.if_else(
        categorical_ohe, categorical_text
    )

    Z = numeric_geometry.skb.concat([categorical_geometry], axis=1)
    Z = (Z.shape[1] > 0).skb.if_else(Z, Z.assign(_zero=0.0))

    # Each learned feature block has its own node. The NMF clip and distance
    # minima are recorded separately from the estimators that learn the blocks.
    df_svd = Z.skb.apply(
        LatentFeatures(TruncatedSVD(random_state=42), 6, "latent_svd_"),
        no_wrap=True,
    )
    df_nmf = Z.clip(lower=0).skb.apply(
        LatentFeatures(
            NMF(init="nndsvda", max_iter=400, random_state=42), 4, "latent_nmf_"
        ),
        no_wrap=True,
    )
    dist_4 = add_minimum_distance(Z.skb.apply(ClusterDistances(4), no_wrap=True))
    dist_8 = add_minimum_distance(Z.skb.apply(ClusterDistances(8), no_wrap=True))
    dist_16 = add_minimum_distance(Z.skb.apply(ClusterDistances(16), no_wrap=True))
    df_kmeans = dist_4.skb.concat([dist_8, dist_16], axis=1)
    # A source dict keeps first insertion order and the last value for
    # repeated capped-cluster names. All three KMeans fits remain in the graph.
    df_kmeans_order = df_kmeans.columns.drop_duplicates(keep="first")
    df_kmeans = df_kmeans.loc[:, ~df_kmeans.columns.duplicated(keep="last")]
    df_kmeans = df_kmeans.reindex(columns=df_kmeans_order)

    # Fit LabelEncoder's exact missing-last ordering without scored rows.
    # Preserve the existing unknown-value zero fallback for held-out-only labels.
    categorical_codes = categorical_text.skb.apply(
        FoldLabelEncoder(unknown_value=0), no_wrap=True
    )

    variants = {
        "Baseline (Full Manifold: SVD + NMF + KMeans)": make_blend(
            X.skb.concat([df_svd, df_nmf, df_kmeans], axis=1),
            categorical_text, categorical_codes, categorical_names, y,
        ),
        "Ablation 1 (Without SVD & NMF Features)": make_blend(
            X.skb.concat([df_kmeans], axis=1),
            categorical_text, categorical_codes, categorical_names, y,
        ),
        "Ablation 2 (Without KMeans Cluster Distances)": make_blend(
            X.skb.concat([df_svd, df_nmf], axis=1),
            categorical_text, categorical_codes, categorical_names, y,
        ),
        "Ablation 3 (Without Any Geometric/Latent Features)": make_blend(
            X, categorical_text, categorical_codes, categorical_names, y,
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score each original ablation once with R² on the same outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
