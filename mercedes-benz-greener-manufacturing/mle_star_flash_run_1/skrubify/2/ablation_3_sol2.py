# Faithfulness corrections: preserve source missing-value semantics and
# external test references; keep permitted preprocessing/early-stopping leak fixes.
import numpy as np
import pandas as pd
import skrub
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FactorAnalysis, FastICA, PCA, TruncatedSVD
from sklearn.model_selection import KFold, ShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DropConstantColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns[X.nunique(dropna=False) > 1]
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns[~X.T.duplicated(keep="first")]
        return self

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





class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.maps_ = {col: X[col].value_counts(normalize=True) for col in X.columns}
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"{col}_freq": X[col].map(freq).fillna(0)
                for col, freq in self.maps_.items()
            },
            index=X.index,
        )


class OOFTargetEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, smooth_weight=10.0, n_splits=5, random_state=42):
        self.smooth_weight = smooth_weight
        self.n_splits = n_splits
        self.random_state = random_state

    def _learn_maps(self, X, y):
        maps = {}
        for col in X.columns:
            stats = (
                pd.DataFrame({"cat": X[col], "target": y})
                .groupby("cat")["target"]
                .agg(["count", "mean"])
            )
            maps[col] = (
                stats["count"] * stats["mean"] + self.smooth_weight * self.mean_
            ) / (stats["count"] + self.smooth_weight)
        return maps

    def _encode(self, X, maps):
        return pd.DataFrame(
            {
                f"{col}_oof_te": X[col].map(mapping).fillna(self.mean_)
                for col, mapping in maps.items()
            },
            index=X.index,
        )

    def fit(self, X, y):
        target = np.asarray(y)
        self.mean_ = float(np.mean(target))
        self.maps_ = self._learn_maps(X, target)
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        if X.shape[1] == 0:
            return X
        target = np.asarray(y)
        splitter = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        # These inner folds generate training encodings only. The outer
        # hold-out is scored separately by the splitter on mark_as_X.
        blocks = [
            self._encode(X.iloc[val], self._learn_maps(X.iloc[tr], target[tr]))
            for tr, val in splitter.split(X, target)
        ]
        return pd.concat(blocks).reindex(X.index)

    def transform(self, X):
        return self._encode(X, self.maps_)


class FrameTransformer(TransformerMixin, BaseEstimator):
    """Run one fitted operation, retaining row indexes and handling empty views."""

    def __init__(self, estimator, prefix=None, latent=False):
        self.estimator = estimator
        self.prefix = prefix
        self.latent = latent

    def _new_estimator(self, width):
        if width == 0:
            return None
        estimator = clone(self.estimator)
        if self.latent:
            # Width is learned from the fold's hygiene and one-hot steps, so
            # the original component-count rule must run at fit time.
            n_components = min(5, max(2, width - 1)) if width > 1 else 1
            estimator.set_params(n_components=n_components)
        return estimator

    def _frame(self, values, X):
        columns = (
            X.columns
            if self.prefix is None
            else [f"{self.prefix}_{i}" for i in range(values.shape[1])]
        )
        return pd.DataFrame(values, index=X.index, columns=columns)

    def fit(self, X, y=None):
        self.estimator_ = self._new_estimator(X.shape[1])
        if self.estimator_ is not None:
            self.estimator_.fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._new_estimator(X.shape[1])
        if self.estimator_ is None:
            return X
        return self._frame(self.estimator_.fit_transform(X.to_numpy()), X)

    def transform(self, X):
        if self.estimator_ is None:
            return X
        return self._frame(self.estimator_.transform(X.to_numpy()), X)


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


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # The original used DMatrix, not the sklearn wrapper's QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict uses all retained trees, including rounds
        # after best_iteration. The default sklearn predict uses best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


def blend_predictions(cb, xgb_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * cb + 0.5 * xgb_pred


def build_features(base, y, *, target_freq, multiview):
    numeric = base.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
    # Preserve source astype(str), including pandas 3 missing values.
    categorical = base.drop(columns=numeric.columns).astype(str)
    numeric_filled = numeric.fillna(0)
    empty = base.iloc[:, :0]
    counts = empty.assign(
        active_non_zero_count=(numeric_filled != 0).sum(axis=1),
        active_positive_count=(numeric_filled > 0).sum(axis=1),
    )
    counts = (numeric.shape[1] > 0).skb.if_else(counts, empty)

    blocks = [counts]
    if target_freq:
        freq = categorical.skb.apply(FrequencyEncoder(), no_wrap=True)
        target = categorical.skb.apply(OOFTargetEncoder(), y=y, no_wrap=True)
        # Reproduce the original interleaved feature order for each category.
        enc_names = (
            categorical.columns.to_numpy(dtype=object).reshape(-1, 1)
            + np.array(["_freq", "_oof_te"], dtype=object)
        ).ravel()
        blocks.append(freq.skb.concat([target], axis=1)[enc_names])

    if multiview:
        scaled = numeric_filled.skb.apply(
            FrameTransformer(StandardScaler()), no_wrap=True
        )
        one_hot = categorical.skb.apply(
            FrameTransformer(
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                prefix="one_hot",
            ),
            no_wrap=True,
        )
        Z = scaled.skb.concat([one_hot], axis=1)
        pca = Z.skb.apply(
            FrameTransformer(PCA(random_state=42), prefix="latent_pca", latent=True),
            no_wrap=True,
        )
        svd = Z.skb.apply(
            FrameTransformer(
                TruncatedSVD(random_state=42), prefix="latent_svd", latent=True
            ),
            no_wrap=True,
        )
        ica = Z.skb.apply(
            FrameTransformer(
                FastICA(random_state=42, max_iter=300, tol=1e-3),
                prefix="latent_ica",
                latent=True,
            ),
            no_wrap=True,
        )
        fa = Z.skb.apply(
            FrameTransformer(
                FactorAnalysis(random_state=42, max_iter=200),
                prefix="latent_fa",
                latent=True,
            ),
            no_wrap=True,
        )
        blocks.extend([pca, svd, ica, fa])

    raw_cb = numeric.skb.concat([categorical], axis=1).reindex(columns=base.columns)
    X_cb = raw_cb.skb.concat([*blocks], axis=1)

    # Per-column ordinal codes match LabelEncoder on the observed strings.
    # The old full-table fit leaked the validation vocabulary; unseen values
    # now receive -1 rather than changing the fold's learned codes.
    codes = categorical.skb.apply(FoldLabelEncoder(), no_wrap=True)

    X_xgb = (
        X_cb.drop(columns=categorical.columns)
        .skb.concat([codes], axis=1)
        .reindex(columns=X_cb.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    return X_cb, X_xgb, categorical.columns.tolist()


def build_variant(base, y, *, target_freq, multiview):
    X_cb, X_xgb, cat_features = build_features(
        base, y, target_freq=target_freq, multiview=multiview
    )

    # The original early-stopped on the scored hold-out. Use the same split
    # fraction and seed inside the outer training rows instead. Both boosters
    # get the same inner rows because their views have the same row order.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_pred = cb_parts["X"].skb.apply(
        CatBoostRegressor(
            iterations=1000,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            verbose=False,
        ),
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = xgb_parts["X"].skb.apply(
        NativePredictionXGBRegressor(
            n_estimators=1200,
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.015,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=xgb_parts.get("y", y),
        fit_kwargs={
            "eval_set": [(xgb_parts["X_val"], xgb_parts["y_val"])],
            "verbose": False,
        },
    )
    return cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())


with skrub.config_context(eager_data_ops=False):
    # 1. Load data through a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original outer 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Fit feature hygiene, encodings, scaling, and decompositions on the
    # outer training rows only, rather than fitting them before the hold-out.
    # Enumerate exactly the four configurations scored in the original.
    clean = X.skb.apply(DropConstantColumns(), no_wrap=True)
    clean = clean.skb.apply(DropDuplicateColumns(), no_wrap=True)
    variants = {
        "Full Baseline (All Components Enabled)": build_variant(
            clean, y, target_freq=True, multiview=True
        ),
        "Ablation 1 (Without Feature Hygiene)": build_variant(
            X, y, target_freq=True, multiview=True
        ),
        "Ablation 2 (Without Freq & OOF Target Encodings)": build_variant(
            clean, y, target_freq=False, multiview=True
        ),
        "Ablation 3 (Without Multi-View Decompositions)": build_variant(
            clean, y, target_freq=True, multiview=False
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score all four variants by R² on the same outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
