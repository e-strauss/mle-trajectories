import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import NMF, PCA, FastICA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNetCV,
    HuberRegressor,
    LinearRegression,
    RidgeCV,
)
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.svm import SVR
from skrub import selectors as s


class DropDuplicateNumeric(TransformerMixin, BaseEstimator):
    """Keep the first numeric column for each tuple of training values."""

    def fit(self, X, y=None):
        seen = set()
        self.cols_ = []
        for name in X.columns:
            if pd.api.types.is_numeric_dtype(X[name]):
                values = tuple(X[name].values)
                if values in seen:
                    continue
                seen.add(values)
            self.cols_.append(name)
        return self

    def transform(self, X):
        return X[self.cols_]


class AdaptiveProjection(TransformerMixin, BaseEstimator):
    """Fit one projection at the original width and name its output columns."""

    def __init__(self, estimator, width, prefix):
        self.estimator = estimator
        self.width = width
        self.prefix = prefix

    def _initialize(self, X):
        self.estimator_ = None
        if X.shape[1]:
            n_components = min(self.width, max(2, X.shape[1] - 1))
            self.estimator_ = clone(self.estimator).set_params(
                n_components=n_components
            )
            self.columns_ = [
                f"{self.prefix}_{self.width}_{i}" for i in range(n_components)
            ]

    def _frame(self, values, index):
        if sparse.issparse(values):
            values = values.toarray()
        return pd.DataFrame(values, index=index, columns=self.columns_)

    def fit(self, X, y=None):
        self._initialize(X)
        if self.estimator_ is not None:
            self.estimator_.fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        if self.estimator_ is None:
            return X[[]]
        return self._frame(self.estimator_.fit_transform(X.to_numpy()), X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return X[[]]
        return self._frame(self.estimator_.transform(X.to_numpy()), X.index)


class FrequencyCounts(TransformerMixin, BaseEstimator):
    """Map string categories to their training counts, not proportions."""

    def fit(self, X, y=None):
        self.counts_ = (
            X.apply(lambda col: col.value_counts().to_dict())
            if X.shape[1]
            else pd.Series(dtype=object)
        )
        return self

    def transform(self, X):
        if not X.shape[1]:
            return X
        return X.apply(
            lambda col: col.map(self.counts_[col.name]).fillna(0)
        ).add_prefix("freq_")


class EncodeBaseCategories(TransformerMixin, BaseEstimator):
    """Replace categorical values with sorted LabelEncoder codes in place by name."""

    def fit(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(
            include=None, exclude=None
        ).columns[:0] if X.shape[1] == 0 else X.dtypes.index[
            ~X.dtypes.map(pd.api.types.is_numeric_dtype)
        ]
        if len(self.cat_cols_):
            self.encoders_ = X[self.cat_cols_].astype(str).apply(
                lambda col: LabelEncoder().fit(col.to_numpy())
            )
        return self

    def _encode(self, col):
        classes = self.encoders_[col.name].classes_
        codes = pd.Series(np.arange(len(classes)), index=classes)
        return col.map(codes).fillna(-1)

    def transform(self, X):
        if not len(self.cat_cols_):
            return X
        encoded = X[self.cat_cols_].astype(str).apply(self._encode)
        return X.assign(**encoded)


class GetXY(TransformerMixin, BaseEstimator):
    """Expose one inner KFold split for early stopping and OOF predictions."""

    def __init__(self, fold):
        self.fold = fold

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        train_idx, val_idx = next(
            split for i, split in enumerate(cv.split(X, y)) if i == self.fold
        )
        target = np.asarray(y)
        return {
            "X": X[train_idx],
            "X_val": X[val_idx],
            "y": target[train_idx],
            "y_val": target[val_idx],
            "X_eval": X[val_idx],
            "train_idx": train_idx,
            "eval_idx": val_idx,
            "divisor": 1.0,
        }

    def transform(self, X):
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
            "train_idx": slice(None),
            "eval_idx": slice(None),
            "divisor": 5.0,
        }


class HuberSimplexBlend(RegressorMixin, BaseEstimator):
    """Fit the Huber-loss simplex weights with shrinkage toward uniform weights."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        n_models = X.shape[1]
        prior = np.ones(n_models) / n_models

        def objective(weights):
            residual = y - X @ weights
            abs_residual = np.abs(residual)
            huber = np.where(
                abs_residual <= 3.0,
                0.5 * residual**2,
                3.0 * (abs_residual - 1.5),
            )
            return np.mean(huber) + 0.05 * np.sum((weights - prior) ** 2)

        result = minimize(
            objective,
            prior.copy(),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        self.weights_ = result.x if result.success else prior
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.weights_


class TargetBounds(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        target = np.asarray(y)
        self.lower_ = target.min()
        self.upper_ = target.max()
        return self

    def fit_transform(self, X, y):
        return self.fit(X, y)

    def transform(self, X):
        return self


def clip_predictions(predictions, bounds, mode):
    if mode == "fit":
        return None
    return np.clip(predictions, bounds.lower_, bounds.upper_)


def projection_blocks(numeric):
    nonnegative = numeric.clip(lower=0)
    blocks = []
    for width in (5, 10):
        blocks.extend(
            [
                numeric.skb.apply(
                    AdaptiveProjection(PCA(random_state=42), width, "pca"),
                    no_wrap=True,
                ),
                numeric.skb.apply(
                    AdaptiveProjection(TruncatedSVD(random_state=42), width, "svd"),
                    no_wrap=True,
                ),
                numeric.skb.apply(
                    AdaptiveProjection(
                        FastICA(random_state=42, max_iter=500, tol=1e-3),
                        width,
                        "ica",
                    ),
                    no_wrap=True,
                ),
                numeric.skb.apply(
                    AdaptiveProjection(
                        GaussianRandomProjection(eps=0.1, random_state=42),
                        width,
                        "grp",
                    ),
                    no_wrap=True,
                ),
                numeric.skb.apply(
                    AdaptiveProjection(
                        SparseRandomProjection(random_state=42), width, "srp"
                    ),
                    no_wrap=True,
                ),
                nonnegative.skb.apply(
                    AdaptiveProjection(
                        NMF(random_state=42, max_iter=500, init="nndsvda"),
                        width,
                        "nmf",
                    ),
                    no_wrap=True,
                ),
            ]
        )
    return blocks


def inner_fold_predictions(fold, features, raw, scaled, y):
    X_y = raw.skb.apply(GetXY(fold), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_fit_scaled = scaled[X_y["train_idx"]]
    X_eval_scaled = scaled[X_y["eval_idx"]]
    seed = 42 + fold

    m_xgb = X_fit.skb.apply(
        xgb.XGBRegressor(
            n_estimators=600,
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.015,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.65,
            reg_alpha=1.5,
            reg_lambda=3.0,
            random_state=seed,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )
    m_lgb = X_fit.skb.apply(
        lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.015,
            max_depth=3,
            num_leaves=7,
            colsample_bytree=0.65,
            subsample=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed,
            verbose=-1,
        ),
        y=y_fit,
    )
    m_cb = X_fit.skb.apply(
        CatBoostRegressor(
            iterations=700,
            learning_rate=0.02,
            depth=3,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=seed,
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    m_et = X_fit.skb.apply(
        ExtraTreesRegressor(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=4,
            max_features=0.6,
            random_state=seed,
            n_jobs=-1,
        ),
        y=y_fit,
    )
    m_rf = X_fit.skb.apply(
        RandomForestRegressor(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=4,
            max_features=0.6,
            random_state=seed,
            n_jobs=-1,
        ),
        y=y_fit,
    )
    m_huber = X_fit_scaled.skb.apply(
        HuberRegressor(epsilon=1.35, alpha=15.0, max_iter=1000), y=y_fit
    )
    m_bridge = X_fit_scaled.skb.apply(
        BayesianRidge(
            max_iter=1000,
            alpha_1=1e-4,
            alpha_2=1e-4,
            lambda_1=1e-4,
            lambda_2=1e-4,
        ),
        y=y_fit,
    )
    m_enet = X_fit_scaled.skb.apply(
        ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9], cv=3, random_state=seed, max_iter=2000
        ),
        y=y_fit,
    )
    m_krr = X_fit_scaled.skb.apply(
        KernelRidge(alpha=1.0, kernel="polynomial", degree=2, coef0=1.0), y=y_fit
    )
    m_svr = X_fit_scaled.skb.apply(SVR(kernel="rbf", C=10.0, epsilon=0.1), y=y_fit)

    # Native Booster.predict used all retained trees, not just best_iteration.
    xgb_estimator = m_xgb.skb.applied_estimator
    rounds = xgb_estimator.get_booster().num_boosted_rounds()
    p_xgb = xgb_estimator.predict(X_eval, iteration_range=(0, rounds))
    divisor = X_y["divisor"]
    return features[[]].iloc[X_y["eval_idx"]].assign(
        xgb=p_xgb / divisor,
        lgb=m_lgb.skb.applied_estimator.predict(X_eval) / divisor,
        catboost=m_cb.skb.applied_estimator.predict(X_eval) / divisor,
        extra_trees=m_et.skb.applied_estimator.predict(X_eval) / divisor,
        random_forest=m_rf.skb.applied_estimator.predict(X_eval) / divisor,
        huber=m_huber.skb.applied_estimator.predict(X_eval_scaled) / divisor,
        bayesian_ridge=m_bridge.skb.applied_estimator.predict(X_eval_scaled) / divisor,
        elastic_net=m_enet.skb.applied_estimator.predict(X_eval_scaled) / divisor,
        kernel_ridge=m_krr.skb.applied_estimator.predict(X_eval_scaled) / divisor,
        svr=m_svr.skb.applied_estimator.predict(X_eval_scaled) / divisor,
    ).astype(np.float64)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Omit the test CSV, submission predictions, and output files.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original scored 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Learn pruning, projections, and categorical encodings only on the
    # outer training rows. This removes the original hold-out and test leakage.
    # Unseen categories receive count 0 and label code -1.
    is_numeric = s.filter(pd.api.types.is_numeric_dtype)
    nonconstant = X.skb.drop(
        s.filter(lambda col: pd.api.types.is_numeric_dtype(col) and col.nunique() <= 1)
    )
    filtered = nonconstant.skb.apply(DropDuplicateNumeric(), no_wrap=True)
    numeric = filtered.skb.select(is_numeric).fillna(0).astype(np.float32)
    statistics = numeric[[]].assign(
        row_active_sum=numeric.sum(axis=1),
        row_active_mean=numeric.mean(axis=1),
        row_active_std=numeric.std(axis=1),
    )
    statistics = (numeric.shape[1] > 0).skb.if_else(statistics, numeric[[]])
    categoricals = filtered.skb.select(~is_numeric).astype(str)
    frequencies = categoricals.skb.apply(FrequencyCounts(), no_wrap=True)
    base = filtered.skb.apply(EncodeBaseCategories(), no_wrap=True)
    features = (
        skrub.deferred(pd.concat)(
            [base, statistics, *projection_blocks(numeric), frequencies], axis=1
        )
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    # Keep the original scaler fit on the outer training partition and reuse it
    # across the five inner folds. Each base learner remains a separate node.
    raw = features.to_numpy()
    scaled = raw.skb.apply(RobustScaler(), no_wrap=True)
    fold_predictions = [
        inner_fold_predictions(fold, features, raw, scaled, y) for fold in range(5)
    ]

    # In fit mode there is one OOF prediction per row. In predict mode there
    # are five contributions per row, each already divided by five.
    stacked = skrub.deferred(pd.concat)(fold_predictions, axis=0)
    meta = stacked.groupby(level=0, sort=False).sum(min_count=1).reindex(features.index)

    convex = meta.skb.apply(HuberSimplexBlend(), y=y)
    meta_std = meta.skb.apply(StandardScaler(), no_wrap=True)
    ridge = meta_std.skb.apply(RidgeCV(alphas=np.logspace(0, 5, 50), cv=5), y=y)
    enet = meta.skb.apply(
        ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9],
            positive=True,
            cv=5,
            random_state=42,
            max_iter=2000,
        ),
        y=y,
    )
    # Explicit predict calls also produce the in-training meta-stream values
    # needed to fit the original linear calibrator.
    blended = (
        0.50 * convex.skb.applied_estimator.predict(meta)
        + 0.30 * ridge.skb.applied_estimator.predict(meta_std)
        + 0.20 * enet.skb.applied_estimator.predict(meta)
    )
    calibration_features = meta[[]].assign(blended=blended).to_numpy()
    calibrated = calibration_features.skb.apply(LinearRegression(), y=y)
    bounds = X.skb.apply(TargetBounds(), y=y, no_wrap=True)
    pred = calibrated.skb.apply_func(clip_predictions, bounds, skrub.eval_mode())

    # 4. Score the single outer hold-out with the original R² metric.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
