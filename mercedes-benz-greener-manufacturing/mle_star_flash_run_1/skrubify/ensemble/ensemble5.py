import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, NMF, PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, LinearRegression, RidgeCV
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.svm import SVR
from skrub import selectors as s


def is_numeric(column):
    return pd.api.types.is_numeric_dtype(column.dtype)


class DropDuplicateNumeric(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        seen = set()
        self.columns_ = []
        for name, column in X.items():
            if is_numeric(column):
                values = tuple(column.values)
                if values in seen:
                    continue
                seen.add(values)
            self.columns_.append(name)
        return self

    def transform(self, X):
        return X[self.columns_]


class Projection(TransformerMixin, BaseEstimator):
    """Fit one projection with the original width rule and optional failure handling."""

    def __init__(self, estimator, max_components, prefix, optional=False):
        self.estimator = estimator
        self.max_components = max_components
        self.prefix = prefix
        self.optional = optional

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        if X.shape[1] == 0:
            return X.iloc[:, :0]

        n_components = min(self.max_components, max(2, X.shape[1] - 1))
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            values = estimator.fit_transform(X)
        except Exception:
            if not self.optional:
                raise
            return X.iloc[:, :0]

        self.estimator_ = estimator
        return self._frame(values, X.index)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return self._frame(self.estimator_.transform(X), X.index)

    def _frame(self, values, index):
        return pd.DataFrame(values, index=index).add_prefix(self.prefix)


class CategoryCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.counts_ = X.apply(
            lambda col: col.value_counts().to_dict(), result_type="reduce"
        )
        return self

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(
            lambda col: col.map(self.counts_[col.name]).fillna(0)
        ).add_prefix("freq_")


class CategoryLabels(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.encoders_ = X.apply(lambda col: LabelEncoder().fit(col), result_type="reduce")
        return self

    def transform(self, X):
        if X.shape[1] == 0:
            return X

        def encode(col):
            encoder = self.encoders_[col.name]
            known = col.isin(encoder.classes_)
            # A vocabulary fitted only on training rows can encounter unseen labels.
            codes = np.full(len(col), -1, dtype=np.int64)
            if known.any():
                codes[known.to_numpy()] = encoder.transform(col[known])
            return codes

        return X.apply(encode, result_type="expand")


class GetXY(TransformerMixin, BaseEstimator):
    """Build the five inner folds used for OOF predictions and early stopping."""

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        cv = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        folds = []
        for fit_idx, eval_idx in cv.split(X, y):
            X_val = X.iloc[eval_idx]
            folds.append({
                "X": X.iloc[fit_idx],
                "X_val": X_val.to_numpy(),
                "X_eval": X_val,
                "y": y.iloc[fit_idx],
                "y_val": y.iloc[eval_idx],
                "fit_idx": fit_idx,
                "eval_idx": eval_idx,
            })
        return {"folds": folds, "divisor": 1.0}

    def transform(self, X):
        fold = {
            "X": X,
            "X_val": None,
            "X_eval": X,
            "y": None,
            "y_val": None,
            "fit_idx": slice(None),
            "eval_idx": slice(None),
        }
        return {"folds": [fold] * self.n_splits, "divisor": float(self.n_splits)}


class ConvexHuberBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        matrix = np.asarray(X)
        target = np.asarray(y)
        n_models = matrix.shape[1]
        prior = np.ones(n_models) / n_models

        def objective(weights):
            residuals = target - matrix @ weights
            absolute = np.abs(residuals)
            huber = np.where(
                absolute <= 3.0,
                0.5 * residuals**2,
                3.0 * (absolute - 1.5),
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
        return np.asarray(X) @ self.weights_


class TargetBounds(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        self.lower_ = np.min(np.asarray(y))
        self.upper_ = np.max(np.asarray(y))
        return self

    def transform(self, X):
        return {"bounds": self}


def clip_predictions(predictions, bounds, mode):
    if mode == "fit":
        return None
    return np.clip(predictions, bounds.lower_, bounds.upper_)


concat = skrub.deferred(pd.concat)

with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Omit test prediction and
    # submission output, and do not use the external test file to fit encoders.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original scored 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Fit pruning, projections and category encoders on outer training rows
    # only. The original fitted these before the split and pooled test
    # categories into the frequency counts and label vocabularies.
    numeric_selector = s.filter(is_numeric)
    constants = s.filter(lambda col: is_numeric(col) and col.nunique() <= 1)
    base = X.skb.drop(constants).skb.apply(DropDuplicateNumeric(), no_wrap=True)
    numeric = base.skb.select(numeric_selector)
    categories = base.skb.select(~numeric_selector).astype(str)
    clean = numeric.fillna(0).astype(np.float32)

    row_stats = clean[[]].assign(
        row_active_sum=clean.sum(axis=1),
        row_active_mean=clean.mean(axis=1),
        row_active_std=clean.std(axis=1),
    )
    row_stats = (clean.shape[1] > 0).skb.if_else(row_stats, clean[[]])
    nonnegative = clean.clip(lower=0)

    projections = []
    for width in (5, 10):
        for name, estimator, inputs, optional in (
            ("pca", PCA(random_state=42), clean, False),
            ("svd", TruncatedSVD(random_state=42), clean, False),
            ("ica", FastICA(random_state=42, max_iter=500, tol=1e-3), clean, True),
            ("grp", GaussianRandomProjection(eps=0.1, random_state=42), clean, False),
            ("srp", SparseRandomProjection(random_state=42), clean, False),
            ("nmf", NMF(random_state=42, max_iter=500, init="nndsvda"), nonnegative, True),
        ):
            projections.append(inputs.skb.apply(
                Projection(estimator, width, f"{name}_{width}_", optional),
                no_wrap=True,
            ))

    frequencies = categories.skb.apply(CategoryCounts(), no_wrap=True)
    labels = categories.skb.apply(CategoryLabels(), no_wrap=True)
    base_encoded = concat([numeric, labels], axis=1).reindex(columns=base.columns)
    features = (
        concat([base_encoded, row_stats, *projections, frequencies], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    # 4. Keep the five inner fits per model family, including the fold-specific
    # seeds. Their validation rows supply early stopping and OOF meta-features,
    # never the scored hold-out. As in the original, the robust scaler is shared
    # across the inner folds and is fitted on the full outer training split.
    fold_data = features.skb.apply(GetXY(), y=y, no_wrap=True)
    scaled = features.skb.apply(RobustScaler(), no_wrap=True)
    fold_predictions = []

    for fold in range(5):
        part = fold_data["folds"][fold]
        seed = 42 + fold
        X_fit = part["X"].to_numpy()
        X_eval_frame = part["X_eval"]
        X_eval = X_eval_frame.to_numpy()
        X_val = part["X_val"]
        y_val = part["y_val"]
        y_fit = part.get("y", y)
        X_fit_scaled = scaled[part["fit_idx"]]
        X_eval_scaled = scaled[part["eval_idx"]]

        xgb_node = X_fit.skb.apply(
            xgb.XGBRegressor(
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
                n_estimators=600,
                early_stopping_rounds=50,
            ),
            y=y_fit,
            fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
        )
        lgb_node = X_fit.skb.apply(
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
        cb_node = X_fit.skb.apply(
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
        et_node = X_fit.skb.apply(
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
        rf_node = X_fit.skb.apply(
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
        huber_node = X_fit_scaled.skb.apply(
            HuberRegressor(epsilon=1.35, alpha=15.0, max_iter=1000), y=y_fit
        )
        bridge_node = X_fit_scaled.skb.apply(
            BayesianRidge(
                max_iter=1000, alpha_1=1e-4, alpha_2=1e-4, lambda_1=1e-4, lambda_2=1e-4
            ),
            y=y_fit,
        )
        enet_node = X_fit_scaled.skb.apply(
            ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=3, random_state=seed, max_iter=2000),
            y=y_fit,
        )
        krr_node = X_fit_scaled.skb.apply(
            KernelRidge(alpha=1.0, kernel="polynomial", degree=2, coef0=1.0), y=y_fit
        )
        svr_node = X_fit_scaled.skb.apply(
            SVR(kernel="rbf", C=10.0, epsilon=0.1), y=y_fit
        )

        # Native Booster.predict uses all fitted rounds, unlike the sklearn
        # API's default of stopping prediction at best_iteration.
        xgb_estimator = xgb_node.skb.applied_estimator
        n_rounds = xgb_estimator.get_booster().num_boosted_rounds()
        p_xgb = xgb_estimator.predict(X_eval, iteration_range=(0, n_rounds))
        divisor = fold_data["divisor"]
        fold_predictions.append(X_eval_frame[[]].assign(
            xgb=p_xgb / divisor,
            lgb=lgb_node.skb.applied_estimator.predict(X_eval) / divisor,
            cb=cb_node.skb.applied_estimator.predict(X_eval) / divisor,
            et=et_node.skb.applied_estimator.predict(X_eval) / divisor,
            rf=rf_node.skb.applied_estimator.predict(X_eval) / divisor,
            huber=huber_node.skb.applied_estimator.predict(X_eval_scaled) / divisor,
            bridge=bridge_node.skb.applied_estimator.predict(X_eval_scaled) / divisor,
            enet=enet_node.skb.applied_estimator.predict(X_eval_scaled) / divisor,
            krr=krr_node.skb.applied_estimator.predict(X_eval_scaled) / divisor,
            svr=svr_node.skb.applied_estimator.predict(X_eval_scaled) / divisor,
        ).astype(np.float64))

    # Each training row has one OOF contribution. Each hold-out row has five
    # contributions already divided by five. Restore the original row order.
    meta = (
        concat(fold_predictions, axis=0)
        .groupby(level=0, sort=False)
        .sum()
        .reindex(features.index)
    )

    # 5. Fit the three meta-streams on OOF features and preserve their weights.
    convex_node = meta.skb.apply(ConvexHuberBlend(), y=y)
    meta_std = meta.skb.apply(StandardScaler(), no_wrap=True)
    ridge_node = meta_std.skb.apply(RidgeCV(alphas=np.logspace(0, 5, 50), cv=5), y=y)
    elastic_node = meta.skb.apply(
        ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9], positive=True, cv=5, random_state=42, max_iter=2000
        ),
        y=y,
    )
    blended = (
        0.50 * convex_node.skb.applied_estimator.predict(meta)
        + 0.30 * ridge_node.skb.applied_estimator.predict(meta_std)
        + 0.20 * elastic_node.skb.applied_estimator.predict(meta)
    )

    # 6. Fit the linear calibrator on the blended training predictions and
    # clamp predictions to the outer training target range.
    calibration_input = meta[[]].assign(blended=blended)
    calibrated = calibration_input.skb.apply(LinearRegression(), y=y)
    bounds = X.skb.apply(TargetBounds(), y=y, no_wrap=True)
    pred = calibrated.skb.apply_func(clip_predictions, bounds["bounds"], skrub.eval_mode())

    # 7. Score R² on the single outer hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
