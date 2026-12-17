import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNetCV,
    HuberRegressor,
    LinearRegression,
)
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.svm import SVR
from skrub import selectors as s


def is_numeric(column):
    return pd.api.types.is_numeric_dtype(column)


def is_constant_numeric(column):
    return is_numeric(column) and column.nunique() <= 1


class DropDuplicateNumeric(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        seen = set()
        self.columns_ = []
        for name in X.columns:
            if is_numeric(X[name]):
                values = tuple(X[name].values)
                if values in seen:
                    continue
                seen.add(values)
            self.columns_.append(name)
        return self

    def transform(self, X):
        return X[self.columns_]


class NamedProjection(TransformerMixin, BaseEstimator):
    """Fit one projection at the width selected by numeric-column pruning."""

    def __init__(self, estimator, prefix, optional=False):
        self.estimator = estimator
        self.prefix = prefix
        self.optional = optional

    def _new_estimator(self, X):
        # The original caps the width at 10, but the retained column count is
        # learned from the training rows and can lower that cap.
        n_components = min(self.estimator.n_components, max(2, X.shape[1] - 1))
        return clone(self.estimator).set_params(n_components=n_components)

    def _as_frame(self, values, index):
        names = self.prefix + "_" + pd.RangeIndex(values.shape[1]).astype(str)
        return pd.DataFrame(values, columns=names, index=index)

    def fit(self, X, y=None):
        self.estimator_ = self._new_estimator(X)
        try:
            self.estimator_.fit(X)
        except Exception:
            if not self.optional:
                raise
            self.estimator_ = None
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._new_estimator(X)
        try:
            values = self.estimator_.fit_transform(X)
        except Exception:
            if not self.optional:
                raise
            self.estimator_ = None
            return X.iloc[:, :0]
        return self._as_frame(values, X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return self._as_frame(self.estimator_.transform(X), X.index)


class FrequencyCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.counts_ = {name: X[name].value_counts() for name in X.columns}
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"freq_{name}": X[name].map(counts).fillna(0)
                for name, counts in self.counts_.items()
            },
            index=X.index,
        )


class OOFTargetStats(TransformerMixin, BaseEstimator):
    def __init__(self, columns=("X0", "X1", "X2", "X5"), smooth=10):
        self.columns = columns
        self.smooth = smooth

    def _maps(self, categories, y):
        grouped = (
            pd.DataFrame({"cat": categories, "target": y})
            .groupby("cat")["target"]
            .agg(["count", "mean", "std"])
        )
        smoothed = (
            grouped["count"] * grouped["mean"] + self.smooth * self.global_mean_
        ) / (grouped["count"] + self.smooth)
        return smoothed, grouped["std"].fillna(0)

    def fit(self, X, y):
        y = np.asarray(y)
        self.global_mean_ = y.mean()
        self.columns_ = [name for name in self.columns if name in X.columns]
        self.maps_ = {name: self._maps(X[name], y) for name in self.columns_}
        return self

    def fit_transform(self, X, y):
        y = np.asarray(y)
        self.fit(X, y)
        if not self.columns_:
            return X.iloc[:, :0]

        means = {f"te_mean_{name}": np.zeros(len(X)) for name in self.columns_}
        stds = {f"te_std_{name}": np.zeros(len(X)) for name in self.columns_}
        folds = KFold(n_splits=5, shuffle=True, random_state=42)
        for train_idx, val_idx in folds.split(X):
            X_fit, X_val = X.iloc[train_idx], X.iloc[val_idx]
            for name in self.columns_:
                mean_map, std_map = self._maps(X_fit[name], y[train_idx])
                means[f"te_mean_{name}"][val_idx] = (
                    X_val[name].map(mean_map).fillna(self.global_mean_).to_numpy()
                )
                stds[f"te_std_{name}"][val_idx] = (
                    X_val[name].map(std_map).fillna(0).to_numpy()
                )
        return pd.DataFrame({**means, **stds}, index=X.index)

    def transform(self, X):
        means = {
            f"te_mean_{name}": X[name].map(mean_map).fillna(self.global_mean_)
            for name, (mean_map, _) in self.maps_.items()
        }
        stds = {
            f"te_std_{name}": X[name].map(std_map).fillna(0)
            for name, (_, std_map) in self.maps_.items()
        }
        return pd.DataFrame({**means, **stds}, index=X.index)


class TrainingLabelCodes(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.classes_ = {
            name: pd.Index(LabelEncoder().fit(X[name]).classes_)
            for name in X.columns
        }
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                name: classes.get_indexer(X[name])
                for name, classes in self.classes_.items()
            },
            index=X.index,
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Share the original inner folds across the tree and linear branches."""

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        y = np.asarray(y)
        folds = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        return [
            {"fit_rows": tr, "eval_rows": va, "y": y[tr], "divisor": 1.0}
            for tr, va in folds.split(X)
        ]

    def transform(self, X):
        rows = np.arange(len(X))
        return [
            {
                "fit_rows": rows,
                "eval_rows": rows,
                "y": None,
                "divisor": float(self.n_splits),
            }
            for _ in range(self.n_splits)
        ]


def get_base_models():
    return {
        "xgb": (
            "tree",
            xgb.XGBRegressor(
                n_estimators=350,
                learning_rate=0.015,
                max_depth=3,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=42,
                tree_method="hist",
                verbosity=0,
            ),
        ),
        "lgb": (
            "tree",
            lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.015,
                max_depth=3,
                num_leaves=7,
                colsample_bytree=0.6,
                subsample=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=42,
                verbose=-1,
            ),
        ),
        "cb": (
            "tree",
            CatBoostRegressor(
                iterations=450,
                learning_rate=0.02,
                depth=4,
                l2_leaf_reg=5.0,
                random_seed=42,
                verbose=False,
            ),
        ),
        "bayesian_ridge": (
            "linear",
            BayesianRidge(
                max_iter=1000,
                alpha_1=1e-6,
                alpha_2=1e-6,
                lambda_1=1e-6,
                lambda_2=1e-6,
            ),
        ),
        "huber": (
            "linear",
            HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
        ),
        "elastic_net": (
            "linear",
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.99],
                cv=5,
                random_state=42,
                max_iter=2000,
            ),
        ),
        "krr": (
            "linear",
            KernelRidge(alpha=0.8, kernel="polynomial", degree=2, coef0=2.5),
        ),
        "svr": ("linear", SVR(C=2.0, epsilon=0.1, kernel="rbf")),
    }


class HuberSimplex(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        matrix = np.asarray(X)
        y = np.asarray(y)
        n_models = matrix.shape[1]

        def huber_loss(weights, X_mat, y_true, delta):
            diff = np.abs(y_true - X_mat @ weights)
            return np.mean(
                np.where(
                    diff <= delta,
                    0.5 * diff**2,
                    delta * (diff - 0.5 * delta),
                )
            )

        result = minimize(
            huber_loss,
            np.ones(n_models) / n_models,
            args=(matrix, y, 1.5),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        self.weights_ = result.x
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights_


class TargetBounds(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        self.lower_ = y.min()
        self.upper_ = y.max()
        return self

    def transform(self, X):
        return {"lower": self.lower_, "upper": self.upper_}


def clip_predictions(values, bounds, mode):
    if mode == "fit":
        return values
    return np.clip(values, bounds["lower"], bounds["upper"])


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. The optional test read, test predictions, and submission
    #    output are omitted because only the training holdout is scored.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 scored holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )
    X = X.reset_index(drop=True)

    # 3. Fit shared preprocessing on the outer training partition, as in the
    #    original. Frequency counts no longer use the optional test table, and
    #    label vocabularies no longer see the scored holdout (unseen levels: -1).
    concat = skrub.deferred(pd.concat)
    numeric = s.filter(is_numeric)
    filtered = X.skb.drop(s.filter(is_constant_numeric)).skb.apply(
        DropDuplicateNumeric(), no_wrap=True
    )
    cleaned_num = filtered.skb.select(numeric)
    cat_strings = X.skb.select(~numeric).astype(str)

    active = filtered.assign(
        row_active_sum=cleaned_num.sum(axis=1),
        row_active_mean=cleaned_num.mean(axis=1),
        row_active_std=cleaned_num.std(axis=1),
    )

    decomp_input = cleaned_num.fillna(0)
    pca = decomp_input.skb.apply(
        NamedProjection(PCA(n_components=10, random_state=42), "pca"),
        no_wrap=True,
    )
    svd = decomp_input.skb.apply(
        NamedProjection(TruncatedSVD(n_components=10, random_state=42), "svd"),
        no_wrap=True,
    )
    grp = decomp_input.skb.apply(
        NamedProjection(
            GaussianRandomProjection(n_components=10, random_state=42), "grp"
        ),
        no_wrap=True,
    )
    srp = decomp_input.skb.apply(
        NamedProjection(
            SparseRandomProjection(n_components=10, random_state=42), "srp"
        ),
        no_wrap=True,
    )
    ica = decomp_input.skb.apply(
        NamedProjection(
            FastICA(n_components=10, random_state=42, max_iter=1000, tol=1e-3),
            "ica",
            optional=True,
        ),
        no_wrap=True,
    )
    decomp = concat([pca, svd, grp, srp, ica], axis=1)
    freq = cat_strings.skb.apply(FrequencyCounts(), no_wrap=True)
    target_stats = cat_strings.skb.apply(OOFTargetStats(), y=y, no_wrap=True)

    label_codes = cat_strings.skb.apply(TrainingLabelCodes(), no_wrap=True)
    tree_core = concat([active.skb.select(numeric), label_codes], axis=1).reindex(
        columns=active.columns
    )
    tree = concat([tree_core, decomp, freq, target_stats], axis=1)

    one_hot = cat_strings.skb.apply(
        OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    )
    linear_num = concat([cleaned_num, decomp, freq, target_stats], axis=1)
    scaled = linear_num.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )
    linear = concat([one_hot, scaled], axis=1)

    # Keep all five inner folds: these train the stack, not the outer scorer.
    # Each base fit is a bare estimator node. At fit time each row contributes
    # one OOF prediction; at score time each row gets five predictions divided
    # by five, reproducing the original fold average.
    inner_folds = X.skb.apply(GetXY(n_splits=5, random_state=42), y=y, no_wrap=True)
    fold_predictions = []
    for fold in range(5):
        X_y = inner_folds[fold]
        fit_rows = X_y["fit_rows"]
        eval_rows = X_y["eval_rows"]
        y_fit = X_y.get("y", y)
        tree_fit, tree_eval = tree.iloc[fit_rows].to_numpy(), tree.iloc[eval_rows].to_numpy()
        lin_fit, lin_eval = linear.iloc[fit_rows].to_numpy(), linear.iloc[eval_rows].to_numpy()
        spaces = {"tree": (tree_fit, tree_eval), "linear": (lin_fit, lin_eval)}

        fold_columns = {}
        for name, (space, model) in get_base_models().items():
            X_fit, X_eval = spaces[space]
            node = X_fit.skb.apply(model, y=y_fit)
            values = node.skb.applied_estimator.predict(X_eval)
            fold_columns[name] = (values / X_y["divisor"]).astype(np.float64)
        fold_predictions.append(X.iloc[eval_rows][[]].assign(**fold_columns))

    meta_X = (
        concat(fold_predictions, axis=0)
        .groupby(level=0, sort=False)
        .sum(min_count=1)
        .reindex(X.index)
    )

    # Fit both meta-models and the calibrator on the original training OOF
    # matrix, then clip calibrated predictions to the outer training range.
    convex = meta_X.skb.apply(HuberSimplex(), y=y)
    bayes = meta_X.skb.apply(
        BayesianRidge(alpha_1=1e-4, alpha_2=1e-4, lambda_1=1e-4, lambda_2=1e-4),
        y=y,
    )
    convex_values = convex.skb.applied_estimator.predict(meta_X)
    bayes_values = bayes.skb.applied_estimator.predict(meta_X)
    calibration_X = meta_X[[]].assign(blend=0.65 * convex_values + 0.35 * bayes_values)
    calibrated = calibration_X.skb.apply(LinearRegression(), y=y)
    bounds = X.skb.apply(TargetBounds(), y=y, no_wrap=True)
    pred = calibrated.skb.apply_func(clip_predictions, bounds, skrub.eval_mode())

    # 4. Score R² on the single holdout declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
