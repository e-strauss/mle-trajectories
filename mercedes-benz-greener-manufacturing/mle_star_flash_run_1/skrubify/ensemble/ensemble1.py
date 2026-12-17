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
from sklearn.linear_model import BayesianRidge, HuberRegressor
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.utils import _safe_indexing
from skrub import selectors as s


def is_numeric(column):
    return pd.api.types.is_numeric_dtype(column)


class DropDuplicateNumeric(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        seen = set()
        self.columns_ = []
        for name, column in X.items():
            if is_numeric(column):
                # Match the original tuple comparison, including its NaN behavior.
                key = tuple(column.values)
                if key in seen:
                    continue
                seen.add(key)
            self.columns_.append(name)
        return self

    def transform(self, X):
        return X[self.columns_]


class ComponentFeatures(TransformerMixin, BaseEstimator):
    """Fit one decomposition or projection and name its output columns."""

    def __init__(self, estimator, prefix, optional=False):
        self.estimator = estimator
        self.prefix = prefix
        self.optional = optional

    def _frame(self, values, index):
        columns = [f"{self.prefix}_{i}" for i in range(values.shape[1])]
        return pd.DataFrame(values, index=index, columns=columns)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        if X.shape[1] == 0:
            return X.iloc[:, :0]
        n_comp = min(10, max(2, X.shape[1] - 1))
        estimator = clone(self.estimator).set_params(n_components=n_comp)
        try:
            values = estimator.fit_transform(X.to_numpy())
        except Exception:
            if not self.optional:
                raise
            return X.iloc[:, :0]
        self.estimator_ = estimator
        return self._frame(values, X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return self._frame(self.estimator_.transform(X.to_numpy()), X.index)


class FrequencyFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.counts_ = {name: column.value_counts() for name, column in X.items()}
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"freq_{name}": X[name].map(counts).fillna(0)
                for name, counts in self.counts_.items()
            },
            index=X.index,
        )


class TrainLabelCodes(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.levels_ = {
            name: pd.Index(LabelEncoder().fit(column.unique()).classes_)
            for name, column in X.items()
        }
        return self

    def transform(self, X):
        # Sorted LabelEncoder codes for known categories, -1 for unseen ones.
        return pd.DataFrame(
            {name: levels.get_indexer(X[name]) for name, levels in self.levels_.items()},
            index=X.index,
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Expose the inner training and OOF row selections for the bare models."""

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y=None, *, X_linear=None):
        return self

    def fit_transform(self, X, y, *, X_linear):
        cv = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        folds = tuple(
            {
                "X": X.iloc[fit_idx],
                "X_linear": X_linear.iloc[fit_idx],
                "y": _safe_indexing(y, fit_idx),
                "X_eval": X.iloc[oof_idx],
                "X_linear_eval": X_linear.iloc[oof_idx],
            }
            for fit_idx, oof_idx in cv.split(X)
        )
        return {"folds": folds, "divisor": 1}

    def transform(self, X, *, X_linear):
        folds = tuple(
            {
                "X": X,
                "X_linear": X_linear,
                "y": None,
                "X_eval": X,
                "X_linear_eval": X_linear,
            }
            for _ in range(self.n_splits)
        )
        return {"folds": folds, "divisor": self.n_splits}


class SimplexBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        oof_preds = np.asarray(X)
        y_train = np.asarray(y)
        num_models = oof_preds.shape[1]

        def loss_func(weights):
            return np.mean((y_train - np.dot(oof_preds, weights)) ** 2)

        result = minimize(
            loss_func,
            np.ones(num_models) / num_models,
            method="SLSQP",
            bounds=[(0, 1)] * num_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x
        return self

    def predict(self, X):
        predictions = np.asarray(X)
        meta_pred = np.dot(predictions, self.weights_)
        simple_blend = 0.5 * predictions[:, 0] + 0.5 * predictions[:, 1]
        return 0.75 * meta_pred + 0.25 * simple_blend


def record_base_predictions(fold, y, divisor, seed):
    """Record six model fits; y contains unchanged labels for the fit rows."""
    X_fit = fold["X"]
    X_eval = fold["X_eval"]
    X_lin_fit = fold["X_linear"].to_numpy()
    X_lin_eval = fold["X_linear_eval"].to_numpy()

    xgb_node = X_fit.skb.apply(
        xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.015,
            max_depth=3,
            colsample_bytree=0.6,
            subsample=0.8,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            tree_method="hist",
            verbosity=0,
        ),
        y=y,
    )
    cb_node = X_fit.skb.apply(
        CatBoostRegressor(
            iterations=500,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=seed,
            verbose=False,
        ),
        y=y,
    )
    lgb_node = X_fit.skb.apply(
        lgb.LGBMRegressor(
            n_estimators=350,
            learning_rate=0.02,
            max_depth=3,
            num_leaves=7,
            colsample_bytree=0.6,
            subsample=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
        ),
        y=y,
    )
    krr_node = X_lin_fit.skb.apply(
        KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
        y=y,
    )
    br_node = X_lin_fit.skb.apply(
        BayesianRidge(
            max_iter=1000,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
        ),
        y=y,
    )
    huber_node = X_lin_fit.skb.apply(
        HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
        y=y,
    )

    return X_eval[[]].assign(
        xgb=xgb_node.skb.applied_estimator.predict(X_eval) / divisor,
        catboost=cb_node.skb.applied_estimator.predict(X_eval) / divisor,
        lightgbm=lgb_node.skb.applied_estimator.predict(X_eval) / divisor,
        kernel_ridge=krr_node.skb.applied_estimator.predict(X_lin_eval) / divisor,
        bayesian_ridge=br_node.skb.applied_estimator.predict(X_lin_eval) / divisor,
        huber=huber_node.skb.applied_estimator.predict(X_lin_eval) / divisor,
    ).astype(np.float64)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read. Omit the optional test-file
    #    check, test predictions, and submission because they do not score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare data — mark the raw target and reproduce the single 80/20
    #    hold-out. The five inner folds train the ensemble, not the outer score.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Feature engineering and modeling. Fit shared preprocessing on the
    #    outer training partition before generating the five inner OOF blocks.
    cleaned = X.skb.drop(
        s.filter(lambda col: is_numeric(col) and col.nunique() <= 1)
    )
    cleaned = cleaned.skb.apply(DropDuplicateNumeric(), no_wrap=True)
    raw_numeric = cleaned.skb.select(s.filter(is_numeric))
    numeric = raw_numeric.fillna(0)
    categorical = cleaned.skb.select(~s.filter(is_numeric)).astype(str)

    concat = skrub.deferred(pd.concat)
    values = numeric.to_numpy()
    empty = cleaned[[]]
    row_stats = (numeric.shape[1] > 0).skb.if_else(
        empty.assign(
            row_active_sum=values.skb.apply_func(np.sum, axis=1),
            row_active_mean=values.skb.apply_func(np.mean, axis=1),
            row_active_std=values.skb.apply_func(np.std, axis=1),
        ),
        empty,
    )

    # The component count depends on the number of columns surviving pruning.
    # Resolve it when fitting each component block, without inspecting the CSV
    # at import time. As in the original, skip the blocks if there are no inputs.
    pca = numeric.skb.apply(
        ComponentFeatures(PCA(random_state=42), "pca"), no_wrap=True
    )
    svd = numeric.skb.apply(
        ComponentFeatures(TruncatedSVD(random_state=42), "svd"), no_wrap=True
    )
    ica = numeric.skb.apply(
        ComponentFeatures(
            FastICA(random_state=42, max_iter=1000, tol=1e-3), "ica", optional=True
        ),
        no_wrap=True,
    )
    grp = numeric.skb.apply(
        ComponentFeatures(GaussianRandomProjection(eps=0.1, random_state=42), "grp"),
        no_wrap=True,
    )
    srp = numeric.skb.apply(
        ComponentFeatures(
            SparseRandomProjection(dense_output=True, random_state=42), "srp"
        ),
        no_wrap=True,
    )
    frequencies = categorical.skb.apply(FrequencyFeatures(), no_wrap=True)

    # Fit label codes on training categories only; the original leaked
    # validation and optional test categories into this vocabulary.
    label_codes = categorical.skb.apply(TrainLabelCodes(), no_wrap=True)
    tree_raw = concat([raw_numeric, label_codes], axis=1).reindex(
        columns=cleaned.columns
    )
    X_tree = (
        concat([tree_raw, row_stats, pca, svd, ica, grp, srp, frequencies], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    one_hot = (categorical.shape[1] > 0).skb.if_else(
        categorical.skb.apply(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
                transform="pandas"
            ),
            no_wrap=True,
        ),
        empty,
    )
    scaled = X_tree.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )
    X_linear = concat([one_hot, scaled], axis=1).astype(np.float32)

    inner = X_tree.skb.apply(
        GetXY(n_splits=5, random_state=42),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"X_linear": X_linear},
        transform_kwargs={"X_linear": X_linear},
    )

    # Each model sees the raw target restricted to its inner training rows.
    # Each row contributes one OOF prediction per model family at blend fit
    # time; on the hold-out, each of the five inner models contributes 1/5.
    meta_features = None
    for fold_number in range(5):
        fold = inner["folds"][fold_number]
        fold_predictions = record_base_predictions(
            fold, fold["y"], inner["divisor"], seed=42 + fold_number
        )
        if meta_features is None:
            meta_features = fold_predictions
        else:
            meta_features = meta_features.add(fold_predictions, fill_value=0.0)

    # Restore the marked target's row order after assembling the OOF blocks.
    # The blend fits directly on the raw marked target, with no target transform.
    meta_features = meta_features.reindex(index=X_tree.index)
    pred = meta_features.skb.apply(SimplexBlend(), y=y)

    # 4. Score R² on the outer hold-out using the splitter on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
