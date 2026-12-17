from itertools import islice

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
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s

SEED = 42
N_INNER_FOLDS = 5


class DropDuplicateNumeric(TransformerMixin, BaseEstimator):
    """Keep the first numeric column for each tuple of training values."""

    def fit(self, X, y=None):
        seen = set()
        self.columns_ = []
        for name in X.columns:
            if pd.api.types.is_numeric_dtype(X[name]):
                values = tuple(X[name].values)
                if values in seen:
                    continue
                seen.add(values)
            self.columns_.append(name)
        return self

    def transform(self, X):
        return X[self.columns_]


class NamedEmbedding(TransformerMixin, BaseEstimator):
    """Fit one embedding at the component count allowed by the cleaned schema."""

    def __init__(self, estimator, prefix, skip_on_error=False):
        self.estimator = estimator
        self.prefix = prefix
        self.skip_on_error = skip_on_error

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        width = X.shape[1]
        if width == 0:
            return X.iloc[:, :0]

        # The original caps the count at 10, but the actual count depends on
        # how many numeric columns survive the fitted filters.
        n_components = min(10, max(2, width - 1)) if width > 1 else 1
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            values = estimator.fit_transform(X)
        except Exception:
            if not self.skip_on_error:
                raise
            return X.iloc[:, :0]

        self.estimator_ = estimator
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        values = self.estimator_.transform(X)
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)


class CategoryCounts(TransformerMixin, BaseEstimator):
    """Learn independent value counts for the stringified categorical columns."""

    @staticmethod
    def _long(X):
        # Use positional row/column keys so the long representation is in
        # row-major order regardless of the input frame's index.
        return X.set_axis(range(len(X))).set_axis(
            range(X.shape[1]), axis=1
        ).stack(future_stack=True)

    def fit(self, X, y=None):
        long = self._long(X)
        keys = pd.MultiIndex.from_arrays(
            [long.index.get_level_values(1), long], names=["column", "value"]
        )
        self.counts_ = pd.Series(1, index=keys).groupby(
            level=[0, 1], sort=False
        ).sum()
        return self

    def transform(self, X):
        long = self._long(X)
        keys = pd.MultiIndex.from_arrays(
            [long.index.get_level_values(1), long], names=["column", "value"]
        )
        values = self.counts_.reindex(keys, fill_value=0).to_numpy().reshape(X.shape)
        return pd.DataFrame(values, index=X.index, columns=X.columns).add_prefix(
            "freq_"
        )


class SortedCategoryCodes(TransformerMixin, BaseEstimator):
    """Match per-column LabelEncoder codes for seen levels; use -1 for unseen."""

    def fit(self, X, y=None):
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        ).fit(X)
        # If pandas preserves a missing value when casting to str, LabelEncoder
        # gives it the last fitted code rather than a separate missing code.
        self.last_codes_ = np.fromiter(
            (len(levels) - 1 for levels in self.encoder_.categories_),
            dtype=np.int64,
        )
        return self

    def transform(self, X):
        codes = self.encoder_.transform(X)
        codes = np.where(codes == -2, self.last_codes_, codes)
        return pd.DataFrame(codes, index=X.index, columns=X.columns)


class GetXY(TransformerMixin, BaseEstimator):
    """Expose one original inner KFold split within the outer training rows."""

    def __init__(self, fold):
        self.fold = fold

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        cv = KFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
        train, valid = next(islice(cv.split(X, y), self.fold, None))
        return {
            "X": X.iloc[train],
            "y": y.iloc[train],
            "X_eval": X.iloc[valid],
            "fit_index": X.index[train],
            "eval_index": X.index[valid],
            "divisor": 1,
        }

    def transform(self, X):
        return {
            "X": X,
            "y": None,
            "X_eval": X,
            "fit_index": X.index,
            "eval_index": X.index,
            "divisor": N_INNER_FOLDS,
        }


class SimplexBlend(RegressorMixin, BaseEstimator):
    """Fit the original bounded SLSQP blend on out-of-fold predictions."""

    def fit(self, X, y):
        preds = np.asarray(X)
        target = np.asarray(y)
        n_models = preds.shape[1]
        initial = np.ones(n_models) / n_models

        def loss(weights):
            return np.mean((target - preds @ weights) ** 2)

        result = minimize(
            loss,
            initial,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x if result.success else initial
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights_


class TargetBounds(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        target = np.asarray(y)
        self.bounds_ = (target.min(), target.max())
        return self

    def transform(self, X):
        return self.bounds_


def combine_and_clip(ridge_pred, blend_pred, bounds, mode):
    if mode == "fit":
        return None
    return np.clip(0.70 * ridge_pred + 0.30 * blend_pred, *bounds)


def record_base_fold(X_tree, X_linear, y, fold):
    """Build six bare model nodes for one inner fold, without fitting them."""
    parts = X_tree.skb.apply(GetXY(fold), y=y, no_wrap=True)
    y_fit = parts.get("y", y)
    tree_fit, tree_eval = parts["X"], parts["X_eval"]
    linear_fit = X_linear.loc[parts["fit_index"]]
    linear_eval = X_linear.loc[parts["eval_index"]]
    seed = SEED + fold

    xgb_node = tree_fit.skb.apply(
        xgb.XGBRegressor(
            n_estimators=350,
            learning_rate=0.015,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            tree_method="hist",
            verbosity=0,
        ),
        y=y_fit,
    )
    cb_node = tree_fit.skb.apply(
        CatBoostRegressor(
            iterations=500,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=seed,
            verbose=False,
        ),
        y=y_fit,
    )
    lgb_node = tree_fit.skb.apply(
        lgb.LGBMRegressor(
            n_estimators=300,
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
        y=y_fit,
    )
    kr_node = linear_fit.skb.apply(
        KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
        y=y_fit,
    )
    br_node = linear_fit.skb.apply(
        BayesianRidge(
            max_iter=1000,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
        ),
        y=y_fit,
    )
    hb_node = linear_fit.skb.apply(
        HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
        y=y_fit,
    )

    divisor = parts["divisor"]
    return tree_eval[[]].assign(
        xgb=xgb_node.skb.applied_estimator.predict(tree_eval) / divisor,
        catboost=cb_node.skb.applied_estimator.predict(tree_eval) / divisor,
        lightgbm=lgb_node.skb.applied_estimator.predict(tree_eval) / divisor,
        kernel_ridge=kr_node.skb.applied_estimator.predict(linear_eval) / divisor,
        bayesian_ridge=br_node.skb.applied_estimator.predict(linear_eval) / divisor,
        huber=hb_node.skb.applied_estimator.predict(linear_eval) / divisor,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read. Omit the optional test read,
    #    its existence guard, test predictions, and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — the reported score used one 80/20 holdout. The five
    #    inner folds are for building the stack, not five outer scores.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Learn feature filters, embeddings, and categorical
    #    vocabularies from the outer training rows only. The original fit these
    #    before the holdout and used test.csv for some categorical statistics.
    numeric = s.filter(pd.api.types.is_numeric_dtype)
    constant_numeric = numeric & s.filter(lambda col: col.nunique() <= 1)
    base = X.skb.drop(constant_numeric).skb.apply(
        DropDuplicateNumeric(), no_wrap=True
    )
    base_numeric = base.skb.select(numeric)
    clean_numeric = base_numeric.fillna(0).astype(np.float32)
    has_numeric = clean_numeric.shape[1] > 0

    row_stats = X[[]].assign(
        row_active_sum=clean_numeric.sum(axis=1),
        row_active_mean=clean_numeric.mean(axis=1),
        row_active_std=clean_numeric.std(axis=1),
    )
    row_stats = has_numeric.skb.if_else(row_stats, X[[]])

    pca = clean_numeric.skb.apply(
        NamedEmbedding(PCA(random_state=SEED), "pca_"), no_wrap=True
    )
    svd = clean_numeric.skb.apply(
        NamedEmbedding(TruncatedSVD(random_state=SEED), "svd_"), no_wrap=True
    )
    ica = clean_numeric.skb.apply(
        NamedEmbedding(
            FastICA(random_state=SEED, max_iter=1000, tol=1e-3),
            "ica_",
            skip_on_error=True,
        ),
        no_wrap=True,
    )
    grp = clean_numeric.skb.apply(
        NamedEmbedding(
            GaussianRandomProjection(eps=0.1, random_state=SEED), "grp_"
        ),
        no_wrap=True,
    )
    srp = clean_numeric.skb.apply(
        NamedEmbedding(
            SparseRandomProjection(random_state=SEED, dense_output=True), "srp_"
        ),
        no_wrap=True,
    )

    categorical = base.skb.select(~numeric).astype(str)
    has_categories = categorical.shape[1] > 0
    frequencies = has_categories.skb.if_else(
        categorical.skb.apply(CategoryCounts(), no_wrap=True), X[[]]
    )
    engineered = row_stats.skb.concat(
        [pca, svd, ica, grp, srp, frequencies], axis=1
    )

    # Tree space: keep the original base-column order. A category found only
    # in validation now receives -1 instead of entering the fitted vocabulary.
    category_codes = has_categories.skb.if_else(
        categorical.skb.apply(SortedCategoryCodes(), no_wrap=True), X[[]]
    )
    tree_base = base_numeric.skb.concat([category_codes], axis=1)[base.columns]
    X_tree = (
        tree_base.skb.concat([engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    # Linear space: one-hot columns first, then the unfilled numeric base,
    # then engineered columns. Fit the scaler on the outer training rows.
    one_hot = has_categories.skb.if_else(
        categorical.skb.apply(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
                transform="pandas"
            ),
            no_wrap=True,
        ),
        X[[]],
    )
    linear_raw = one_hot.skb.concat(
        [base_numeric, engineered], axis=1
    ).astype(np.float32)
    X_linear = linear_raw.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )

    # Preserve the original passthrough order: available PCA components first,
    # then row_active_sum.
    latent_pca = pca.skb.select(s.glob("pca_[012]"))
    latent_sum = row_stats.skb.select(s.glob("row_active_sum"))
    latent = latent_pca.skb.concat([latent_sum], axis=1)
    latent_scaled = latent.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )

    # Record the five inner branches. During fit their row indices are
    # disjoint, so addition assembles OOF predictions. During prediction all
    # five branches cover the holdout and contribute 1/5 each. Cast after each
    # addition to reproduce the original float32 accumulators.
    base_predictions = record_base_fold(X_tree, X_linear, y, 0).astype(np.float32)
    for fold in range(1, N_INNER_FOLDS):
        fold_predictions = record_base_fold(X_tree, X_linear, y, fold)
        base_predictions = base_predictions.add(
            fold_predictions, fill_value=0
        ).astype(np.float32)
    base_predictions = base_predictions.reindex(index=X.index)

    ridge_features = base_predictions.skb.concat([latent_scaled], axis=1)
    ridge_pred = ridge_features.skb.apply(
        RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5), y=y
    )
    blend_pred = base_predictions.skb.apply(SimplexBlend(), y=y)
    bounds = X.skb.apply(TargetBounds(), y=y, no_wrap=True)
    pred = ridge_pred.skb.apply_func(
        combine_and_clip, blend_pred, bounds, skrub.eval_mode()
    )

    # 4. Score — report R² on the original outer holdout.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
