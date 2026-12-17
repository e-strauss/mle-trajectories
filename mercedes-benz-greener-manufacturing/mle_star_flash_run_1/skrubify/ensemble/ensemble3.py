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
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


N_OOF_FOLDS = 5


class DropDuplicateNumeric(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # Match the original tuple comparison before filling missing values.
        seen = set()
        self.columns_ = []
        for name, column in X.items():
            values = tuple(column.values)
            if values not in seen:
                seen.add(values)
                self.columns_.append(name)
        return self

    def transform(self, X):
        return X[self.columns_]


class WidthAdjustedDecomposition(TransformerMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def _make_estimator(self, X):
        # The source specifies a cap of 10, not the post-pruning width.
        # Resolve the original component-count formula on the training frame.
        n_components = min(self.estimator.n_components, max(2, X.shape[1] - 1))
        return (
            clone(self.estimator)
            .set_params(n_components=n_components)
            .set_output(transform="pandas")
        )

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X).fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        return self.estimator_.fit_transform(X)

    def transform(self, X):
        return self.estimator_.transform(X)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    @staticmethod
    def _long(X):
        # Positional keys keep categories from different columns separate.
        return X.set_axis(pd.RangeIndex(X.shape[1]), axis=1).melt()

    def fit(self, X, y=None):
        self.counts_ = self._long(X).value_counts(sort=False)
        return self

    def transform(self, X):
        keys = pd.MultiIndex.from_frame(self._long(X))
        values = self.counts_.reindex(keys, fill_value=0).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape, order="F"),
            index=X.index,
            columns=X.columns,
        )


class OptionalCategoricalEncoder(TransformerMixin, BaseEstimator):
    """Preserve the source's zero-column branch when no categoricals exist."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None):
        self.estimator_ = (
            clone(self.estimator).set_output(transform="pandas").fit(X)
            if X.shape[1]
            else None
        )
        return self

    def transform(self, X):
        if self.estimator_ is None:
            return X
        return self.estimator_.transform(X)


class GetOOFFolds(TransformerMixin, BaseEstimator):
    """Route training rows to their OOF model and scored rows to all five models."""

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        splitter = KFold(n_splits=N_OOF_FOLDS, shuffle=True, random_state=42)
        return [
            {"train": tr, "eval": va, "y": y.iloc[tr], "divisor": 1}
            for tr, va in splitter.split(X, y)
        ]

    def transform(self, X):
        return [
            {
                "train": slice(None),
                "eval": slice(None),
                "y": None,
                "divisor": N_OOF_FOLDS,
            }
            for _ in range(N_OOF_FOLDS)
        ]


class HierarchicalBlend(RegressorMixin, BaseEstimator):
    @staticmethod
    def _optimize(pred_matrix, y):
        n_models = pred_matrix.shape[1]
        initial = np.ones(n_models) / n_models

        def loss(weights):
            return np.mean((y - np.dot(pred_matrix, weights)) ** 2)

        result = minimize(
            loss,
            initial,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        return result.x if result.success else initial

    def fit(self, X, y):
        values = np.asarray(X)
        target = np.asarray(y)
        tree, linear = values[:, :3], values[:, 3:]
        self.tree_weights_ = self._optimize(tree, target)
        self.linear_weights_ = self._optimize(linear, target)
        self.family_weights_ = self._optimize(self._family_predictions(values), target)
        return self

    def _family_predictions(self, X):
        return np.column_stack(
            [
                np.dot(X[:, :3], self.tree_weights_),
                np.dot(X[:, 3:], self.linear_weights_),
            ]
        )

    def predict(self, X):
        return np.dot(self._family_predictions(np.asarray(X)), self.family_weights_)


class TargetBounds(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        values = np.asarray(y)
        self.lower_ = np.min(values)
        self.upper_ = np.max(values)
        return self

    def transform(self, X):
        return {"tx": self}

    def clip(self, predictions):
        return np.clip(predictions, self.lower_, self.upper_)


def combine_and_clip(hierarchical, ridge, bounds, mode):
    if mode == "fit":
        return None
    return bounds.clip(0.60 * hierarchical + 0.40 * ridge)


def numeric_design(frame):
    # Use unique positional names, matching the original array column order.
    names = frame.columns.size.skb.apply_func(pd.RangeIndex).astype(str)
    return frame.set_axis(names, axis=1).astype(np.float32)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Test input and submission
    # output are omitted because neither contributes to the validation score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the single scored
    # holdout. The five inner folds generate OOF predictions, not CV scores.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the two representations on the outer training rows, before the
    # inner OOF splits, as in the source. Freeze column selection at fit time.
    num = X.skb.select(
        s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype) and col.nunique() > 1)
    )
    num = (
        num.skb.apply(DropDuplicateNumeric(), no_wrap=True)
        .fillna(0)
        .astype(np.float32)
    )
    cat = X.skb.select(
        s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    ).astype(str)

    stats = num[[]].assign(
        active_sum=num.sum(axis=1),
        active_mean=num.mean(axis=1),
        active_std=num.std(axis=1),
    )
    pca = num.skb.apply(
        WidthAdjustedDecomposition(PCA(n_components=10, random_state=42)),
        no_wrap=True,
    )
    svd = num.skb.apply(
        WidthAdjustedDecomposition(TruncatedSVD(n_components=10, random_state=42)),
        no_wrap=True,
    )
    ica = num.skb.apply(
        WidthAdjustedDecomposition(
            FastICA(n_components=10, random_state=42, max_iter=1000, tol=1e-3)
        ),
        no_wrap=True,
    )
    grp = num.skb.apply(
        WidthAdjustedDecomposition(
            GaussianRandomProjection(n_components=10, random_state=42)
        ),
        no_wrap=True,
    )
    srp = num.skb.apply(
        WidthAdjustedDecomposition(
            SparseRandomProjection(n_components=10, random_state=42)
        ),
        no_wrap=True,
    )

    frequency = cat.skb.apply(FrequencyEncoder(), no_wrap=True)
    ordinal = cat.skb.apply(
        OptionalCategoricalEncoder(
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        ),
        no_wrap=True,
    )
    one_hot = cat.skb.apply(
        OptionalCategoricalEncoder(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ),
        no_wrap=True,
    )

    concat = skrub.deferred(pd.concat)
    tree = numeric_design(
        concat([num, ordinal, frequency, stats, pca, svd, ica, grp, srp], axis=1)
    )
    dense = concat([num, stats, pca, svd, ica, grp, srp], axis=1)
    scaled = dense.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )
    linear = numeric_design(concat([one_hot, scaled], axis=1))

    # Unroll the original inner KFold into bare model nodes. During fit, each
    # branch supplies only its held-out rows; during prediction, each branch
    # supplies one fifth of its predictions on every outer validation row.
    folds = X.skb.apply(GetOOFFolds(), y=y, no_wrap=True)
    base_models = {
        "xgb": (
            tree,
            xgb.XGBRegressor(
                n_estimators=400,
                learning_rate=0.015,
                max_depth=3,
                colsample_bytree=0.6,
                subsample=0.8,
                reg_alpha=2.0,
                reg_lambda=3.0,
                tree_method="hist",
                random_state=42,
                verbosity=0,
            ),
        ),
        "lgb": (
            tree,
            lgb.LGBMRegressor(
                n_estimators=350,
                learning_rate=0.018,
                max_depth=3,
                num_leaves=7,
                colsample_bytree=0.6,
                subsample=0.8,
                reg_alpha=1.5,
                reg_lambda=2.0,
                random_state=42,
                verbose=-1,
            ),
        ),
        "cb": (
            tree,
            CatBoostRegressor(
                iterations=550,
                learning_rate=0.02,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=42,
                verbose=False,
            ),
        ),
        "krr": (
            linear,
            KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
        ),
        "huber": (
            linear,
            HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
        ),
        "bayesian_ridge": (
            linear,
            BayesianRidge(
                max_iter=1000,
                alpha_1=1e-6,
                alpha_2=1e-6,
                lambda_1=1e-6,
                lambda_2=1e-6,
            ),
        ),
        "elasticnet": (
            linear,
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99],
                cv=5,
                max_iter=2000,
                random_state=42,
            ),
        ),
    }

    fold_frames = []
    for fold_number in range(N_OOF_FOLDS):
        fold = folds[fold_number]
        train_rows = fold["train"]
        eval_rows = fold["eval"]
        y_fit = fold.get("y", y)
        streams = {}
        for name, (features, estimator) in base_models.items():
            X_fit = features.iloc[train_rows]
            X_eval = features.iloc[eval_rows]
            node = X_fit.skb.apply(clone(estimator), y=y_fit)
            values = node.skb.applied_estimator.predict(X_eval)
            streams[name] = (values / fold["divisor"]).astype(np.float64)
        fold_frames.append(X.iloc[eval_rows][[]].assign(**streams))

    # Index-aligned addition assembles disjoint OOF rows during fit and sums
    # the five contributions per row during prediction.
    meta_features = fold_frames[0]
    for fold_frame in fold_frames[1:]:
        meta_features = meta_features.add(fold_frame, fill_value=0.0)
    meta_features = meta_features.reindex(index=X.index)[list(base_models)]

    hierarchical = meta_features.skb.apply(HierarchicalBlend(), y=y)
    ridge = meta_features.skb.apply(
        RidgeCV(alphas=np.logspace(-2, 4, 30), cv=5),
        y=y,
    )
    bounds = X.skb.apply(TargetBounds(), y=y, no_wrap=True)
    pred = hierarchical.skb.apply_func(
        combine_and_clip, ridge, bounds["tx"], skrub.eval_mode()
    )

    # 4. Score R² on the original holdout; mark_as_X supplies the splitter.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
