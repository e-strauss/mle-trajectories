import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection


class DropConstantColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns[X.nunique() > 1]
        return self

    def transform(self, X):
        return X[self.columns_]


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        if X.shape[1] == 0:
            self.columns_ = X.columns
            return self

        # Match the original's tuple keys and keep the first occurrence.
        # Transposing and calling duplicated() would compare NaNs differently.
        signatures = X.apply(lambda col: tuple(col.values), result_type="reduce")
        first_name = dict(zip(reversed(signatures.tolist()), reversed(X.columns)))
        first_for_each = signatures.map(first_name.__getitem__)
        self.columns_ = X.columns[first_for_each.to_numpy() == X.columns.to_numpy()]
        return self

    def transform(self, X):
        return X[self.columns_]


class AdaptiveProjection(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, skip_on_error=False):
        self.estimator = estimator
        self.prefix = prefix
        self.skip_on_error = skip_on_error

    def _fit_projection(self, X, use_fit_transform):
        self.estimator_ = None
        width = X.shape[1]
        if width == 0:
            return pd.DataFrame(index=X.index)

        # The original component count depends on the retained numeric width.
        # Resolve it at fit time, after this fold's column filtering.
        n_components = min(10, max(2, width - 1)) if width > 1 else 1
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            if use_fit_transform:
                values = estimator.fit_transform(X)
            else:
                estimator.fit(X)
        except Exception:
            if not self.skip_on_error:
                raise
            return pd.DataFrame(index=X.index)

        self.estimator_ = estimator
        if use_fit_transform:
            return self._to_frame(values, X.index)

    def _to_frame(self, values, index):
        columns = self.prefix + pd.RangeIndex(values.shape[1]).astype(str)
        return pd.DataFrame(values, index=index, columns=columns)

    def fit(self, X, y=None):
        self._fit_projection(X, use_fit_transform=False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit_projection(X, use_fit_transform=True)

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return self._to_frame(self.estimator_.transform(X), X.index)


class CategoryCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, reference=None):
        self.counts_ = (
            reference.apply(pd.Series.value_counts, result_type="reduce")
            if X.shape[1]
            else pd.Series(dtype=object)
        )
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(lambda col: col.map(self.counts_[col.name]).fillna(0))


class CategoryLabels(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, reference=None):
        if X.shape[1] == 0:
            self.encoders_ = pd.Series(dtype=object)
        else:
            self.encoders_ = reference.apply(
                lambda col: LabelEncoder().fit(list(set(col))),
                result_type="reduce",
            )
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def _encode(self, col):
        classes = self.encoders_[col.name].classes_
        codes = pd.Series(np.arange(len(classes)), index=classes)
        values = pd.Series(np.asarray(col, dtype=classes.dtype), index=col.index)
        # A category present only in held-out rows has no fitted label code.
        return values.map(codes).fillna(-1)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(self._encode)


def blend_predictions(stack, cb, xgb_pred, mode):
    if mode == "fit":
        return None
    gbdt = 0.5 * cb + 0.5 * xgb_pred
    return 0.6 * stack + 0.4 * gbdt


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. test.csv remains an encoding reference because it affected
    #    the original validation features. Read it directly without the
    #    existence guard; omit test prediction and submission generation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_reference = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features and fit the original stacking model and boosters.
    #    Fit column selection, projections, and encoders without the scored
    #    rows. The category maps still use the original external test reference.
    numeric = X.select_dtypes(include=["number", "bool"])
    retained_num = numeric.skb.apply(DropConstantColumns(), no_wrap=True)
    retained_num = retained_num.skb.apply(DropDuplicateColumns(), no_wrap=True)
    clean_num = retained_num.fillna(0)

    row_stats = skrub.deferred(pd.DataFrame)(
        {
            "row_active_sum": clean_num.sum(axis=1),
            "row_active_mean": clean_num.mean(axis=1),
            "row_active_std": clean_num.std(axis=1),
        },
        index=clean_num.index,
    )
    row_stats = (clean_num.shape[1] > 0).skb.if_else(row_stats, clean_num)

    svd = clean_num.skb.apply(
        AdaptiveProjection(TruncatedSVD(random_state=42), "svd_"),
        no_wrap=True,
    )
    pca = clean_num.skb.apply(
        AdaptiveProjection(PCA(random_state=42), "pca_"),
        no_wrap=True,
    )
    ica = clean_num.skb.apply(
        AdaptiveProjection(
            FastICA(random_state=42, max_iter=1000, tol=1e-3),
            "ica_",
            skip_on_error=True,
        ),
        no_wrap=True,
    )
    grp = clean_num.skb.apply(
        AdaptiveProjection(GaussianRandomProjection(eps=0.1, random_state=42), "grp_"),
        no_wrap=True,
    )
    srp = clean_num.skb.apply(
        AdaptiveProjection(
            SparseRandomProjection(dense_output=True, random_state=42), "srp_"
        ),
        no_wrap=True,
    )

    cats = X.select_dtypes(exclude=["number", "bool"]).astype(str)
    reference = skrub.deferred(pd.concat)(
        [cats, test_reference[cats.columns].astype(str)], axis=0
    )
    frequencies = cats.skb.apply(
        CategoryCounts(),
        no_wrap=True,
        fit_transform_kwargs={"reference": reference},
    ).add_prefix("freq_")
    labels = cats.skb.apply(
        CategoryLabels(),
        no_wrap=True,
        fit_transform_kwargs={"reference": reference},
    )

    # Restore the original order of retained raw columns before appending the
    # engineered blocks, so the boosters see the same feature ordering.
    raw_features = skrub.deferred(pd.concat)([retained_num, labels], axis=1)
    raw_features = raw_features[X.columns[X.columns.isin(raw_features.columns)]]
    features = (
        skrub.deferred(pd.concat)(
            [raw_features, row_stats, svd, pca, ica, grp, srp, frequencies], axis=1
        )
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    linear_preprocessor = Pipeline([("scale", RobustScaler())])
    estimators = [
        (
            "lgb",
            lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.02,
                max_depth=3,
                num_leaves=7,
                colsample_bytree=0.6,
                subsample=0.8,
                reg_alpha=1.0,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1,
            ),
        ),
        (
            "xgb",
            xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.01,
                max_depth=3,
                colsample_bytree=0.7,
                subsample=0.75,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=42,
                tree_method="hist",
                verbosity=0,
            ),
        ),
        (
            "cb",
            CatBoostRegressor(
                iterations=600,
                learning_rate=0.02,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=42,
                verbose=False,
            ),
        ),
        (
            "krr",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5)),
                ]
            ),
        ),
        (
            "huber",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000)),
                ]
            ),
        ),
        (
            "bayesian_ridge",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    (
                        "model",
                        BayesianRidge(
                            max_iter=1000,
                            alpha_1=1e-6,
                            alpha_2=1e-6,
                            lambda_1=1e-6,
                            lambda_2=1e-6,
                        ),
                    ),
                ]
            ),
        ),
    ]

    stack_pred = features.skb.apply(StackingRegressor(
            estimators=estimators,
            final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
            cv=5,
            n_jobs=-1,
            passthrough=False,
        ), y=y)
    cb_pred = features.skb.apply(
        CatBoostRegressor(
            iterations=800,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            verbose=False,
        ),
        y=y,
    )
    xgb_pred = features.skb.apply(
        xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.01,
            max_depth=3,
            colsample_bytree=0.7,
            subsample=0.75,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            verbosity=0,
        ),
        y=y,
    )
    pred = stack_pred.skb.apply_func(
        blend_predictions, cb_pred, xgb_pred, skrub.eval_mode()
    )

    # 4. Score the blended predictions once on the hold-out defined above.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
