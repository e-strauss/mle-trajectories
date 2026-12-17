import numpy as np
import pandas as pd
import skrub
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s
from xgboost import XGBRegressor


N_SPLITS = 5


class GetXY(TransformerMixin, BaseEstimator):
    """Provide a shared inner hold-out for early stopping and blend fitting."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return {
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class SortedLabelCodes(TransformerMixin, BaseEstimator):
    """Use LabelEncoder's sorted codes independently for each string column."""

    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.int64,
            ).set_output(transform="pandas").fit(X)
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X
        return self.encoder_.transform(X)


class BinaryDecomposition(TransformerMixin, BaseEstimator):
    """Fit one decomposer with the original component rule and output names."""

    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _configure(self, X):
        n_components = min(10, X.shape[1])
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]
        self.estimator_ = (
            clone(self.estimator).set_params(n_components=n_components)
            if n_components
            else None
        )

    def fit(self, X, y=None):
        self._configure(X)
        if self.estimator_ is not None:
            self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self._configure(X)
        if self.estimator_ is None:
            return X
        return pd.DataFrame(
            self.estimator_.fit_transform(X), index=X.index, columns=self.columns_
        )

    def transform(self, X):
        if self.estimator_ is None:
            return X
        return pd.DataFrame(
            self.estimator_.transform(X), index=X.index, columns=self.columns_
        )


class SmoothedTargetMeans(TransformerMixin, BaseEstimator):
    """Use the training category means on both training and held-out rows."""

    def __init__(self, smooth_weight=10.0):
        self.smooth_weight = smooth_weight

    @staticmethod
    def _long_codes(X):
        return X.rename_axis(index="row", columns="feature").stack()

    def fit(self, X, y):
        self.global_mean_ = np.mean(np.asarray(y))
        if X.shape[1]:
            codes = self._long_codes(X).rename("category").reset_index()
            targets = pd.Series(np.asarray(y), index=X.index)
            stats = (
                codes.assign(target=codes["row"].map(targets))
                .groupby(["feature", "category"])["target"]
                .agg(["count", "mean"])
            )
            self.means_ = (
                stats["count"] * stats["mean"]
                + self.smooth_weight * self.global_mean_
            ) / (stats["count"] + self.smooth_weight)
        return self

    def transform(self, X):
        if not X.shape[1]:
            return X
        codes = self._long_codes(X)
        keys = pd.MultiIndex.from_arrays(
            [codes.index.get_level_values("feature"), codes.to_numpy()],
            names=["feature", "category"],
        )
        values = self.means_.reindex(keys).fillna(self.global_mean_)
        encoded = pd.Series(values.to_numpy(), index=codes.index).unstack("feature")
        return encoded.reindex(index=X.index, columns=X.columns).add_suffix("_te")


class SimplexR2Blend(RegressorMixin, BaseEstimator):
    """Fit the original nonnegative, sum-to-one SLSQP blend."""

    def fit(self, X, y):
        matrix = np.asarray(X)
        n_models = matrix.shape[1]

        def loss(weights):
            return -r2_score(y, matrix @ weights)

        result = minimize(
            loss,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights_


def decomposition_pair(X_fit, X_eval, estimator, prefix):
    fit_node = X_fit.skb.apply(
        BinaryDecomposition(estimator=estimator, prefix=prefix), no_wrap=True
    )
    eval_node = fit_node.skb.applied_estimator.transform(X_eval)
    return fit_node, eval_node


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Test loading, test predictions, and submission output are
    # omitted because they do not contribute to the validation score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and the design matrix.
    y = data["y"].skb.mark_as_y()
    raw_features = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. The original early-stopped on the scored rows and
    # fitted blend weights on the same OOF rows it scored. Use an inner 80/20
    # split instead. Category codes, binary-column selection, decompositions,
    # target means (including their prior), and scaling learn from the inner
    # fitting rows only; the codebooks no longer use the external test table.
    X_y = raw_features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    numeric = s.filter(pd.api.types.is_numeric_dtype)
    numeric_fit_raw = X_fit.skb.select(numeric)
    categorical_fit_raw = X_fit.skb.drop(numeric)
    categorical_cols = categorical_fit_raw.columns
    numeric_eval_raw = X_eval[numeric_fit_raw.columns]
    categorical_eval_raw = X_eval[categorical_cols]

    # Keep the original CSV NaN-to-"nan" string conversion on pandas versions
    # whose astype(str) would otherwise keep missing values as missing.
    categorical_fit = categorical_fit_raw.astype(object).fillna("nan").astype(str)
    categorical_eval = categorical_eval_raw.astype(object).fillna("nan").astype(str)
    cb_fit = numeric_fit_raw.skb.concat([categorical_fit], axis=1).reindex(
        columns=X_fit.columns
    )
    cb_eval = numeric_eval_raw.skb.concat([categorical_eval], axis=1).reindex(
        columns=X_fit.columns
    )

    codes_fit = categorical_fit.skb.apply(SortedLabelCodes(), no_wrap=True)
    codes_eval = codes_fit.skb.applied_estimator.transform(categorical_eval)
    te_fit = codes_fit.skb.apply(
        SmoothedTargetMeans(smooth_weight=10.0), y=y_fit, no_wrap=True
    )
    te_eval = te_fit.skb.applied_estimator.transform(codes_eval)

    numeric_fit = numeric_fit_raw.apply(pd.to_numeric, errors="coerce").fillna(0)
    numeric_eval = numeric_eval_raw.apply(pd.to_numeric, errors="coerce").fillna(0)
    binary_fit = numeric_fit.skb.select(s.filter(lambda col: col.nunique() <= 2))
    binary_eval = numeric_eval[binary_fit.columns]

    pca_fit, pca_eval = decomposition_pair(
        binary_fit, binary_eval, PCA(random_state=42), "pca"
    )
    ica_fit, ica_eval = decomposition_pair(
        binary_fit, binary_eval, FastICA(random_state=42, max_iter=1000), "ica"
    )
    tsvd_fit, tsvd_eval = decomposition_pair(
        binary_fit, binary_eval, TruncatedSVD(random_state=42), "tsvd"
    )
    grp_fit, grp_eval = decomposition_pair(
        binary_fit, binary_eval, GaussianRandomProjection(random_state=42), "grp"
    )
    srp_fit, srp_eval = decomposition_pair(
        binary_fit,
        binary_eval,
        SparseRandomProjection(random_state=42, dense_output=True),
        "srp",
    )

    # The numeric models drop the categorical codes themselves, but keep their
    # target encodings after all five decomposition blocks.
    xgb_fit = numeric_fit.skb.concat(
        [pca_fit, ica_fit, tsvd_fit, grp_fit, srp_fit, te_fit], axis=1
    )
    xgb_eval = numeric_eval.skb.concat(
        [pca_eval, ica_eval, tsvd_eval, grp_eval, srp_eval, te_eval], axis=1
    )
    linear_fit = xgb_fit.fillna(0).skb.apply(
        StandardScaler().set_output(transform="pandas"), no_wrap=True
    )
    linear_eval = linear_fit.skb.applied_estimator.transform(xgb_eval.fillna(0))

    def build_fold_prediction(seed):
        cb_node = cb_fit.skb.apply(
            CatBoostRegressor(
                iterations=1500,
                learning_rate=0.015,
                depth=3,
                l2_leaf_reg=6.0,
                subsample=0.8,
                random_seed=seed,
                eval_metric="RMSE",
                verbose=False,
            ),
            y=y_fit,
            fit_kwargs={
                "cat_features": categorical_cols.tolist(),
                "eval_set": (cb_eval, y_val),
                "early_stopping_rounds": 50,
                "verbose": False,
            },
        )
        xgb_node = xgb_fit.skb.apply(
            XGBRegressor(
                n_estimators=1500,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.01,
                max_depth=2,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=3.0,
                reg_lambda=8.0,
                random_state=seed,
                tree_method="hist",
                early_stopping_rounds=50,
            ),
            y=y_fit,
            fit_kwargs={
                "eval_set": [(xgb_fit, y_fit), (xgb_eval, y_val)],
                "verbose": False,
            },
        )
        lasso_node = linear_fit.skb.apply(
            Lasso(alpha=0.05, max_iter=2000, random_state=seed), y=y_fit
        )
        ridge_node = linear_fit.skb.apply(
            Ridge(alpha=10.0, random_state=seed), y=y_fit
        )
        enet_node = linear_fit.skb.apply(
            ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=seed),
            y=y_fit,
        )

        xgb_estimator = xgb_node.skb.applied_estimator
        # Native Booster.predict used all retained trees, whereas the sklearn
        # API otherwise defaults to the best iteration after early stopping.
        n_rounds = xgb_estimator.get_booster().num_boosted_rounds()
        return X_eval[[]].assign(
            cb=cb_node.skb.applied_estimator.predict(cb_eval),
            xgb=xgb_estimator.predict(xgb_eval, iteration_range=(0, n_rounds)),
            lasso=lasso_node.skb.applied_estimator.predict(linear_eval),
            ridge=ridge_node.skb.applied_estimator.predict(linear_eval),
            enet=enet_node.skb.applied_estimator.predict(linear_eval),
        )

    blend_features = build_fold_prediction(42)
    pred = blend_features.skb.apply(SimplexR2Blend(), y=y_val)

    # 4. Score held-out rows with R². Grid search reports mean fold R², not the
    # original pooled OOF R² computed after fitting weights on those same rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
