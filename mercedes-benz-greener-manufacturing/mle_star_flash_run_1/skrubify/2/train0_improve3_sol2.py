import numpy as np
import pandas as pd
import skrub
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from skrub import selectors as s
from xgboost import XGBRegressor


N_SPLITS = 5
CV_SEED = 42
NAMED_CATEGORICALS = frozenset(
    ("X0", "X1", "X2", "X3", "X4", "X5", "X6", "X8", "cat_features")
)


def categorical_columns(X):
    # Reproduce the dtype checks on the original CatBoost-style frame, then
    # append any remaining columns from the original nonnumeric list.
    nonnumeric = X.columns[
        ~X.dtypes.map(pd.api.types.is_numeric_dtype).to_numpy()
    ]
    nonnumeric_set = set(nonnumeric)
    string_dtype = pd.Series([], dtype=object).astype(str).dtype

    selected = []
    for name, raw_dtype in X.dtypes.items():
        dtype = string_dtype if name in nonnumeric_set else raw_dtype
        if (
            dtype == "object"
            or (str(name).startswith("X") and dtype not in [np.number, int, float])
            or name in NAMED_CATEGORICALS
        ):
            selected.append(name)
    selected_set = set(selected)
    return selected + [name for name in nonnumeric if name not in selected_set]


class CategoricalLabels(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = categorical_columns(X)
        self.codes_ = {}
        for name in self.columns_:
            encoder = LabelEncoder().fit(X[name].astype(str))
            self.codes_[name] = dict(zip(encoder.classes_, range(len(encoder.classes_))))
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"{name}_le": X[name].astype(str).map(self.codes_[name])
                .fillna(-1).astype(np.int64)
                for name in self.columns_
            },
            index=X.index,
        )


class CategoricalFrequencies(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = categorical_columns(X)
        self.frequencies_ = {
            name: X[name].astype(str).value_counts(normalize=True).to_dict()
            for name in self.columns_
        }
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"{name}_freq": X[name].astype(str).map(self.frequencies_[name])
                .fillna(0).astype(float)
                for name in self.columns_
            },
            index=X.index,
        )


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.T.drop_duplicates().index.tolist()
        return self

    def transform(self, X):
        return X[self.columns_]


class CappedDecomposition(TransformerMixin, BaseEstimator):
    """Fit one decomposition with the original cap on component count."""

    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _initialize(self, X):
        n_components = min(10, X.shape[1])
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]

    def fit(self, X, y=None):
        self._initialize(X)
        self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        values = self.estimator_.fit_transform(X)
        return pd.DataFrame(values, columns=self.columns_, index=X.index)

    def transform(self, X):
        return pd.DataFrame(
            self.estimator_.transform(X), columns=self.columns_, index=X.index
        )


class GetXY(TransformerMixin, BaseEstimator):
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
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
        }


class ClippedR2Blend(RegressorMixin, BaseEstimator):
    def fit(self, X, y, *, lower_bound, upper_bound):
        matrix = np.asarray(X)
        y = np.asarray(y)

        def loss(weights):
            weights = np.maximum(0, weights)
            if weights.sum() > 0:
                weights /= weights.sum()
            return -r2_score(y, matrix @ weights)

        result = minimize(
            loss,
            np.ones(4) / 4.0,
            method="SLSQP",
            bounds=[(0, 1)] * 4,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x
        if self.weights_.sum() > 0:
            self.weights_ = self.weights_ / self.weights_.sum()
        self.lower_bound_ = lower_bound
        self.upper_bound_ = upper_bound
        return self

    def predict(self, X):
        return np.clip(
            np.asarray(X) @ self.weights_, self.lower_bound_, self.upper_bound_
        )


def base_predictions(seed, X_fit, y_fit, X_val, y_val, X_eval):
    xgb_node = X_fit.skb.apply(
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.008,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        no_wrap=True,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )
    lgb_node = X_fit.skb.apply(
        LGBMRegressor(
            n_estimators=1500,
            learning_rate=0.008,
            max_depth=3,
            num_leaves=7,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "callbacks": []},
    )
    cb_node = X_fit.skb.apply(
        CatBoostRegressor(
            iterations=1500,
            learning_rate=0.01,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=seed,
            eval_metric="RMSE",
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
            n_estimators=300,
            max_depth=6,
            max_features=0.6,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        ),
        y=y_fit,
    )

    # The native Booster.predict used all retained trees, whereas the sklearn
    # API defaults to best_iteration after early stopping.
    xgb_estimator = xgb_node.skb.applied_estimator
    xgb_rounds = xgb_estimator.get_booster().num_boosted_rounds()
    return X_eval[[]].assign(
        xgb=xgb_estimator.predict(X_eval, iteration_range=(0, xgb_rounds)),
        lgb=lgb_node.skb.applied_estimator.predict(X_eval),
        cb=cb_node.skb.applied_estimator.predict(X_eval),
        et=et_node.skb.applied_estimator.predict(X_eval),
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read. Omit the test read, submission,
    #    and the unused standalone XGBoost preprocessing branch.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the target raw and use the original five folds.
    y = data["y"].skb.mark_as_y()
    raw_features = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=CV_SEED),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Learn vocabularies, frequencies, column filters,
    #    and decompositions on each outer training fold only. This removes the
    #    original full-table and test-vocabulary leakage; unseen labels use -1.
    labels = raw_features.skb.apply(CategoricalLabels(), no_wrap=True)
    frequencies = raw_features.skb.apply(CategoricalFrequencies(), no_wrap=True)
    numeric = raw_features.drop(
        columns=labels.columns.str.removesuffix("_le")
    ).apply(pd.to_numeric, errors="coerce").fillna(0)

    # Restore the original order: each label/frequency pair, then numerics.
    categorical_order = (
        skrub.deferred(tuple)(
            [labels.columns.to_numpy(), frequencies.columns.to_numpy()]
        )
        .skb.apply_func(np.column_stack)
        .ravel()
    )
    categorical = labels.skb.concat([frequencies], axis=1)[categorical_order]
    encoded = categorical.skb.concat([numeric], axis=1)
    varying = encoded.skb.select(s.filter(lambda col: col.std() > 1e-7))
    clean = varying.skb.apply(DropDuplicateColumns(), no_wrap=True)

    pca = clean.skb.apply(
        CappedDecomposition(PCA(random_state=42), "pca"), no_wrap=True
    )
    ica = clean.skb.apply(
        CappedDecomposition(
            FastICA(random_state=42, max_iter=500, tol=1e-3), "ica"
        ),
        no_wrap=True,
    )
    tsvd = clean.skb.apply(
        CappedDecomposition(TruncatedSVD(random_state=42), "tsvd"), no_wrap=True
    )
    features = clean.skb.concat([pca, ica, tsvd], axis=1)

    # The original early-stopped and optimized weights on rows it scored.
    # Use a shared inner 80/20 holdout instead, matching the original outer
    # holdout fraction without exposing the scored fold to either operation.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42),
        y=y,
        no_wrap=True,
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val, X_eval = X_y["X_val"], X_y["y_val"], X_y["X_eval"]

    blend_features = base_predictions(CV_SEED, X_fit, y_fit, X_val, y_val, X_eval)

    # The original used all targets for its clipping bounds. Use only outer
    # training targets, and store the bounds for prediction.
    lower_bound = y.skb.apply_func(np.percentile, 0.05)
    upper_bound = y.skb.apply_func(np.percentile, 99.95)
    pred = blend_features.skb.apply(
        ClippedR2Blend(),
        y=y_val,
        fit_kwargs={"lower_bound": lower_bound, "upper_bound": upper_bound},
    )

    # 4. Score — the grid search reports mean fold R² rather than the original
    #    pooled out-of-fold R². The splitter is declared only on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
