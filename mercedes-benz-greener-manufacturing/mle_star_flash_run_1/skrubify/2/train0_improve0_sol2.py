import numpy as np
import pandas as pd
import skrub
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s
from xgboost import XGBRegressor


N_SPLITS = 5
BASE_SEED = 42


class CappedDecomposition(TransformerMixin, BaseEstimator):
    """Fit one decomposition with the original feature-count cap."""

    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        n_components = min(self.estimator.n_components, X.shape[1])
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]
        values = self.estimator_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.estimator_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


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
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class R2Blend(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        cb = X["catboost"].to_numpy()
        xgb = X["xgboost"].to_numpy()

        def loss(weights):
            w_cb, w_xgb = weights
            return -r2_score(y, w_cb * cb + w_xgb * xgb)

        result = minimize(
            loss,
            [0.5, 0.5],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0)],
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x
        return self

    def predict(self, X):
        w_cb, w_xgb = self.weights_
        return (
            w_cb * X["catboost"].to_numpy()
            + w_xgb * X["xgboost"].to_numpy()
        )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Test-set reading, its existence guard, and submission
    #    generation are omitted because they are not needed for validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and use the original five shuffled KFold splits.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Preserve the original column order and the
    #    pandas numeric-dtype test, including its treatment of binary columns.
    non_numeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
    categorical = X.skb.select(non_numeric)
    numeric = X.skb.drop(non_numeric)
    cat_names = categorical.columns.tolist()
    raw_names = X.columns
    X_cb = numeric.skb.concat(
        [categorical.astype(str).fillna("nan")], axis=1
    ).reindex(columns=raw_names)

    #    Fit each decomposition independently on the outer training fold,
    #    rather than fitting it on the full table before validation.
    pca = numeric.skb.apply(
        CappedDecomposition(PCA(n_components=10, random_state=42), "pca")
    )
    ica = numeric.skb.apply(
        CappedDecomposition(
            FastICA(n_components=10, random_state=42, max_iter=1000), "ica"
        )
    )
    tsvd = numeric.skb.apply(
        CappedDecomposition(TruncatedSVD(n_components=10, random_state=42), "tsvd")
    )
    decomp = pca.skb.concat([ica, tsvd], axis=1)
    X_enhanced = X_cb.skb.concat([decomp], axis=1)

    #    The original used the scored rows for early stopping and used the
    #    scored OOF predictions to learn blend weights. Instead, share one
    #    inner 80/20 split for early stopping and blend fitting.
    X_y = X_enhanced.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    #    OrdinalEncoder gives the same sorted string codes as LabelEncoder
    #    for seen levels. Fit on the inner fitting rows, not a vocabulary
    #    pooled with the validation or competition test table. Unseen levels
    #    get -1. Numeric coercion and zero-fill apply only to the raw columns.
    xgb_encoding = X_fit[raw_names].skb.apply(
        OrdinalEncoder(
            dtype=np.int64, handle_unknown="use_encoded_value", unknown_value=-1
        ),
        cols=non_numeric,
    )
    xgb_eval_encoded = xgb_encoding.skb.applied_estimator.transform(
        X_eval[raw_names]
    )
    X_fit_xgb = xgb_encoding.apply(pd.to_numeric, errors="coerce").fillna(0)
    X_fit_xgb = X_fit_xgb.skb.concat([X_fit[decomp.columns]], axis=1)
    X_eval_xgb = xgb_eval_encoded.apply(pd.to_numeric, errors="coerce").fillna(0)
    X_eval_xgb = X_eval_xgb.skb.concat([X_eval[decomp.columns]], axis=1)

    #    Fit CatBoost and XGBoost with a fixed base seed. CatBoost gets the
    #    fold's categorical names at fit.
    cb_node = X_fit.skb.apply(
        CatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=BASE_SEED,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "cat_features": cat_names,
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_node = X_fit_xgb.skb.apply(
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.008,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=BASE_SEED,
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_fit_xgb, y_fit), (X_eval_xgb, y_val)],
            "verbose": False,
        },
    )

    cb_predictions = cb_node.skb.applied_estimator.predict(X_eval)
    xgb_estimator = xgb_node.skb.applied_estimator
    # Native Booster.predict used all retained trees, including the
    # patience rounds. The sklearn API otherwise defaults to best_iteration.
    retained_rounds = xgb_estimator.get_booster().num_boosted_rounds()
    xgb_predictions = xgb_estimator.predict(
        X_eval_xgb, iteration_range=(0, retained_rounds)
    )
    meta_features = X_eval[[]].assign(
        catboost=cb_predictions, xgboost=xgb_predictions
    )
    pred = meta_features.skb.apply(R2Blend(), y=y_val)

    # 4. Score the untouched outer folds. Grid search reports mean fold R²,
    #    rather than the original single R² over pooled OOF predictions.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
