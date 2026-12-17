import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from skrub import selectors as s


N_SPLITS = 5
RANDOM_STATE = 42


class FoldLabelEncoder(OrdinalEncoder):
    """Use LabelEncoder's sorted codes, with -1 for unseen validation values."""

    def transform(self, X):
        codes = super().transform(X)
        # If pandas preserves a missing value during the original string cast,
        # LabelEncoder puts that missing category last rather than emitting NaN.
        last_codes = pd.Series(self.categories_).str.len().to_numpy() - 1
        return np.where(np.isnan(codes), last_codes, codes).astype(np.int64)


class TargetLog(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        values = np.asarray(y, dtype=np.float64)
        self.min_ = values.min()
        self.max_ = values.max()
        self.shift_ = 0.0 if self.min_ > 0 else np.abs(self.min_) + 1.0
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        return {
            "y_t": np.log(np.asarray(y, dtype=np.float64) + self.shift_),
            "tx": self,
        }

    def transform(self, X):
        return {"y_t": None, "tx": self}


class GetXY(TransformerMixin, BaseEstimator):
    """Share an inner hold-out for early stopping and blend fitting."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y, *, y_log):
        X_fit, X_val, y_fit, y_val_log, _, y_val = train_test_split(
            X, y_log, y, test_size=self.test_size, random_state=self.random_state
        )
        return {
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "y_val_log": y_val_log,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "y_val_log": None,
            "X_eval": X,
        }


class NNLSBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        matrix = np.asarray(X, dtype=np.float64)
        weights, _ = nnls(matrix, np.asarray(y, dtype=np.float64))
        total = weights.sum()
        self.weights_ = (
            weights / total
            if total > 0
            else np.full(matrix.shape[1], 1.0 / matrix.shape[1])
        )
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.weights_


def inverse_log(p, tx):
    # The original stored OOF predictions in float64 before inverting.
    return p.astype(np.float64).skb.apply_func(np.exp) - tx.shift_


def clip_predictions(p, tx, mode):
    if mode == "fit":
        return p
    return np.clip(p, tx.min_, tx.max_)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Test-file handling, test predictions, and submission
    # output are omitted; none is needed for the validation plan.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data. Keep the raw target for scoring and the original
    # shuffled five-fold splitter.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Learn the label vocabulary and column selections
    # on the outer training fold, not on the full dataset or the test file.
    non_numeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
    cat_cols = X.skb.select(non_numeric).columns.skb.apply_func(tuple)
    X_cb = X.skb.apply(
        FunctionTransformer(pd.DataFrame.astype, kw_args={"dtype": str}),
        cols=non_numeric,
    )
    X_num = X_cb.skb.apply(
        FoldLabelEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        cols=non_numeric,
    ).apply(pd.to_numeric, errors="coerce").fillna(0)

    binary = X_num.skb.select(s.filter(lambda col: col.isin([0, 1]).all()))
    with_binary_sum = X_num.assign(row_binary_sum=(binary == 1).sum(axis=1))
    X_num = (binary.shape[1] > 0).skb.if_else(with_binary_sum, X_num)
    # The sparsity calculation includes row_binary_sum only when it exists.
    X_num = X_num.assign(row_sparsity=(X_num == 0).sum(axis=1) / X_num.shape[1])
    X_num = X_num.skb.select(s.filter(lambda col: col.nunique() > 1))

    # The original used all targets to compute the log shift and clip bounds.
    # Store both from the outer training rows instead.
    y_state = X.skb.apply(TargetLog(), y=y, no_wrap=True)
    tx = y_state["tx"]

    # The original early-stopped on the scored rows and fit NNLS on the same
    # OOF predictions it scored. Use a shared inner 80/20 hold-out for both,
    # leaving the outer validation rows untouched until scoring.
    X_y = X_num.skb.apply(
        GetXY(test_size=0.2, random_state=RANDOM_STATE),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"y_log": y_state["y_t"]},
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    y_val_log = X_y["y_val_log"]
    X_eval = X_y["X_eval"]

    X_cb_fit = X_cb.loc[X_fit.index]
    X_cb_eval = X_cb.loc[X_eval.index]

    cb_node = X_cb_fit.skb.apply(
        CatBoostRegressor(
            iterations=1500,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=RANDOM_STATE,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "cat_features": cat_cols,
            "eval_set": (X_cb_eval, y_val_log),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    p_cb = cb_node.skb.applied_estimator.predict(X_cb_eval)

    xgb_node = X_fit.skb.apply(
        xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.01,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=RANDOM_STATE,
            tree_method="hist",
            n_estimators=1800,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val_log)], "verbose": False},
    )
    xgb_est = xgb_node.skb.applied_estimator
    # Native Booster.predict used all retained rounds, not best_iteration.
    retained_rounds = xgb_est.get_booster().num_boosted_rounds()
    p_xgb = xgb_est.predict(X_eval, iteration_range=(0, retained_rounds))

    lgb_node = X_fit.skb.apply(
        lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            learning_rate=0.015,
            num_leaves=15,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_estimators=1800,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val_log)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    p_lgb = lgb_node.skb.applied_estimator.predict(X_eval)

    ridge_scaler = X_fit.fillna(0).skb.apply(StandardScaler())
    X_ridge_eval = ridge_scaler.skb.applied_estimator.transform(X_eval.fillna(0))
    ridge_node = ridge_scaler.skb.apply(
        RidgeCV(alphas=np.logspace(-2, 4, 20)), y=y_fit
    )
    p_ridge = ridge_node.skb.applied_estimator.predict(X_ridge_eval)

    blend_features = X_eval[[]].assign(
        catboost=inverse_log(p_cb, tx),
        xgboost=inverse_log(p_xgb, tx),
        lightgbm=inverse_log(p_lgb, tx),
        ridge=inverse_log(p_ridge, tx),
    )
    blended = blend_features.skb.apply(NNLSBlend(), y=y_val)
    pred = blended.skb.apply_func(clip_predictions, tx, skrub.eval_mode())

    # 4. Score raw-target R². Grid search reports the mean of the five fold
    # R² scores, rather than a single R² on pooled OOF predictions.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
