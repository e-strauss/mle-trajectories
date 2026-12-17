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
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from skrub import selectors as s

N_SPLITS = 5
SEED = 42


class TargetState(TransformerMixin, BaseEstimator):
    """Keep the log shift and prediction bounds from the outer training fold."""

    def __init__(self, use_log=True):
        self.use_log = use_log

    def fit(self, X, y=None):
        self.lower_ = np.min(y)
        self.upper_ = np.max(y)
        self.shift_ = 0.0 if self.lower_ > 0 else abs(self.lower_) + 1.0
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        y_model = np.log(y + self.shift_) if self.use_log else y
        return {"y_model": y_model, "tx": self}

    def transform(self, X):
        return {"y_model": None, "tx": self}


class GetXY(TransformerMixin, BaseEstimator):
    """Make one aligned inner split for both feature branches and targets."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None, *, X_cat, y_model):
        X_fit, X_val, cat_fit, cat_val, y_fit, y_val, _, y_val_raw = (
            train_test_split(
                X, X_cat, y_model, y,
                test_size=self.test_size,
                random_state=self.random_state,
            )
        )
        return {
            "X": X_fit,
            "X_val": X_val,
            "X_eval": X_val,
            "cat": cat_fit,
            "cat_val": cat_val,
            "cat_eval": cat_val,
            "y": y_fit,
            "y_val": y_val,
            "y_val_raw": y_val_raw,
        }

    def transform(self, X, *, X_cat):
        return {
            "X": X,
            "X_val": None,
            "X_eval": X,
            "cat": X_cat,
            "cat_val": None,
            "cat_eval": X_cat,
            "y": None,
            "y_val": None,
            "y_val_raw": None,
        }


class NNLSBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        weights, _ = nnls(np.asarray(X), np.asarray(y))
        total = weights.sum()
        self.weights_ = (
            weights / total if total > 0 else np.ones(X.shape[1]) / X.shape[1]
        )
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights_


def clip_predictions(predictions, tx, mode):
    if mode == "fit":
        return predictions
    return np.clip(predictions, tx.lower_, tx.upper_)


class UniformBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X).mean(axis=1)


def binary_column(col):
    return col.dropna().isin([0, 1]).all()


def varying_column(col):
    return col.nunique() > 1


def build_variant(X_num, X_cat, cat_names, y, target_state, *,
                  use_log, use_nnls):
    y_model = target_state["y_model"] if use_log else y
    tx = target_state["tx"]

    # The original early-stopped on the rows it scored and fit NNLS on
    # the same OOF predictions it scored. Use an inner 80/20 split of the
    # outer training rows for early stopping and for the NNLS inputs.
    X_y = X_num.skb.apply(
        GetXY(test_size=0.2, random_state=SEED),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"X_cat": X_cat, "y_model": y_model},
        transform_kwargs={"X_cat": X_cat},
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    cb_node = X_y["cat"].skb.apply(
        CatBoostRegressor(
            iterations=1500,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=SEED,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "cat_features": cat_names,
            "eval_set": (X_y["cat_val"], y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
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
            random_state=SEED,
            tree_method="hist",
            n_estimators=1800,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "verbose": False,
        },
    )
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
            random_state=SEED,
            verbose=-1,
            n_estimators=1800,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    # NNLS needs held-out Ridge predictions too. Uniform blending learns no
    # weights, so its Ridge branch can still use the entire outer training fold.
    X_ridge_fit = X_fit if use_nnls else X_num
    y_ridge_fit = y_fit if use_nnls else y_model
    scaled = X_ridge_fit.fillna(0).skb.apply(
        StandardScaler().set_output(transform="pandas")
    )
    ridge_node = scaled.skb.apply(
        RidgeCV(alphas=np.logspace(-2, 4, 20)), y=y_ridge_fit
    )
    X_ridge_eval = scaled.skb.applied_estimator.transform(X_eval.fillna(0))

    p_cb = cb_node.skb.applied_estimator.predict(X_y["cat_eval"])
    xgb_estimator = xgb_node.skb.applied_estimator
    # Native Booster.predict used all fitted rounds, including those after the
    # best iteration. The sklearn API otherwise defaults to the best iteration.
    xgb_rounds = xgb_estimator.get_booster().num_boosted_rounds()
    p_xgb = xgb_estimator.predict(X_eval, iteration_range=(0, xgb_rounds))
    p_lgb = lgb_node.skb.applied_estimator.predict(X_eval)
    p_ridge = ridge_node.skb.applied_estimator.predict(X_ridge_eval)

    if use_log:
        # Explicit estimator.predict calls produce arrays even while fitting
        # NNLS. Invert each base prediction before blending in raw target space.
        p_cb = p_cb.skb.apply_func(np.exp) - tx.shift_
        p_xgb = p_xgb.skb.apply_func(np.exp) - tx.shift_
        p_lgb = p_lgb.skb.apply_func(np.exp) - tx.shift_
        p_ridge = p_ridge.skb.apply_func(np.exp) - tx.shift_

    predictions = X_eval[[]].assign(cb=p_cb, xgb=p_xgb, lgb=p_lgb, ridge=p_ridge)
    blender = NNLSBlend() if use_nnls else UniformBlend()
    blended = predictions.skb.apply(blender, y=X_y["y_val_raw"])
    return blended.skb.apply_func(clip_predictions, tx, skrub.eval_mode())


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without touching the file on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw y and preserve the exact shuffled KFold.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )

    # 3. Preprocess and build exactly the four original ablations.
    # Freeze categorical selection, ordinal vocabularies, binary-column
    # selection, and variance filtering on the outer training fold, instead of
    # learning these from the full table. OrdinalEncoder uses the same sorted
    # per-column string codes as LabelEncoder and handles unseen values as -1.
    nonnumeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
    cat_cols = X.skb.select(nonnumeric).columns
    cat_names = cat_cols.skb.apply_func(tuple)
    X_cat = X.astype(cat_cols.skb.apply_func(dict.fromkeys, str))
    X_num = (
        X_cat.skb.apply(
            OrdinalEncoder(
                dtype=np.int64,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
            cols=nonnumeric,
        )[X.columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    binary = X_num.skb.select(s.filter(binary_column))
    with_binary_sum = X_num.assign(row_binary_sum=(binary == 1).sum(axis=1))
    X_rows = (binary.shape[1] > 0).skb.if_else(with_binary_sum, X_num)
    # Sparsity includes row_binary_sum only when the original added it.
    X_engineered = X_rows.assign(
        row_sparsity=(X_rows == 0).sum(axis=1) / X_rows.shape[1]
    ).skb.select(s.filter(varying_column))

    # The shift and clip bounds used to see the scored targets. Learn them
    # from each outer training fold and reuse that state at prediction time.
    log_state = X.skb.apply(TargetState(use_log=True), y=y, no_wrap=True)
    raw_state = X.skb.apply(TargetState(use_log=False), y=y, no_wrap=True)
    variants = {
        "Baseline (Full Pipeline with Log Transform, Feature Eng, NNLS)": build_variant(
            X_engineered, X_cat, cat_names, y, log_state,
            use_log=True, use_nnls=True,
        ),
        "Ablation 1 (Without Log Target Transform)": build_variant(
            X_engineered, X_cat, cat_names, y, raw_state,
            use_log=False, use_nnls=True,
        ),
        "Ablation 2 (Without Row Aggregations & Zero-Variance Filtering)": build_variant(
            X_num, X_cat, cat_names, y, log_state,
            use_log=True, use_nnls=True,
        ),
        "Ablation 3 (Without NNLS Optimization / Uniform Average Blend)": build_variant(
            X_engineered, X_cat, cat_names, y, log_state,
            use_log=True, use_nnls=False,
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score with R². Grid search reports the mean of five held-out fold
    # scores rather than one pooled R² over the concatenated OOF predictions.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
