from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from skrub import selectors as s
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor


N_SPLITS = 5


def make_cv():
    return KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)


class LabelCodes(OrdinalEncoder):
    """Use sorted, integer label codes and map unseen validation values to zero."""

    def transform(self, X):
        codes = super().transform(X)
        # On pandas versions where astype(str) preserves missing values,
        # LabelEncoder places a learned NaN after the ordinary string labels.
        if np.any(codes == -2):
            last_codes = np.fromiter(map(len, self.categories_), dtype=np.int64) - 1
            codes = np.where(codes == -2, last_codes, codes)
        return np.where(codes == -1, 0, codes)


class DropDuplicateFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.cols_ = X.columns[~X.T.duplicated()]
        return self

    def transform(self, X):
        return X[self.cols_]


class GetXY(TransformerMixin, BaseEstimator):
    """Create an inner holdout for early stopping and blend fitting."""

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


def booster_features(seed, X_fit, y_fit, X_val, y_val, X_eval, ridge_prediction):
    """Record one fold's three seeded boosters and assemble the stacker inputs."""
    cb_node = X_fit.skb.apply(
        CatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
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
    xgb_node = X_fit.skb.apply(
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=1500,
            learning_rate=0.008,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "verbose": False,
        },
    )
    lgb_node = X_fit.skb.apply(
        lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=1500,
            learning_rate=0.01,
            max_depth=4,
            num_leaves=15,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
        },
    )

    # Native Booster.predict used all stored XGBoost rounds, including those
    # after the best iteration. The sklearn API defaults to the best iteration.
    xgb_estimator = xgb_node.skb.applied_estimator
    xgb_rounds = xgb_estimator.get_booster().num_boosted_rounds()
    return X_eval[[]].assign(
        cb=cb_node.skb.applied_estimator.predict(X_eval),
        xgb=xgb_estimator.predict(X_eval, iteration_range=(0, xgb_rounds)),
        lgb=lgb_node.skb.applied_estimator.predict(X_eval),
        ridge=ridge_prediction,
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load the training CSV lazily. Drop the optional test read, its
    #    existence check, and submission generation from the scoring plan.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and the design matrix with the original KFold.
    y = data["y"].skb.mark_as_y()
    raw_features = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=make_cv(), split_kwargs={}
    )

    # 3. Reproduce the numeric branch used by all four original models.
    #    The native-string CatBoost copy was unused. Learn sorted label codes
    #    from each outer training fold, not from the full train/test vocabulary.
    non_numeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cat_columns = raw_features.skb.select(non_numeric).columns
    string_dtypes = cat_columns.skb.apply_func(dict.fromkeys, str)
    as_strings = raw_features.astype(string_dtypes)
    encoded = as_strings.skb.apply(
        LabelCodes(
            dtype=np.int64,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        ),
        cols=non_numeric,
    ).reindex(columns=raw_features.columns)
    numeric = encoded.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Freeze constant and duplicate column removal on outer training rows.
    nonconstant = numeric.skb.drop(s.filter(lambda col: col.nunique() <= 1))
    distinct = nonconstant.skb.apply(DropDuplicateFeatures())
    summary_input = distinct.skb.select(
        s.filter(
            lambda col: not col.to_frame().select_dtypes(include=[np.number]).empty
        )
    )
    features = distinct.assign(
        row_sum=summary_input.sum(axis=1),
        row_mean=summary_input.mean(axis=1),
        row_std=summary_input.std(axis=1).fillna(0.0),
    )

    # The original early-stopped on the scored folds and fit the stacker on
    # the OOF predictions it scored. Use an inner holdout from each outer
    # training fold for both steps, leaving the scored rows untouched.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42),
        y=y,
        no_wrap=True,
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    ridge_node = X_fit.skb.apply(RidgeCV(alphas=np.logspace(-3, 3, 50)), y=y_fit)
    ridge_prediction = ridge_node.skb.applied_estimator.predict(X_eval)

    meta_features = booster_features(
        42, X_fit, y_fit, X_val, y_val, X_eval, ridge_prediction
    )
    pred = meta_features.skb.apply(LinearRegression(positive=True), y=y_val)

    # 4. Score with the splitter declared on X. Grid search reports mean
    #    fold R² rather than the original's single pooled, in-sample OOF R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
