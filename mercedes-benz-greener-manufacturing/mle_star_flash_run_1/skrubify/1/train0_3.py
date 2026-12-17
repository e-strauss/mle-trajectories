import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler


class FrozenDummyEncoder(TransformerMixin, BaseEstimator):
    """Keep the training dummy vocabulary and dropped baseline for scored rows."""

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(include=["object"]).columns.tolist()
        self.category_dtypes_ = {
            col: pd.Categorical(X[col]).dtype for col in self.cat_cols_
        }
        # Preserve the source's training names, order, dtypes, and drop-first rule.
        encoded = pd.get_dummies(X, columns=self.cat_cols_, drop_first=True)
        self.encoded_columns_ = encoded.columns
        return encoded

    def transform(self, X):
        # The source re-fit dummies on the scored batch, letting its categories
        # choose a different baseline. Freeze that mapping to fix the leak.
        categorical = X.astype(self.category_dtypes_)
        return pd.get_dummies(
            categorical, columns=self.cat_cols_, drop_first=True
        ).reindex(columns=self.encoded_columns_, fill_value=0)


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


def build_stacking_ensemble():
    return StackingRegressor(
        estimators=[
            (
                "lgb",
                lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    random_state=42,
                    verbose=-1,
                ),
            ),
            (
                "xgb",
                xgb.XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    random_state=42,
                    verbosity=0,
                ),
            ),
            (
                "cb",
                CatBoostRegressor(
                    iterations=500,
                    learning_rate=0.02,
                    depth=4,
                    l2_leaf_reg=5.0,
                    random_seed=42,
                    verbose=False,
                ),
            ),
            (
                "krr",
                make_pipeline(
                    RobustScaler(),
                    KernelRidge(
                        alpha=0.6, kernel="polynomial", degree=2, coef0=2.5
                    ),
                ),
            ),
            (
                "enet",
                make_pipeline(
                    RobustScaler(),
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9], cv=5, random_state=42
                    ),
                ),
            ),
        ],
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


def blend_predictions(base, reference, mode):
    if mode == "fit":
        return None
    return 0.55 * base + 0.45 * reference


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record both feature branches and blend their predictions.
    # pandas 3 can infer string extension dtypes for CSV columns that older
    # pandas read as object. Select both before casting or encoding either branch.
    X_categorical = X.select_dtypes(include=["object", "string"])
    categorical_columns = X_categorical.columns

    # Preserve the source's astype(str), including pandas 3 missing values.
    ordinal = X_categorical.astype(str).skb.apply(
        OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    X_non_categorical = X.drop(columns=categorical_columns)
    X_with_ordinal = X_non_categorical.skb.concat([ordinal], axis=1).reindex(
        columns=X.columns
    )
    X_base = (categorical_columns.size > 0).skb.if_else(
        X_with_ordinal, X
    ).astype(np.float32)
    pred_base = X_base.skb.apply(build_stacking_ensemble(), y=y)

    # The source re-fit dummies on the scored rows. Fit and freeze the
    # training vocabulary and dropped baseline instead, fixing that encoder leak.
    X_encoded = X.skb.apply(FrozenDummyEncoder(), no_wrap=True)

    # Fit the three original FeatureUnion branches on the uncast dummy frame.
    # Assemble the float32 blocks in the original raw, PCA, ICA, SVD order.
    pca = X_encoded.skb.apply(
        PCA(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).add_prefix("pca__")
    ica = X_encoded.skb.apply(
        FastICA(
            n_components=10, random_state=42, max_iter=1000, tol=1e-3
        ).set_output(transform="pandas"),
        no_wrap=True,
    ).add_prefix("ica__")
    tsvd = X_encoded.skb.apply(
        TruncatedSVD(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).add_prefix("tsvd__")
    X_decomp = X_encoded.astype(np.float32).add_prefix("raw__").skb.concat(
        [pca.astype(np.float32), ica.astype(np.float32), tsvd.astype(np.float32)],
        axis=1,
    )

    # The original early-stopped on the scored hold-out. Reserve 20% of the
    # outer training rows for early stopping instead. The feature transforms
    # are fitted on the outer training rows, not on the scored hold-out.
    parts = X_decomp.skb.apply(GetXY(), y=y, no_wrap=True)
    pred_ref = parts["X"].skb.apply(
        xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.005,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=42,
            early_stopping_rounds=50,
            eval_metric="rmse",
        ),
        y=parts.get("y", y),
        fit_kwargs={
            "eval_set": [(parts["X_val"], parts["y_val"])],
            "verbose": False,
        },
    )
    pred = pred_base.skb.apply_func(blend_predictions, pred_ref, skrub.eval_mode())

    # 4. Score the single blended model with R² on the original hold-out rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
