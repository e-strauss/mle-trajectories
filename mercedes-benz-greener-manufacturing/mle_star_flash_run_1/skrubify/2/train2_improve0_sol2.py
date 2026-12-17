# Faithfulness corrections: preserve source missing-value semantics and
# external test references; keep permitted preprocessing/early-stopping leak fixes.
import numpy as np
import pandas as pd
import skrub
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, NMF, PCA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from skrub import selectors as s


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Reproduce the source's Series or list-union LabelEncoder call per column."""

    def __init__(self, unknown_value=-1):
        self.unknown_value = unknown_value

    def fit(self, X, y=None, *, reference=None):
        self.vocabularies_ = {}
        for col in X.columns:
            if reference is not None and col in reference.columns:
                # Match the source call literally. LabelEncoder coerces this
                # mixed string/NaN list to Unicode; do not replace it by concat.
                values = list(set(X[col]).union(set(reference[col])))
            else:
                # The source's no-reference fit_transform receives a Series;
                # under pandas 3 an observed missing label stays distinct/last.
                values = X[col]
            self.vocabularies_[col] = LabelEncoder().fit(values).classes_
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        output = {}
        for col in X.columns:
            classes = self.vocabularies_[col]
            # LabelEncoder.transform casts to its fitted classes dtype too.
            values = np.asarray(X[col], dtype=classes.dtype)
            codes = pd.Index(classes).get_indexer(values)
            if self.unknown_value != -1:
                codes = np.where(codes == -1, self.unknown_value, codes)
            output[col] = codes
        return pd.DataFrame(output, index=X.index)



class LatentComponents(TransformerMixin, BaseEstimator):
    """Fit one decomposition and return its components as named columns."""

    def __init__(self, estimator, max_components, prefix):
        self.estimator = estimator
        self.max_components = max_components
        self.prefix = prefix

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        width = X.shape[1]
        # Keep the original width rule: fold-local one-hot encoding can change
        # the width, so only the original component caps are fixed literals.
        n_components = (
            min(self.max_components, max(2, width - 1)) if width > 1 else 1
        )
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        values = self.estimator_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)

    def transform(self, X):
        values = self.estimator_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index).add_prefix(self.prefix)




class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the outer training partition."""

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


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # The original xgb.train used ordinary DMatrix inputs.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all retained rounds by default. The sklearn
        # predict method instead stops at best_iteration after early stopping.
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


def average_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Test prediction and submission writing are omitted. The
    #    test read is retained only for the category vocabulary used in scoring;
    #    read that input directly rather than checking for its existence.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original single 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and model fitting. Fit medians, scaling, one-hot
    #    encoding, decompositions and label encoding on outer training rows
    #    rather than fitting them on the table containing the scored rows.
    concat = skrub.deferred(pd.concat)
    numeric_selector = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    numeric = X.skb.select(numeric_selector)
    categorical = X.skb.select(~numeric_selector)
    empty = X.iloc[:, :0]
    has_numeric = numeric.shape[1] > 0
    has_categorical = categorical.shape[1] > 0

    # Preserve source astype(str), including pandas 3 missing values.
    categorical_strings = categorical.astype(str)

    numeric_clean = numeric.skb.apply(
        SimpleImputer(strategy="median", keep_empty_features=True).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    )
    numeric_scaled = numeric_clean.skb.apply(
        MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas"),
        no_wrap=True,
    )
    categorical_ohe = categorical_strings.skb.apply(
        OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    )
    numeric_block = has_numeric.skb.if_else(numeric_scaled, empty)
    categorical_block = has_categorical.skb.if_else(categorical_ohe, empty)
    latent_input = (has_numeric | has_categorical).skb.if_else(
        concat([numeric_block, categorical_block], axis=1),
        empty.assign(_zero=0.0),
    )

    z = latent_input.to_numpy()
    row_summary = empty.assign(
        row_stat_sum=z.skb.apply_func(np.sum, axis=1),
        row_stat_mean=z.skb.apply_func(np.mean, axis=1),
        row_stat_std=z.skb.apply_func(np.std, axis=1),
        row_stat_zeros=z.skb.apply_func(np.isclose, 0.0).skb.apply_func(
            np.sum, axis=1
        ),
    )
    svd = latent_input.skb.apply(
        LatentComponents(TruncatedSVD(random_state=42), 6, "latent_svd_"),
        no_wrap=True,
    )
    nmf = latent_input.clip(lower=0).skb.apply(
        LatentComponents(
            NMF(init="nndsvda", max_iter=400, random_state=42),
            4,
            "latent_nmf_",
        ),
        no_wrap=True,
    )
    pca = latent_input.skb.apply(
        LatentComponents(PCA(random_state=42), 6, "latent_pca_"),
        no_wrap=True,
    )
    ica = latent_input.skb.apply(
        LatentComponents(
            FastICA(max_iter=500, random_state=42, tol=1e-3), 4, "latent_ica_"
        ),
        no_wrap=True,
    )
    geometry = concat([row_summary, svd, nmf, pca, ica], axis=1)

    cb_raw = concat([numeric, categorical_strings], axis=1)[X.columns]
    cb_features = concat([cb_raw, geometry], axis=1)

    # Only existing test columns contribute labels; an absent reference column
    # keeps the source direct-Series LabelEncoder path.
    shared_cat_cols = categorical.columns.intersection(test_data.columns, sort=False)
    test_categories = (
        test_data[shared_cat_cols]
        .astype(str)
    )
    # A value appearing only on the scored rows is now unknown, not something
    # the label encoder can learn in advance. Keep the original sorted codes
    # for the training/test vocabulary.
    encoded_categories = categorical_strings.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"reference": test_categories},
    )
    xgb_raw = concat(
        [numeric, has_categorical.skb.if_else(encoded_categories, empty)], axis=1
    )[X.columns]
    xgb_features = (
        concat([xgb_raw, geometry], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the same rows it scored. Keep the patience
    # and round limits, but reserve a matching 20% inner split from the outer
    # training rows. The shared seed gives both models the same inner rows.
    cb_split = cb_features.skb.apply(GetXY(), y=y, no_wrap=True)
    cb_model = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=5.0,
        subsample=0.8,
        random_seed=42,
        eval_metric="RMSE",
        verbose=False,
    )
    cb_pred = cb_split["X"].skb.apply(
        cb_model,
        y=cb_split.get("y", y),
        fit_kwargs={
            "cat_features": categorical.columns.tolist(),
            "eval_set": (cb_split["X_val"], cb_split["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_split = xgb_features.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_fit = xgb_split["X"]
    xgb_y_fit = xgb_split.get("y", y)
    xgb_model = NativePredictionXGBRegressor(
        n_estimators=1500,
        objective="reg:squarederror",
        eval_metric="rmse",
        learning_rate=0.008,
        max_depth=3,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        tree_method="hist",
        early_stopping_rounds=50,
    )
    xgb_pred = xgb_fit.skb.apply(
        xgb_model,
        y=xgb_y_fit,
        fit_kwargs={
            "eval_set": [
                (xgb_fit, xgb_y_fit),
                (xgb_split["X_val"], xgb_split["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(average_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the 50/50 blend once, using the holdout declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
