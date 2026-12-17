import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


class DummyVocabulary(TransformerMixin, BaseEstimator):
    """Freeze the categories and their order before calling get_dummies."""

    def fit(self, X, y=None, *, reference=None):
        combined = pd.concat([X, reference.reindex(columns=X.columns)], ignore_index=True)
        categorical = combined.select_dtypes(include=["object", "string", "category"])
        self.category_dtypes_ = (
            categorical.apply(lambda column: column.astype("category").dtype).to_dict()
            if categorical.shape[1]
            else {}
        )
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        # Unseen values become missing, which get_dummies encodes as all zeros.
        return X.astype(self.category_dtypes_)


with skrub.config_context(eager_data_ops=False):
    # 1. Keep test.csv as the source dummy-vocabulary reference; omit outputs.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    test_reference = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Learn the dummy vocabulary on the training rows only, rather than
    #    leaking the scored hold-out. Preserve the external test categories.
    X_categories = X.skb.apply(DummyVocabulary(), no_wrap=True,
        fit_transform_kwargs={"reference": test_reference})
    X_encoded = X_categories.skb.apply_func(pd.get_dummies, drop_first=True)
    features = X_encoded.to_numpy(dtype=np.float64)

    # Keep scaling and PCA inside each base pipeline so stacking refits them
    # on its own internal training folds when generating out-of-fold predictions.
    base_models = [
        (
            "elastic",
            Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("pca", PCA(n_components=25, random_state=42)),
                    (
                        "reg",
                        ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=42),
                    ),
                ]
            ),
        ),
        (
            "kernel_ridge",
            Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("pca", PCA(n_components=20, random_state=42)),
                    ("reg", KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01)),
                ]
            ),
        ),
    ]
    model = StackingRegressor(
        estimators=base_models,
        final_estimator=ElasticNetCV(cv=5, random_state=42),
        cv=5,
        n_jobs=-1,
    )
    pred = features.skb.apply(model, y=y)

    # 4. Score R² on the single hold-out declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
