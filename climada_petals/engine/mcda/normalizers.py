import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import Normalizer


class VectorNormalizer(BaseEstimator, TransformerMixin):
    """Column-wise L2 normalization via ``Normalizer`` on the transpose."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return Normalizer(norm="l2").fit_transform(np.asarray(X).T).T
