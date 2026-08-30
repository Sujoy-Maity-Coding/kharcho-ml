"""
preprocessing.py
-----------------
Shared preprocessing code used by BOTH train.py and app.py.

IMPORTANT: the TargetEncoder class must live in its own module (not
inline in train.py) so that joblib/pickle can locate the class by its
module path ("preprocessing.TargetEncoder") when app.py loads the
saved .joblib file at API startup. If this class were defined inside
train.py or app.py directly, unpickling would fail with an
AttributeError as soon as the two files' __main__ contexts diverged.
"""

import numpy as np
import pandas as pd


class TargetEncoder:
    """Minimal, leakage-safe target encoder for a single categorical column.

    Fit computes the (smoothed) mean of the target per category on the
    TRAINING data only. Unseen categories at inference time fall back
    to the global training mean (`self.global_mean_`).
    """

    def __init__(self, smoothing: float = 10.0):
        self.smoothing = smoothing
        self.mapping_ = {}
        self.global_mean_ = None

    def fit(self, categories: pd.Series, target: pd.Series):
        self.global_mean_ = float(target.mean())
        stats = target.groupby(categories).agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + self.global_mean_ * self.smoothing) / (
            stats["count"] + self.smoothing
        )
        self.mapping_ = smoothed.to_dict()
        return self

    def transform(self, categories: pd.Series) -> np.ndarray:
        return categories.map(self.mapping_).fillna(self.global_mean_).to_numpy().reshape(-1, 1)

    def fit_transform(self, categories: pd.Series, target: pd.Series) -> np.ndarray:
        self.fit(categories, target)
        return self.transform(categories)
