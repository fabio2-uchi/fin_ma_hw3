from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROB_THRESHOLD = 0.54
VARIANCE_TARGET = 0.80


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=VARIANCE_TARGET, svd_solver="full")),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


@dataclass
class SignalModel:
    pipeline: Pipeline
    train_accuracy: float
    test_accuracy: float
    n_components: int
    explained_variance: np.ndarray 
    probabilities: pd.Series 
    signal: pd.Series  


def train_signal_model(
    X: pd.DataFrame, y: pd.Series, train_frac: float = 0.8
) -> SignalModel:
    split = int(len(X) * train_frac)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)

    prob = pd.Series(
        pipeline.predict_proba(X_test)[:, 1], index=X_test.index, name="prob_up"
    )
    signal = (prob > PROB_THRESHOLD).astype(float).rename("position")

    pca: PCA = pipeline.named_steps["pca"]
    return SignalModel(
        pipeline=pipeline,
        train_accuracy=pipeline.score(X_train, y_train),
        test_accuracy=pipeline.score(X_test, y_test),
        n_components=pca.n_components_,
        explained_variance=pca.explained_variance_ratio_,
        probabilities=prob,
        signal=signal,
    )
