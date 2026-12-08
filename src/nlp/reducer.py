"""Редуктор PCA, превращающий 128-мерные эмбеддинги трансформера в несколько плотных табличных признаков."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import NLP_EMBEDDING_COMPONENTS


class EmbeddingReducer:
    def __init__(self, n_components: int = NLP_EMBEDDING_COMPONENTS, seed: int = 42):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.emb_cols = None

    def fit(self, nlp_df: pd.DataFrame) -> "EmbeddingReducer":
        self.emb_cols = [c for c in nlp_df.columns if c.startswith("emb_")]
        x = nlp_df[self.emb_cols].dropna().to_numpy()
        self.n_components = min(self.n_components, x.shape[0], x.shape[1])
        self.pca.set_params(n_components=self.n_components)
        self.pca.fit(x)
        return self

    def transform(self, nlp_df: pd.DataFrame) -> pd.DataFrame:
        x = nlp_df[self.emb_cols].to_numpy()
        out = np.full((len(x), self.pca.n_components_), np.nan)
        ok = ~np.isnan(x).any(axis=1)
        if ok.any():
            out[ok] = self.pca.transform(x[ok])
        cols = [f"nlp_emb_{i}" for i in range(self.pca.n_components_)]
        return pd.DataFrame(out, columns=cols, index=nlp_df.index)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "EmbeddingReducer":
        return joblib.load(path)
