from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import joblib


class LegalFeatureEngineer:
    def __init__(
        self,
        tfidf_max_features: int = 200,
        tfidf_ngram_range: Tuple[int, int] = (1, 3),
        tfidf_min_df: int = 3,
        tfidf_max_df: float = 0.9,
        reasoning_markers: List[str] | None = None,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=tfidf_ngram_range,
            min_df=tfidf_min_df,
            max_df=tfidf_max_df,
            stop_words="english",
            lowercase=True,
        )
        self.scaler = StandardScaler(with_mean=True, with_std=True)
        self.reasoning_markers = reasoning_markers or []
        self._fitted = False
        self._hand_names: List[str] = []

    def _handcrafted(self, cleaned_text: str, citations: Dict[str, List[str]], stats_row: Dict[str, Any]) -> np.ndarray:
        text = cleaned_text.lower()
        n_words = max(1.0, float(stats_row.get("n_words", len(text.split()))))

        # citation features
        total_cits = float(stats_row.get("total_citations", 0.0))
        cit_types = float(len([k for k, v in citations.items() if v]))
        cit_density = float(stats_row.get("citation_density", 0.0))

        # structural features
        n_sent = float(stats_row.get("n_sentences", 0.0))
        avg_wps = float(stats_row.get("avg_words_per_sentence", 0.0))

        # lexical features
        toks = [t for t in text.split() if t.isalpha()]
        lex_div = (len(set(toks)) / max(1, len(toks))) if toks else 0.0

        # reasoning markers density
        rm_count = sum(text.count(m) for m in self.reasoning_markers) if self.reasoning_markers else 0
        rm_density = rm_count / n_words

        feats = np.array([
            total_cits,
            cit_types,
            cit_density,
            n_sent,
            avg_wps,
            lex_div,
            rm_density,
        ], dtype=float)

        self._hand_names = [
            "total_citations",
            "citation_type_diversity",
            "citation_density",
            "n_sentences",
            "avg_words_per_sentence",
            "lexical_diversity",
            "reasoning_marker_density",
        ]
        return feats

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        tfidf = self.vectorizer.fit_transform(df["cleaned_text"].tolist()).toarray()
        hand = []
        for _, r in df.iterrows():
            hand.append(self._handcrafted(r["cleaned_text"], r["citations"], r.to_dict()))
        hand = np.vstack(hand)

        X = np.hstack([hand, tfidf])
        Xs = self.scaler.fit_transform(X)
        self._fitted = True
        return Xs

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureEngineer not fitted.")
        tfidf = self.vectorizer.transform(df["cleaned_text"].tolist()).toarray()
        hand = []
        for _, r in df.iterrows():
            hand.append(self._handcrafted(r["cleaned_text"], r["citations"], r.to_dict()))
        hand = np.vstack(hand)

        X = np.hstack([hand, tfidf])
        return self.scaler.transform(X)

    def feature_names(self) -> List[str]:
        tfidf_names = [f"tfidf_{t}" for t in self.vectorizer.get_feature_names_out()]
        return list(self._hand_names) + tfidf_names

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "LegalFeatureEngineer":
        return joblib.load(path)
