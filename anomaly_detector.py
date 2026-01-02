from __future__ import annotations

from typing import Dict, Any, List, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import joblib


class LegalAnomalyDetector:
    def __init__(
        self,
        contamination: float = 0.05,
        iso_estimators: int = 200,
        ocsvm_nu: float = 0.05,
        citation_density_hi: float = 0.20,
        sentence_len_hi: float = 50.0,
        sentence_len_lo: float = 5.0,
        short_doc_words: int = 250,
        long_doc_words: int = 12000,
    ):
        self.iso = IsolationForest(
            n_estimators=iso_estimators,
            contamination=contamination,
            random_state=42,
        )
        self.oc = OneClassSVM(kernel="rbf", nu=ocsvm_nu, gamma="scale")
        self.scaler = StandardScaler()

        self.citation_density_hi = citation_density_hi
        self.sentence_len_hi = sentence_len_hi
        self.sentence_len_lo = sentence_len_lo
        self.short_doc_words = short_doc_words
        self.long_doc_words = long_doc_words

        self.fitted = False

    def fit(self, embeddings: np.ndarray, engineered: np.ndarray):
        self.iso.fit(embeddings)
        Xs = self.scaler.fit_transform(engineered)
        self.oc.fit(Xs)
        self.fitted = True

    def embedding_score(self, embeddings: np.ndarray) -> np.ndarray:
        # higher is more normal; convert to anomaly intensity [0,1]
        raw = self.iso.score_samples(embeddings)
        # normalize robustly
        z = (raw - raw.mean()) / (raw.std() + 1e-9)
        anomaly = 1.0 / (1.0 + np.exp(z))  # lower raw => higher anomaly
        return np.clip(anomaly, 0.0, 1.0)

    def feature_score(self, engineered: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(engineered)
        raw = self.oc.decision_function(Xs).reshape(-1)
        z = (raw - raw.mean()) / (raw.std() + 1e-9)
        anomaly = 1.0 / (1.0 + np.exp(z))
        return np.clip(anomaly, 0.0, 1.0)

    def structural_flags(self, stats_row: Dict[str, Any]) -> Dict[str, bool]:
        n_words = float(stats_row.get("n_words", 0.0))
        cit_density = float(stats_row.get("citation_density", 0.0))
        avg_wps = float(stats_row.get("avg_words_per_sentence", 0.0))

        flags = {
            "high_citation_density": cit_density > self.citation_density_hi,
            "too_short_document": n_words < self.short_doc_words,
            "too_long_document": n_words > self.long_doc_words,
            "too_simple_sentences": avg_wps < self.sentence_len_lo,
            "overly_complex_sentences": avg_wps > self.sentence_len_hi,
        }
        return flags

    def structural_score(self, stats_row: Dict[str, Any]) -> float:
        flags = self.structural_flags(stats_row)
        return float(sum(flags.values()) / max(1, len(flags)))

    def error_risk_0_100(
        self,
        embed_anom: float,
        feat_anom: float,
        struct_score: float,
        confidence: float,
        w_embed: float = 0.30,
        w_feat: float = 0.25,
        w_struct: float = 0.20,
        w_conf: float = 0.25,
    ) -> int:
        # confidence reduces risk
        conf_risk = 1.0 - float(np.clip(confidence, 0.0, 1.0))
        total = (
            w_embed * embed_anom +
            w_feat * feat_anom +
            w_struct * struct_score +
            w_conf * conf_risk
        )
        return int(np.clip(total * 100.0, 0.0, 100.0))

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "LegalAnomalyDetector":
        return joblib.load(path)
