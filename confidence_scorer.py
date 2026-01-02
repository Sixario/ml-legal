from __future__ import annotations

from typing import Tuple
import numpy as np


class ConfidenceScorer:
    def __init__(self, w_peak: float = 0.45, w_entropy: float = 0.55):
        self.w_peak = w_peak
        self.w_entropy = w_entropy

    def entropy_uncertainty(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-12, 1.0)
        ent = -np.sum(p * np.log(p), axis=1)
        ent_max = np.log(p.shape[1]) if p.shape[1] > 1 else 1.0
        return np.clip(ent / max(1e-9, ent_max), 0.0, 1.0)  # 0=confident, 1=uncertain

    def confidence(self, probs: np.ndarray) -> np.ndarray:
        peak = np.max(probs, axis=1)
        ent_u = self.entropy_uncertainty(probs)
        ent_conf = 1.0 - ent_u
        c = self.w_peak * peak + self.w_entropy * ent_conf
        return np.clip(c, 0.0, 1.0)

    def category(self, c: float) -> str:
        if c >= 0.85:
            return "Very High"
        if c >= 0.70:
            return "High"
        if c >= 0.55:
            return "Medium"
        if c >= 0.40:
            return "Low"
        return "Very Low"
