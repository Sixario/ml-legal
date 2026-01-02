from __future__ import annotations

from typing import Dict, List, Tuple, Any
import numpy as np


class ExplainabilityEngine:
    def __init__(self, feature_names: List[str] | None = None):
        self.feature_names = feature_names or []

    def rf_importance(self, rf_model) -> List[Tuple[str, float]]:
        if not hasattr(rf_model, "feature_importances_"):
            return []
        imps = rf_model.feature_importances_
        names = self.feature_names or [f"f{i}" for i in range(len(imps))]
        pairs = list(zip(names, imps))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return [(n, float(v)) for n, v in pairs]

    def top_features_for_case(self, x_row: np.ndarray, top_k: int = 7) -> List[Tuple[int, float]]:
        # purely magnitude-based (model-agnostic) local rationale
        mags = np.abs(x_row)
        idx = np.argsort(-mags)[:top_k]
        return [(int(i), float(mags[i])) for i in idx]

    def explain(
        self,
        prediction: str,
        confidence: float,
        risk: int,
        top_global: List[Tuple[str, float]],
        citations: Dict[str, List[str]] | None = None,
    ) -> Dict[str, Any]:
        return {
            "predicted_outcome": prediction,
            "confidence": float(confidence),
            "risk_score_0_100": int(risk),
            "top_global_features": top_global[:8],
            "citation_summary": {
                "types": sorted(list((citations or {}).keys())),
                "total": int(sum(len(v) for v in (citations or {}).values())),
            },
        }
