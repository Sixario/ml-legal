"""
Enhanced Legal AI Prediction Engine with Full Model Integration
Fixed version with proper predict() and predict_outcome() methods
"""

from __future__ import annotations

import os
import json
from typing import Dict, Any, List
import numpy as np
import pandas as pd

from config import SYSTEM_CONFIG
from legal_preprocessor import LegalTextPreprocessor
from feature_engineer import LegalFeatureEngineer
from embedding_generator import LongContextEmbeddingGenerator
from hybrid_classifier import HybridClassifier
from anomaly_detector import LegalAnomalyDetector
from confidence_scorer import ConfidenceScorer
from explainability import ExplainabilityEngine


class LegalAIPredictionEngine:
    """Complete inference engine using all trained models"""

    def __init__(self, artifacts_dir: str = None):
        self.artifacts_dir = artifacts_dir or SYSTEM_CONFIG.data.artifacts_dir
        self.device = "cuda" if SYSTEM_CONFIG.embed.device == "cuda" else "cpu"
        print(f"[Engine] Loading models from {self.artifacts_dir}...")

        # Load preprocessor
        self.preprocessor = LegalTextPreprocessor(
            spacy_model=SYSTEM_CONFIG.preprocess.spacy_model,
            spacy_max_chars=SYSTEM_CONFIG.preprocess.spacy_max_chars
        )

        # Load feature engineer
        fe_path = os.path.join(self.artifacts_dir, "feature_engineer.joblib")
        if os.path.exists(fe_path):
            self.feature_engineer = LegalFeatureEngineer.load(fe_path)
            print("[Engine] ✓ Feature engineer loaded")
        else:
            raise FileNotFoundError(f"Feature engineer not found: {fe_path}")

        # Load embedding generator
        self.embedding_generator = LongContextEmbeddingGenerator(
            model_name=SYSTEM_CONFIG.embed.model_name,
            device=self.device,
            max_seq_len=SYSTEM_CONFIG.embed.max_seq_len,
            overlap=SYSTEM_CONFIG.embed.overlap,
            max_chunks=SYSTEM_CONFIG.embed.max_chunks,
            aggregation=SYSTEM_CONFIG.embed.aggregation,
        )
        print("[Engine] ✓ Embedding generator loaded")

        # Load classifier
        clf_path = os.path.join(self.artifacts_dir, "hybrid_classifier.pt")
        if os.path.exists(clf_path):
            self.classifier = HybridClassifier(
                embedding_dim=self.embedding_generator.dim,
                hidden=SYSTEM_CONFIG.clf.mlp_hidden,
                dropout=SYSTEM_CONFIG.clf.dropout,
                device=self.device,
            )
            self.classifier.load(clf_path, device=self.device)
            print("[Engine] ✓ Hybrid classifier loaded")
        else:
            raise FileNotFoundError(f"Classifier not found: {clf_path}")

        # Load anomaly detector
        ad_path = os.path.join(self.artifacts_dir, "anomaly_detector.joblib")
        if os.path.exists(ad_path):
            self.anomaly_detector = LegalAnomalyDetector.load(ad_path)
            print("[Engine] ✓ Anomaly detector loaded")
        else:
            raise FileNotFoundError(f"Anomaly detector not found: {ad_path}")

        # Initialize confidence scorer
        self.confidence_scorer = ConfidenceScorer(
            w_peak=SYSTEM_CONFIG.conf.w_peak,
            w_entropy=SYSTEM_CONFIG.conf.w_entropy
        )

        # Initialize explainability engine
        self.explainability = ExplainabilityEngine(
            feature_names=self.feature_engineer.feature_names()
        )

        # Load top features if available
        self.top_features = []
        top_path = os.path.join(SYSTEM_CONFIG.data.reports_dir, "top_features.json")
        if os.path.exists(top_path):
            with open(top_path, "r") as f:
                self.top_features = json.load(f)

        print("[Engine] ✓ All models loaded successfully")

    def preprocess_case(self, case_title: str, case_text: str) -> pd.DataFrame:
        """Preprocess a single case"""
        processed = self.preprocessor.preprocess_one(
            case_id="predict_case",
            case_title=case_title,
            case_text=case_text,
            remove_boilerplate=SYSTEM_CONFIG.preprocess.remove_boilerplate,
            normalize_whitespace=SYSTEM_CONFIG.preprocess.normalize_whitespace,
        )

        # Create DataFrame with flattened stats
        df = pd.DataFrame([processed])
        stats_df = pd.json_normalize(df["stats"])
        df = pd.concat([df.drop(columns=["stats"]), stats_df], axis=1)
        return df

    def predict(self, case_title: str, case_text: str) -> Dict[str, Any]:
        """
        Simple predict method for compatibility with stream.py
        Alias for predict_case_outcome()
        """
        return self.predict_case_outcome(case_title, case_text)

    def predict_case_outcome(self, case_title: str, case_text: str) -> Dict[str, Any]:
        """
        Complete prediction pipeline for a single case
        
        Returns comprehensive results including:
        - Predicted outcome
        - Confidence scores
        - Error risk assessment
        - Structural flags
        - Citations found
        - Explanation
        """
        # Preprocess
        df = self.preprocess_case(case_title, case_text)

        # Generate features
        X_features = self.feature_engineer.transform(df)

        # Generate embeddings
        X_embeddings = self.embedding_generator.embed_document(df["cleaned_text"].iloc[0])
        X_embeddings = X_embeddings.reshape(1, -1)

        # Predict
        probs = self.classifier.predict_proba(X_embeddings, X_features)
        prediction = self.classifier.predict(X_embeddings, X_features)[0]

        # Confidence scoring
        confidence_score = self.confidence_scorer.confidence(probs)[0]
        confidence_cat = self.confidence_scorer.category(confidence_score)

        # Ensemble agreement
        ensemble_agreement = self.classifier.ensemble_agreement(X_embeddings, X_features)[0]

        # Anomaly detection
        embed_anomaly = self.anomaly_detector.embedding_score(X_embeddings)[0]
        feat_anomaly = self.anomaly_detector.feature_score(X_features)[0]
        struct_score = self.anomaly_detector.structural_score(df.iloc[0].to_dict())

        # Error risk
        error_risk = self.anomaly_detector.error_risk_0_100(
            embed_anom=embed_anomaly,
            feat_anom=feat_anomaly,
            struct_score=struct_score,
            confidence=confidence_score,
            w_embed=SYSTEM_CONFIG.anomaly.w_embed,
            w_feat=SYSTEM_CONFIG.anomaly.w_feat,
            w_struct=SYSTEM_CONFIG.anomaly.w_struct,
            w_conf=SYSTEM_CONFIG.anomaly.w_conf,
        )

        # Structural flags
        structural_flags = self.anomaly_detector.structural_flags(df.iloc[0].to_dict())

        # Top local features
        top_local = self.explainability.top_features_for_case(X_features[0], top_k=7)

        # Build explanation
        explanation = self.explainability.explain(
            prediction=prediction,
            confidence=confidence_score,
            risk=error_risk,
            top_global=self.top_features,
            citations=df["citations"].iloc[0],
        )

        # Outcome probabilities
        outcome_probs = {
            label: float(prob)
            for label, prob in zip(self.classifier.le.classes_, probs[0])
        }

        return {
            "predicted_outcome": prediction,
            "confidence": {
                "value": float(confidence_score),
                "category": confidence_cat,
                "ensemble_agreement": float(ensemble_agreement),
            },
            "outcome_probabilities": outcome_probs,
            "risk": {
                "error_risk_0_100": int(error_risk),
                "embedding_anomaly": float(embed_anomaly),
                "feature_anomaly": float(feat_anomaly),
                "structural_score": float(struct_score),
            },
            "structural_flags": structural_flags,
            "citations": df["citations"].iloc[0],
            "document_stats": {
                "n_words": int(df["n_words"].iloc[0]),
                "n_sentences": int(df["n_sentences"].iloc[0]),
                "avg_words_per_sentence": float(df["avg_words_per_sentence"].iloc[0]),
                "total_citations": int(df["total_citations"].iloc[0]),
                "citation_density": float(df["citation_density"].iloc[0]),
            },
            "explanation": explanation,
            "top_local_features": [
                {
                    "index": idx,
                    "name": self.feature_engineer.feature_names()[idx],
                    "magnitude": mag,
                }
                for idx, mag in top_local
            ],
        }

    def detect_legal_errors(self, case_text: str) -> Dict[str, Any]:
        """
        Detect structural and content errors in legal documents
        """
        df = self.preprocess_case("", case_text)
        stats = df.iloc[0].to_dict()
        structural_flags = self.anomaly_detector.structural_flags(stats)

        errors = []
        warnings = []

        # Critical errors
        if structural_flags["too_short_document"]:
            errors.append(
                f"Document is too short ({int(stats['n_words'])} words). "
                f"Minimum: {self.anomaly_detector.short_doc_words}"
            )
        if structural_flags["too_long_document"]:
            warnings.append(
                f"Document is unusually long ({int(stats['n_words'])} words). "
                f"Maximum: {self.anomaly_detector.long_doc_words}"
            )

        # Warnings
        if structural_flags["high_citation_density"]:
            warnings.append(
                f"Unusually high citation density ({stats['citation_density']:.3f})"
            )
        if structural_flags["too_simple_sentences"]:
            warnings.append(
                f"Sentences are too simple "
                f"(avg {stats['avg_words_per_sentence']:.1f} words/sentence)"
            )
        if structural_flags["overly_complex_sentences"]:
            warnings.append(
                f"Sentences are overly complex "
                f"(avg {stats['avg_words_per_sentence']:.1f} words/sentence)"
            )

        return {
            "has_errors": len(errors) > 0,
            "errors": errors,
            "warnings": warnings,
            "structural_flags": structural_flags,
            "statistics": {
                "n_words": int(stats["n_words"]),
                "n_sentences": int(stats["n_sentences"]),
                "avg_words_per_sentence": float(stats["avg_words_per_sentence"]),
                "total_citations": int(stats["total_citations"]),
                "citation_density": float(stats["citation_density"]),
            },
        }

    def batch_predict(self, cases: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Predict outcomes for multiple cases efficiently
        
        Args:
            cases: List of dicts with 'case_title' and 'case_text' keys
        """
        results = []
        for i, case in enumerate(cases, 1):
            print(f"[Batch] Processing case {i}/{len(cases)}")
            result = self.predict_case_outcome(
                case.get("case_title", ""),
                case.get("case_text", "")
            )
            results.append(result)
        return results
