from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    raw_csv_path: str = "data/raw/cases.csv"
    artifacts_dir: str = "artifacts"
    cache_dir: str = "artifacts/cache"
    reports_dir: str = "artifacts/reports"

    case_id_col: str = "case_id"
    outcome_col: str = "case_outcome"
    title_col: str = "case_title"
    text_col: str = "case_text"

    test_size: float = 0.15
    val_size: float = 0.10
    random_state: int = 42


@dataclass
class PreprocessConfig:
    min_chars: int = 200
    max_chars: int = 250_000
    remove_boilerplate: bool = True
    normalize_whitespace: bool = True
    spacy_model: str = "en_core_web_sm"
    spacy_max_chars: int = 40_000


@dataclass
class FeatureConfig:
    tfidf_max_features: int = 200
    tfidf_ngram_range: Tuple[int, int] = (1, 3)
    tfidf_min_df: int = 3
    tfidf_max_df: float = 0.9

    reasoning_markers: List[str] = field(default_factory=lambda: [
        "because", "therefore", "thus", "however", "notwithstanding",
        "accordingly", "we hold", "we conclude", "the court finds",
        "judgment", "affirmed", "reversed", "vacated", "remanded",
    ])


@dataclass
class EmbeddingConfig:
    model_name: str = "nlpaueb/legal-bert-base-uncased"
    device: str = "cuda"  # auto-fallback to cpu
    max_seq_len: int = 512
    overlap: int = 128
    max_chunks: int = 10
    aggregation: str = "mean"  # mean | max | norm_weighted


@dataclass
class ClassifierConfig:
    mlp_hidden: Tuple[int, int, int] = (256, 128, 64)
    dropout: float = 0.10
    epochs: int = 4
    batch_size: int = 16
    lr: float = 2e-4

    rf_estimators: int = 250
    rf_max_depth: int = 18

    svm_kernel: str = "rbf"
    svm_C: float = 2.0

    neural_weight: float = 0.55
    classical_weight: float = 0.45


@dataclass
class AnomalyConfig:
    contamination: float = 0.05
    iso_estimators: int = 200
    ocsvm_nu: float = 0.05

    citation_density_hi: float = 0.20
    sentence_len_hi: float = 50.0
    sentence_len_lo: float = 5.0
    short_doc_words: int = 250
    long_doc_words: int = 12000

    w_embed: float = 0.30
    w_feat: float = 0.25
    w_struct: float = 0.20
    w_conf: float = 0.25


@dataclass
class ConfidenceConfig:
    w_peak: float = 0.45
    w_entropy: float = 0.55


@dataclass
class SystemConfig:
    data: DataConfig = field(default_factory=DataConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    embed: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    clf: ClassifierConfig = field(default_factory=ClassifierConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    conf: ConfidenceConfig = field(default_factory=ConfidenceConfig)

    def ensure_dirs(self) -> None:
        os.makedirs(self.data.artifacts_dir, exist_ok=True)
        os.makedirs(self.data.cache_dir, exist_ok=True)
        os.makedirs(self.data.reports_dir, exist_ok=True)


SYSTEM_CONFIG = SystemConfig()
SYSTEM_CONFIG.ensure_dirs()
