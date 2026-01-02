from __future__ import annotations

import os
import json
import time
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns

from config import SYSTEM_CONFIG
from legal_preprocessor import LegalTextPreprocessor
from feature_engineer import LegalFeatureEngineer
from embedding_generator import LongContextEmbeddingGenerator
from hybrid_classifier import HybridClassifier
from anomaly_detector import LegalAnomalyDetector
from explainability import ExplainabilityEngine


def _move_rare_labels_to_train(
    df_temp: pd.DataFrame,
    df_train: pd.DataFrame,
    label_col: str,
    min_count: int = 2,
    max_show: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    If df_temp contains labels with < min_count samples, stratified split will fail.
    Strategy: move those rare rows from temp into train, then stratify the remaining temp.
    """
    vc = df_temp[label_col].value_counts(dropna=False)
    rare_labels = vc[vc < min_count].index.tolist()
    if not rare_labels:
        return df_temp, df_train

    rare_rows = df_temp[df_temp[label_col].isin(rare_labels)]
    df_temp2 = df_temp[~df_temp[label_col].isin(rare_labels)].reset_index(drop=True)
    df_train2 = pd.concat([df_train, rare_rows], ignore_index=True)
    show = rare_labels[:max_show]
    print(
        f"[split] Moved {len(rare_rows)} rare rows from temp -> train "
        f"(rare labels={len(rare_labels)}). Example labels: {show}"
    )
    return df_temp2, df_train2


def _stratified_split_safe(
    df: pd.DataFrame,
    label_col: str,
    test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Safe stratified split with fallback for rare labels.
    """
    vc = df[label_col].value_counts(dropna=False)
    rare_labels = vc[vc < 2].index.tolist()
    if rare_labels:
        df_rare = df[df[label_col].isin(rare_labels)]
        df_main = df[~df[label_col].isin(rare_labels)].reset_index(drop=True)

        if df_main.empty or df_main[label_col].nunique() < 2:
            print("[split] Too many rare labels; skipping stratify and using random split.")
            return train_test_split(
                df,
                test_size=test_size,
                random_state=random_state,
                shuffle=True,
                stratify=None,
            )

        train_main, temp = train_test_split(
            df_main,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
            stratify=df_main[label_col].astype(str).values,
        )

        train = pd.concat([train_main, df_rare], ignore_index=True)
        return train.reset_index(drop=True), temp.reset_index(drop=True)

    return train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=df[label_col].astype(str).values,
    )


def _balance_dataset(df: pd.DataFrame, label_col: str, target_size: int = None) -> pd.DataFrame:
    """
    Option 2: Balance dataset by resampling each class to equal size.
    - Downsample majority classes
    - Upsample minority classes (with replacement)
    """
    if target_size is None:
        # Target: median class size * 1.5 (balanced but not too much duplication)
        class_counts = df[label_col].value_counts()
        median_size = int(class_counts.median() * 1.5)
        target_size = max(median_size, 500)

    print(f"[balance] Target size per class: {target_size}")
    balanced_dfs = []

    for outcome in df[label_col].unique():
        df_class = df[df[label_col] == outcome]
        n_samples = len(df_class)

        if n_samples > target_size:
            # Downsample majority
            df_resampled = resample(
                df_class, n_samples=target_size, random_state=42, replace=False
            )
            action = "downsampled"
        else:
            # Upsample minority (with replacement)
            df_resampled = resample(
                df_class, n_samples=target_size, random_state=42, replace=True
            )
            action = "upsampled"

        balanced_dfs.append(df_resampled)
        print(f"[balance] {outcome}: {n_samples} → {target_size} ({action})")

    # Combine and shuffle
    df_balanced = pd.concat(balanced_dfs, ignore_index=True).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    print(f"[balance] Final balanced dataset size: {len(df_balanced)}")
    print(f"[balance] New distribution:")
    print(df_balanced[label_col].value_counts())

    return df_balanced


def run_training(csv_path: str = None) -> Dict[str, Any]:
    cfg = SYSTEM_CONFIG
    cfg.ensure_dirs()
    csv_path = csv_path or cfg.data.raw_csv_path

    t_global = time.time()
    print(f"[stage] Loading CSV: {csv_path}")
    df_raw = pd.read_csv(csv_path)
    print(f"[stage] Raw dataset rows: {len(df_raw)}")
    print(f"[stage] Original class distribution:")
    print(df_raw[cfg.data.outcome_col].value_counts())

    # ===== OPTION 1: CLASS MAPPING (10 → 3 classes) =====
    print("\n[stage] === OPTION 1: Applying class mapping (10 → 3 classes) ===")
    class_mapping = {
        "cited": "cited",
        "applied": "cited",
        "referred to": "cited",
        "followed": "cited",
        "affirmed": "cited",
        "approved": "cited",
        "considered": "discussed",
        "discussed": "discussed",
        "related": "discussed",
        "distinguished": "dismissed",
        "dismissed": "dismissed",
    }

    df_raw[cfg.data.outcome_col] = df_raw[cfg.data.outcome_col].map(
        lambda x: class_mapping.get(str(x).lower(), "discussed")
    )
    vc_mapped = df_raw[cfg.data.outcome_col].value_counts()
    print(f"[data] After mapping to 3 classes:")
    print(vc_mapped)

    for col in [
        cfg.data.case_id_col,
        cfg.data.outcome_col,
        cfg.data.title_col,
        cfg.data.text_col,
    ]:
        if col not in df_raw.columns:
            raise ValueError(f"Missing required column: {col}")

    # preprocess
    print("\n[stage] Preprocessing (with ETA)...")
    t0 = time.time()
    prep = LegalTextPreprocessor(
        cfg.preprocess.spacy_model, cfg.preprocess.spacy_max_chars
    )
    df_proc = prep.preprocess_dataframe(
        df_raw,
        case_id_col=cfg.data.case_id_col,
        title_col=cfg.data.title_col,
        text_col=cfg.data.text_col,
        outcome_col=cfg.data.outcome_col,
        remove_boilerplate=cfg.preprocess.remove_boilerplate,
        normalize_whitespace=cfg.preprocess.normalize_whitespace,
        log_every=200,
    )

    print(
        f"[stage] Preprocessing done in {(time.time() - t0) / 60:.1f} min | rows={len(df_proc)}"
    )

    # filter too short
    before = len(df_proc)
    df_proc = df_proc[df_proc["n_chars"] >= cfg.preprocess.min_chars].reset_index(
        drop=True
    )
    after = len(df_proc)
    print(f"[stage] Filtered short docs: {before} → {after}")

    # ===== OPTION 2: DATASET BALANCING (Resample 3 classes) =====
    print(f"\n[stage] === OPTION 2: Balancing dataset ===")
    print(f"[data] Before balancing:")
    print(df_proc[cfg.data.outcome_col].value_counts())
    df_proc = _balance_dataset(df_proc, label_col=cfg.data.outcome_col, target_size=None)

    # split train/temp
    print("\n[stage] Splitting train/val/test (rare-label safe)...")
    test_plus_val = cfg.data.test_size + cfg.data.val_size
    df_train, df_temp = _stratified_split_safe(
        df_proc,
        label_col=cfg.data.outcome_col,
        test_size=test_plus_val,
        random_state=cfg.data.random_state,
    )

    # second split temp -> val/test
    df_temp, df_train = _move_rare_labels_to_train(
        df_temp, df_train, label_col=cfg.data.outcome_col, min_count=2
    )

    if df_temp.empty or df_temp[cfg.data.outcome_col].nunique() < 2:
        print(
            "[split] Temp split not possible after moving rare labels; using all temp as test, no val."
        )
        df_val = df_temp.iloc[0:0].copy()
        df_test = df_temp.copy()
    else:
        val_ratio = cfg.data.val_size / (cfg.data.val_size + cfg.data.test_size)
        df_val, df_test = train_test_split(
            df_temp,
            test_size=1 - val_ratio,
            stratify=df_temp[cfg.data.outcome_col].astype(str).values,
            random_state=cfg.data.random_state,
            shuffle=True,
        )

    print(
        f"[stage] Split sizes: train={len(df_train)} val={len(df_val)} test={len(df_test)}"
    )

    # features
    print("\n[stage] Feature engineering (TF-IDF + handcrafted)...")
    t0 = time.time()
    fe = LegalFeatureEngineer(
        tfidf_max_features=cfg.features.tfidf_max_features,
        tfidf_ngram_range=cfg.features.tfidf_ngram_range,
        tfidf_min_df=cfg.features.tfidf_min_df,
        tfidf_max_df=cfg.features.tfidf_max_df,
        reasoning_markers=cfg.features.reasoning_markers,
    )

    Xf_train = fe.fit_transform(df_train)
    Xf_val = (
        fe.transform(df_val) if len(df_val) else np.zeros((0, Xf_train.shape[1]))
    )
    Xf_test = (
        fe.transform(df_test) if len(df_test) else np.zeros((0, Xf_train.shape[1]))
    )
    print(
        f"[stage] Feature engineering done in {(time.time() - t0) / 60:.1f} min | dim={Xf_train.shape[1]}"
    )

    # embeddings
    print("\n[stage] Embeddings (slow step)...")
    t0 = time.time()
    eg = LongContextEmbeddingGenerator(
        model_name=cfg.embed.model_name,
        device=cfg.embed.device,
        max_seq_len=cfg.embed.max_seq_len,
        overlap=cfg.embed.overlap,
        max_chunks=cfg.embed.max_chunks,
        aggregation=cfg.embed.aggregation,
    )

    Xe_train = eg.embed_with_cache(
        df_train["cleaned_text"].tolist(),
        cache_dir=cfg.data.cache_dir,
        log_every=25,
        label="train-emb",
    )
    Xe_val = (
        eg.embed_with_cache(
            df_val["cleaned_text"].tolist(),
            cache_dir=cfg.data.cache_dir,
            log_every=25,
            label="val-emb",
        )
        if len(df_val)
        else np.zeros((0, eg.dim), dtype=np.float32)
    )
    Xe_test = (
        eg.embed_with_cache(
            df_test["cleaned_text"].tolist(),
            cache_dir=cfg.data.cache_dir,
            log_every=25,
            label="test-emb",
        )
        if len(df_test)
        else np.zeros((0, eg.dim), dtype=np.float32)
    )
    print(
        f"[stage] Embeddings done in {(time.time() - t0) / 60:.1f} min | dim={Xe_train.shape[1]}"
    )

    # anomaly detector
    print("\n[stage] Training anomaly detector...")
    t0 = time.time()
    ad = LegalAnomalyDetector(
        contamination=cfg.anomaly.contamination,
        iso_estimators=cfg.anomaly.iso_estimators,
        ocsvm_nu=cfg.anomaly.ocsvm_nu,
        citation_density_hi=cfg.anomaly.citation_density_hi,
        sentence_len_hi=cfg.anomaly.sentence_len_hi,
        sentence_len_lo=cfg.anomaly.sentence_len_lo,
        short_doc_words=cfg.anomaly.short_doc_words,
        long_doc_words=cfg.anomaly.long_doc_words,
    )
    ad.fit(Xe_train, Xf_train)
    print(f"[stage] Anomaly detector done in {(time.time() - t0) / 60:.1f} min")

    # classifier
    print("\n[stage] Training hybrid classifier...")
    t0 = time.time()
    clf = HybridClassifier(
        embedding_dim=eg.dim,
        hidden=cfg.clf.mlp_hidden,
        dropout=cfg.clf.dropout,
        rf_estimators=cfg.clf.rf_estimators,
        rf_max_depth=cfg.clf.rf_max_depth,
        svm_kernel=cfg.clf.svm_kernel,
        svm_C=cfg.clf.svm_C,
        neural_weight=cfg.clf.neural_weight,
        classical_weight=cfg.clf.classical_weight,
        device=cfg.embed.device,
    )
    clf.fit(
        Xe_train,
        Xf_train,
        df_train[cfg.data.outcome_col].values,
        epochs=cfg.clf.epochs,
        batch_size=cfg.clf.batch_size,
        lr=cfg.clf.lr,
    )
    print(f"[stage] Hybrid classifier done in {(time.time() - t0) / 60:.1f} min")

    # eval
    print("\n[stage] === EVALUATION ===")
    y_val = df_val[cfg.data.outcome_col].values if len(df_val) else np.array([])
    y_test = df_test[cfg.data.outcome_col].values if len(df_test) else np.array([])

    metrics = {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_weighted": 0.0,
        "num_classes": len(clf.le.classes_),
        "classes": list(clf.le.classes_),
        "training_time_minutes": 0.0,
    }

    if len(y_val):
        y_pred_val = clf.predict(Xe_val, Xf_val)
        acc_val = accuracy_score(y_val, y_pred_val)
        f1_val = f1_score(y_val, y_pred_val, average="weighted", zero_division=0)
        print(f"[eval] Validation: Acc={acc_val:.4f} F1={f1_val:.4f}")

    if len(y_test):
        y_pred_test = clf.predict(Xe_test, Xf_test)
        acc_test = accuracy_score(y_test, y_pred_test)
        prec_test = precision_score(y_test, y_pred_test, average="weighted", zero_division=0)
        rec_test = recall_score(y_test, y_pred_test, average="weighted", zero_division=0)
        f1_test = f1_score(y_test, y_pred_test, average="weighted", zero_division=0)

        metrics["accuracy"] = float(acc_test)
        metrics["precision"] = float(prec_test)
        metrics["recall"] = float(rec_test)
        metrics["f1_weighted"] = float(f1_test)

        print(
            f"[eval] Test: Acc={acc_test:.4f} Prec={prec_test:.4f} Rec={rec_test:.4f} F1={f1_test:.4f}"
        )

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred_test)
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=clf.le.classes_,
            yticklabels=clf.le.classes_,
        )
        plt.title("Confusion Matrix (Test Set)")
        plt.ylabel("True")
        plt.xlabel("Predicted")
        cm_path = os.path.join(cfg.data.reports_dir, "confusion_matrix.png")
        plt.savefig(cm_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"[report] Confusion matrix saved: {cm_path}")

        # Classification report
        print("\n[eval] === Classification Report ===")
        print(
            classification_report(y_test, y_pred_test, zero_division=0)
        )

    # Save artifacts
    print("\n[stage] Saving artifacts...")
    fe.save(os.path.join(cfg.data.artifacts_dir, "feature_engineer.joblib"))
    ad.save(os.path.join(cfg.data.artifacts_dir, "anomaly_detector.joblib"))
    clf.save(os.path.join(cfg.data.artifacts_dir, "hybrid_classifier.pt"))

    metrics["training_time_minutes"] = (time.time() - t_global) / 60

    metrics_path = os.path.join(cfg.data.artifacts_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[report] Metrics saved: {metrics_path}")
    print(f"[stage] Total training time: {metrics['training_time_minutes']:.1f} min")

    return metrics


if __name__ == "__main__":
    metrics = run_training()
    print("\n" + "=" * 60)
    print("=== FINAL TRAINING RESULTS ===")
    print("=" * 60)
    print(json.dumps(metrics, indent=2))
    print("=" * 60)
