from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Tuple[int, int, int], out_dim: int, dropout: float):
        super().__init__()
        h1, h2, h3 = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h2, h3), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h3, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class HybridClassifier:
    def __init__(
        self,
        embedding_dim: int,
        hidden: Tuple[int, int, int] = (256, 128, 64),
        dropout: float = 0.1,
        rf_estimators: int = 250,
        rf_max_depth: int = 18,
        svm_kernel: str = "rbf",
        svm_C: float = 2.0,
        neural_weight: float = 0.55,
        classical_weight: float = 0.45,
        device: str = "cuda",
    ):
        self.embedding_dim = embedding_dim
        self.hidden = hidden
        self.dropout = dropout
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        self.neural_weight = neural_weight
        self.classical_weight = classical_weight

        self.le = LabelEncoder()
        self.mlp: MLP | None = None
        self.rf = RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=rf_max_depth,
            random_state=42,
            n_jobs=-1
        )
        self.svm = SVC(kernel=svm_kernel, C=svm_C, probability=True, random_state=42)

        self.fitted = False

    def fit(self, embeddings: np.ndarray, engineered: np.ndarray, y: np.ndarray, epochs: int = 4, batch_size: int = 16, lr: float = 2e-4):
        y_enc = self.le.fit_transform(y)
        n_classes = int(len(self.le.classes_))

        self.mlp = MLP(self.embedding_dim, self.hidden, n_classes, self.dropout).to(self.device)
        opt = torch.optim.Adam(self.mlp.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()

        ds = TensorDataset(torch.tensor(embeddings, dtype=torch.float32), torch.tensor(y_enc, dtype=torch.long))
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

        self.mlp.train()
        for _ in range(epochs):
            for xb, yb in dl:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                logits = self.mlp(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
        self.mlp.eval()

        self.rf.fit(engineered, y_enc)
        self.svm.fit(engineered, y_enc)

        self.fitted = True

    @torch.no_grad()
    def _mlp_proba(self, embeddings: np.ndarray) -> np.ndarray:
        assert self.mlp is not None
        xb = torch.tensor(embeddings, dtype=torch.float32).to(self.device)
        logits = self.mlp(xb)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        return probs

    def predict_proba(self, embeddings: np.ndarray, engineered: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("HybridClassifier not fitted.")
        p_neural = self._mlp_proba(embeddings)
        p_rf = self.rf.predict_proba(engineered)
        p_svm = self.svm.predict_proba(engineered)
        p_classical = 0.5 * (p_rf + p_svm)

        p = self.neural_weight * p_neural + self.classical_weight * p_classical
        return p

    def predict(self, embeddings: np.ndarray, engineered: np.ndarray) -> np.ndarray:
        p = self.predict_proba(embeddings, engineered)
        y_idx = np.argmax(p, axis=1)
        return self.le.inverse_transform(y_idx)

    def ensemble_agreement(self, embeddings: np.ndarray, engineered: np.ndarray) -> np.ndarray:
        p_neural = np.argmax(self._mlp_proba(embeddings), axis=1)
        p_rf = self.rf.predict(engineered)
        p_svm = self.svm.predict(engineered)
        votes = np.vstack([p_neural, p_rf, p_svm])  # (3, n)
        # agreement ratio with majority vote
        maj = []
        for i in range(votes.shape[1]):
            vals, cnt = np.unique(votes[:, i], return_counts=True)
            maj.append(cnt.max() / 3.0)
        return np.array(maj, dtype=float)

    def save(self, path: str) -> None:
        if not self.fitted:
            raise RuntimeError("Train before saving.")
        payload = {
            "embedding_dim": self.embedding_dim,
            "hidden": self.hidden,
            "dropout": self.dropout,
            "neural_weight": self.neural_weight,
            "classical_weight": self.classical_weight,
            "label_encoder": self.le,
            "rf": self.rf,
            "svm": self.svm,
            "mlp_state": self.mlp.state_dict() if self.mlp else None,
        }
        torch.save(payload, path)

    def load(self, path: str, device: str = "cuda") -> None:
       # payload = torch.load(path, map_location="cpu")
        payload = torch.load(path, map_location="cpu", weights_only=False)

        self.embedding_dim = payload["embedding_dim"]
        self.hidden = tuple(payload["hidden"])
        self.dropout = float(payload["dropout"])
        self.neural_weight = float(payload["neural_weight"])
        self.classical_weight = float(payload["classical_weight"])
        self.le = payload["label_encoder"]
        self.rf = payload["rf"]
        self.svm = payload["svm"]

        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        n_classes = len(self.le.classes_)
        self.mlp = MLP(self.embedding_dim, self.hidden, n_classes, self.dropout).to(self.device)
        self.mlp.load_state_dict(payload["mlp_state"])
        self.mlp.eval()
        self.fitted = True
