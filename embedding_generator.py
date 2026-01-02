from __future__ import annotations

import hashlib
import os
import time
from typing import List

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from transformers.utils import logging as hf_logging


class LongContextEmbeddingGenerator:
    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        max_seq_len: int = 512,
        overlap: int = 128,
        max_chunks: int = 10,
        aggregation: str = "mean",
    ):
        # Make transformers quieter (keeps your own prints).
        hf_logging.set_verbosity_error()

        self.model_name = model_name
        self.max_seq_len = int(max_seq_len)
        self.overlap = int(overlap)
        self.max_chunks = int(max_chunks)
        self.aggregation = aggregation

        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        print(f"[embed] Loading transformer on device={self.device} model={model_name} ...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self.dim = int(self.model.config.hidden_size)
        print(f"[embed] Model loaded. hidden_size={self.dim}")

    def _hash(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()

    def chunk(self, text: str) -> List[str]:
        """
        Clean chunking without triggering the "sequence length > 512" warning.
        We tokenize once (no truncation), then slice token ids into windows.
        We reserve 2 tokens worth of space for special tokens added later by the tokenizer.
        """
        token_ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]

        if not token_ids:
            return [""]

        stride = max(1, self.max_seq_len - self.overlap)
        max_body = max(1, self.max_seq_len - 2)  # reserve for [CLS]/[SEP]
        chunks: List[str] = []

        for start in range(0, len(token_ids), stride):
            end = start + max_body
            chunk_tokens = token_ids[start:end]
            chunks.append(self.tokenizer.decode(chunk_tokens))

        if len(chunks) > self.max_chunks:
            idxs = np.linspace(0, len(chunks) - 1, self.max_chunks).round().astype(int).tolist()
            chunks = [chunks[i] for i in idxs]

        return chunks

    @torch.no_grad()
    def embed_chunk(self, chunk_text: str) -> np.ndarray:
        inp = self.tokenizer(
            chunk_text,
            truncation=True,
            max_length=self.max_seq_len,
            padding="max_length",
            return_tensors="pt",
        )
        inp = {k: v.to(self.device) for k, v in inp.items()}
        out = self.model(**inp).last_hidden_state  # (1, L, H)
        cls = out[:, 0, :].detach().cpu().numpy()[0]
        return cls.astype(np.float32)

    def aggregate(self, chunk_embs: np.ndarray) -> np.ndarray:
        if chunk_embs.ndim != 2:
            return chunk_embs
        if self.aggregation == "max":
            return chunk_embs.max(axis=0)
        if self.aggregation == "norm_weighted":
            norms = np.linalg.norm(chunk_embs, axis=1)
            w = norms / max(1e-9, norms.sum())
            return (chunk_embs * w[:, None]).sum(axis=0)
        return chunk_embs.mean(axis=0)

    def embed_document(self, text: str) -> np.ndarray:
        chunks = self.chunk(text)
        embs = np.vstack([self.embed_chunk(c) for c in chunks])
        return self.aggregate(embs)

    def embed_with_cache(self, texts: List[str], cache_dir: str, log_every: int = 50, label: str = "embed") -> np.ndarray:
        os.makedirs(cache_dir, exist_ok=True)
        out = []

        total = len(texts)
        t0 = time.time()
        cache_hits = 0

        for i, t in enumerate(texts, start=1):
            h = self._hash(t)
            fp = os.path.join(cache_dir, f"{h}.npy")

            if os.path.exists(fp):
                out.append(np.load(fp))
                cache_hits += 1
            else:
                e = self.embed_document(t)
                np.save(fp, e)
                out.append(e)

            if (i == 1) or (i % log_every == 0) or (i == total):
                elapsed = time.time() - t0
                rate = i / max(1e-9, elapsed)
                remaining = (total - i) / max(1e-9, rate)
                hit_rate = 100.0 * cache_hits / max(1, i)
                print(
                    f"[{label}] {i}/{total} docs | {rate:.2f} docs/s | ETA {remaining/60:.1f} min | cache hit {hit_rate:.1f}%"
                )

        return np.vstack(out)
