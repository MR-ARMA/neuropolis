"""
Zero-VRAM Deterministic Hash Embedder & Optional CPU Neural Sentence Embedder.

Ensures identical semantic retrieval across CPU CI and 4 GB GPU workstations without
competing with the white-box LLM for CUDA VRAM.
"""

from __future__ import annotations

import hashlib
from typing import Any, List
import numpy as np


class DeterministicHashEmbedder:
    """L2-normalized word/trigram/bigram Blake2b projection embedder in R^{embedding_dim}."""

    def __init__(
        self,
        embedding_dim: int = 384,
        model_name: str = "BAAI/bge-small-en-v1.5",
        use_neural_backend: bool = False,
    ) -> None:
        self.embedding_dim: int = int(embedding_dim)
        self.model_name: str = str(model_name)
        self._neural_model: Any = None
        if use_neural_backend:
            try:
                from sentence_transformers import SentenceTransformer

                self._neural_model = SentenceTransformer(model_name, device="cpu")
            except Exception:
                self._neural_model = None

    def embed(self, text: str) -> np.ndarray:
        if self._neural_model is not None:
            vec = self._neural_model.encode(
                text, normalize_embeddings=True, show_progress_bar=False
            )
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape[0] == self.embedding_dim:
                return arr

        vec = np.zeros((self.embedding_dim,), dtype=np.float32)
        cleaned = (text or "").lower().strip()
        if not cleaned:
            return vec

        tokens = cleaned.split()
        features: List[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(tok[i : i + 3])
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h_val = int.from_bytes(digest, byteorder="little", signed=False)
            bucket = h_val % self.embedding_dim
            sign = 1.0 if ((h_val >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        return vec
