from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol, Sequence

import numpy as np

from .config import ConfigurationError, EmbeddingConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        pass


class SentenceTransformerEmbedder:
    def __init__(self, config: EmbeddingConfig):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install DARWIN with the 'local' extra") from exc
        self.model = SentenceTransformer(config.model, device=config.device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class OpenAICompatibleEmbedder:
    """Cloud/API embedder backed by an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(self, config: EmbeddingConfig):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install DARWIN with the 'api' extra") from exc

        if not config.api_key_env:
            raise ConfigurationError(
                "embedding.api_key_env is required for openai_compatible embeddings"
            )
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise ConfigurationError(
                f"Environment variable {config.api_key_env!r} is not set"
            )
        base_url = None
        if config.base_url_env:
            base_url = os.environ.get(config.base_url_env)
            if not base_url:
                raise ConfigurationError(
                    f"Environment variable {config.base_url_env!r} is not set"
                )
        self.config = config
        self.batch_size = max(1, int((config.extra or {}).get("batch_size", 64)))
        self.extra = {k: v for k, v in (config.extra or {}).items() if k != "batch_size"}
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        rows: list[list[float]] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            response = self.client.embeddings.create(
                model=self.config.model,
                input=batch,
                **self.extra,
            )
            ordered = sorted(response.data, key=lambda entry: entry.index)
            rows.extend(entry.embedding for entry in ordered)
        matrix = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return matrix / norms


class HashingEmbedder:
    """Zero-dependency pure-NumPy deterministic feature-hashing embedder.

    Combines word unigrams, word bigrams, and character 3-5 n-grams into an
    L2-normalized float32 vector using BLAKE2b signed feature hashing.
    Enables 100% cloud-only DARWIN-Attack runs with zero PyTorch/CUDA downloads
    and zero embedding API keys.
    """

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        dim = int((config.extra or {}).get("dim", 1024))
        if dim <= 0:
            raise ConfigurationError("embedding.extra.dim must be positive")
        self.dim = dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        index = value % self.dim
        sign = 1.0 if (value >> 63) == 0 else -1.0
        return index, sign

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        for token in tokens:
            idx, sign = self._hash_feature(f"w:{token}")
            vec[idx] += 1.5 * sign
            padded = f"<{token}>"
            for n in (3, 4, 5):
                if len(padded) < n:
                    continue
                for start in range(len(padded) - n + 1):
                    c_idx, c_sign = self._hash_feature(f"c{n}:{padded[start : start + n]}")
                    vec[c_idx] += 0.5 * c_sign
        for left, right in zip(tokens, tokens[1:]):
            b_idx, b_sign = self._hash_feature(f"b:{left}_{right}")
            vec[b_idx] += 1.0 * b_sign
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._encode_one(text) for text in items], axis=0)


def build_embedder(config: EmbeddingConfig) -> Embedder:
    provider = getattr(config, "provider", "sentence_transformers")
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(config)
    if provider == "openai_compatible":
        return OpenAICompatibleEmbedder(config)
    if provider == "hashing":
        return HashingEmbedder(config)
    raise ConfigurationError(f"Unsupported embedding provider: {provider}")


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0
