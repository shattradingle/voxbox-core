"""Local CPU text embedders for sqlite-vec semantic search."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Protocol

import numpy as np

DEFAULT_EMBED_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9']+")


class TextEmbedder(Protocol):
    """Protocol for local CPU text embedders producing L2-normalized float32 vectors."""

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> np.ndarray: ...


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Normalize a float32 vector to unit L2 length (zero vector on degenerate input)."""
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12 and math.isfinite(norm):
        return (vec / norm).astype(np.float32, copy=False)
    return np.zeros(vec.shape, dtype=np.float32)


class HashEmbedder:
    """Zero-download, ~0 MB extra-RAM local CPU embedder using signed n-gram feature hashing.

    Combines word unigrams, word bigrams, and character 3/4-grams into a unit L2 float32
    vector compatible with sqlite-vec cosine KNN. Deterministic across platforms.
    """

    def __init__(self, dim: int = DEFAULT_EMBED_DIM) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % self._dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def embed(self, text: str) -> np.ndarray:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return np.zeros(self._dim, dtype=np.float32)

        counts: dict[str, float] = {}
        for tok in tokens:
            counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 2.0
            padded = f"^{tok}$"
            if len(padded) >= 4:
                for i in range(len(padded) - 2):
                    g3 = f"c3:{padded[i : i + 3]}"
                    counts[g3] = counts.get(g3, 0.0) + 0.5
                for i in range(len(padded) - 3):
                    g4 = f"c4:{padded[i : i + 4]}"
                    counts[g4] = counts.get(g4, 0.0) + 0.7

        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            counts[bg] = counts.get(bg, 0.0) + 1.5

        vec = np.zeros(self._dim, dtype=np.float32)
        for feat, weight in counts.items():
            idx, sign = self._hash_feature(feat)
            vec[idx] += sign * math.log1p(weight)

        return l2_normalize(vec)


class OnnxEmbedder:
    """Optional local CPU ONNX transformer embedder (mean-pooled + L2-normalized).

    Expects `model_dir` containing `tokenizer.json` and either `onnx/model.onnx` or `model.onnx`.
    Intended to run strictly inside the isolated vec_worker subprocess so weights never enter
    the main daemon's RSS.
    """

    def __init__(self, model_dir: Path | str, *, max_length: int = 256, threads: int = 2) -> None:
        root = Path(model_dir)
        tok_path = root / "tokenizer.json"
        model_path = root / "onnx" / "model.onnx"
        if not model_path.is_file():
            model_path = root / "model.onnx"
        if not tok_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(
                f"ONNX embedder requires tokenizer.json and model.onnx under {root}"
            )

        import onnxruntime as ort
        import tokenizers

        self._tokenizer = tokenizers.Tokenizer.from_file(str(tok_path))
        self._tokenizer.enable_truncation(max_length=max_length)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        out_shape = self._session.get_outputs()[0].shape
        self._dim = (
            int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else DEFAULT_EMBED_DIM
        )

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> np.ndarray:
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(self._dim, dtype=np.float32)
        enc = self._tokenizer.encode(cleaned)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        hidden = self._session.run(None, feed)[0][0]
        weights = mask[0].astype(np.float32)[:, None]
        denom = float(weights.sum())
        pooled = (hidden * weights).sum(axis=0) / max(denom, 1.0)
        return l2_normalize(pooled.astype(np.float32, copy=False))
