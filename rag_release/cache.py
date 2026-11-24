"""Atomic, immutable embedding batches keyed by ordered input and full encoder identity."""
import errno
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from rag_release.manifest import (
    EmbeddingSpec, Sha256, canonical_bytes, canonical_hash, file_sha256,
    stage_fingerprint, validate_vectors,
)


class EmbeddingCache:
    def __init__(self, root: Path, embedding: EmbeddingSpec, chunker_fingerprint: str):
        self.root = Path(root).resolve()
        self.embedding = embedding
        self.chunker_fingerprint = TypeAdapter(Sha256).validate_python(chunker_fingerprint)
        self.identity = canonical_hash({
            "embedding": embedding.model_dump(mode="json"),
            "chunker": self.chunker_fingerprint,
        })
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry(self, texts: list[str]) -> tuple[str, Path]:
        if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Embedding inputs must be nonempty strings")
        key = stage_fingerprint("embedding", texts, {"identity": self.identity})
        return key, self.root / key

    def _metadata(self, key, rows, vectors_path):
        return {
            "format": 1, "fingerprint": key, "encoder_fingerprint": self.identity,
            "rows": rows, "dimensions": self.embedding.dimensions, "dtype": "float32",
            "vectors_sha256": file_sha256(vectors_path),
        }

    def load(self, texts: list[str]) -> np.ndarray | None:
        key, entry = self._entry(texts)
        if entry.is_symlink():
            raise ValueError("Cache entry must not be a symbolic link")
        vector_path, metadata_path = entry / "vectors.npy", entry / "metadata.json"
        if not entry.exists() or not vector_path.is_file() or not metadata_path.is_file():
            return None
        if vector_path.is_symlink() or metadata_path.is_symlink() or metadata_path.stat().st_size > 8192:
            raise ValueError("Invalid cache metadata")
        try:
            metadata = json.loads(metadata_path.read_bytes())
            if metadata != self._metadata(key, len(texts), vector_path):
                raise ValueError("Cache identity or checksum mismatch")
            vectors = np.load(vector_path, allow_pickle=False, mmap_mode="r")
            if vectors.shape != (len(texts), self.embedding.dimensions) or vectors.dtype != np.float32:
                raise ValueError("Cached vectors have an invalid shape or dtype")
            if not np.isfinite(vectors).all():
                raise ValueError("Cached vectors contain nonfinite values")
            norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
            if not np.allclose(norms, 1.0, rtol=0, atol=1e-5):
                raise ValueError("Cached vectors are not normalized")
            return np.array(vectors, copy=True)
        except (OSError, TypeError, KeyError) as exc:
            raise ValueError("Unreadable embedding cache") from exc

    def _reuse(self, texts, vectors, entry):
        existing = self.load(texts)
        if existing is None or not np.array_equal(existing, vectors):
            raise ValueError("A completed cache entry cannot be overwritten")
        return entry

    def write(self, texts: list[str], vectors) -> Path:
        key, entry = self._entry(texts)
        values = validate_vectors(vectors, rows=len(texts), dimensions=self.embedding.dimensions)
        if entry.exists() or entry.is_symlink():
            return self._reuse(texts, values, entry)
        with tempfile.TemporaryDirectory(prefix=".cache-", dir=self.root) as temporary:
            staging = Path(temporary)
            vector_path = staging / "vectors.npy"
            with vector_path.open("wb") as handle:
                np.save(handle, values, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            metadata = self._metadata(key, len(texts), vector_path)
            with (staging / "metadata.json").open("wb") as handle:
                handle.write(canonical_bytes(metadata))
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.rename(staging, entry)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                return self._reuse(texts, values, entry)
        return entry
