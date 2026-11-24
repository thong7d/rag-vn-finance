"""Resume complete, verified embedding batches for exactly one input/config fingerprint."""
import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from rag_release.cache import EmbeddingCache
from rag_release.manifest import FrozenModel, Sha256, canonical_bytes, stage_fingerprint


class EmbeddingCheckpoint(FrozenModel):
    format: Literal[1] = 1
    fingerprint: Sha256
    encoder_fingerprint: Sha256
    rows: int = Field(gt=0)
    dimensions: int = Field(gt=0)
    completed_rows: int = Field(ge=0)

    @model_validator(mode="after")
    def valid_progress(self):
        if self.completed_rows > self.rows:
            raise ValueError("Checkpoint progress exceeds its input size")
        return self


def _save_checkpoint(path: Path, state: EmbeddingCheckpoint) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(canonical_bytes(state.model_dump(mode="json")))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def encode_cached(
    texts: list[str], *, encoder: Callable[[list[str]], np.ndarray],
    cache: EmbeddingCache, checkpoint_path: Path,
) -> Iterator[np.ndarray]:
    if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Embedding input must contain nonempty texts")
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_symlink():
        raise ValueError("Checkpoint must not be a symbolic link")
    identity = stage_fingerprint("embedding-run", texts, {"encoder": cache.identity})
    completed = 0
    batch_size = cache.embedding.batch_size
    if checkpoint_path.exists():
        if checkpoint_path.stat().st_size > 4096:
            raise ValueError("Oversized checkpoint")
        previous = EmbeddingCheckpoint.model_validate_json(checkpoint_path.read_bytes())
        if (previous.fingerprint != identity or previous.encoder_fingerprint != cache.identity
                or previous.rows != len(texts) or previous.dimensions != cache.embedding.dimensions):
            raise ValueError("Checkpoint input or model identity has changed")
        completed = previous.completed_rows
        if completed != len(texts) and completed % batch_size:
            raise ValueError("Checkpoint progress is not a complete batch")
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        end = start + len(batch)
        values = cache.load(batch)
        if values is None:
            if end <= completed:
                raise ValueError("Checkpoint references a missing completed batch")
            vectors = encoder([cache.embedding.passage_prefix + text for text in batch])
            cache.write(batch, vectors)
            values = cache.load(batch)
            if values is None:
                raise ValueError("Embedding batch was not published")
        completed = max(completed, end)
        _save_checkpoint(checkpoint_path, EmbeddingCheckpoint(
            fingerprint=identity, encoder_fingerprint=cache.identity,
            rows=len(texts), dimensions=cache.embedding.dimensions, completed_rows=completed,
        ))
        yield values
