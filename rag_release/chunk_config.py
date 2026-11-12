"""Validated build inputs shared by CLI and GPU notebook jobs."""
from pydantic import model_validator

from rag_release.manifest import ChunkerSpec, EmbeddingSpec, FrozenModel


class ChunkBuildConfig(FrozenModel):
    chunker: ChunkerSpec
    embedding: EmbeddingSpec

    @model_validator(mode="after")
    def matching_encoder(self):
        if (self.chunker.tokenizer != self.embedding.model
                or self.chunker.tokenizer_revision != self.embedding.revision):
            raise ValueError("Chunker and encoder must use the same pinned tokenizer")
        if self.chunker.max_tokens > self.embedding.max_length:
            raise ValueError("Chunk budget exceeds the encoder input length")
        return self
