"""Token-bounded chunks with stable content IDs and original source spans."""
import bisect
import re
from collections.abc import Iterable, Iterator

from pydantic import Field

from rag_release.corpus import Document, DocumentId
from rag_release.manifest import (
    ChunkerSpec, EmbeddingSpec, FrozenModel, Sha256, canonical_hash,
)


class Chunk(FrozenModel):
    chunk_id: Sha256
    doc_id: DocumentId
    doc_sha256: Sha256
    chunker_fingerprint: Sha256
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    body: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    token_count: int = Field(gt=0)
    title: str
    url: str
    time: str
    year: int
    source: str
    category: str
    tickers: tuple[str, ...]


def load_tokenizer(spec: ChunkerSpec):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        spec.tokenizer, revision=spec.tokenizer_revision,
        use_fast=True, trust_remote_code=False, token=False,
    )
    if not tokenizer.is_fast:
        raise ValueError("Release chunking requires original-text offset mappings")
    return tokenizer


def chunk_documents(
    documents: Iterable[Document], *, spec: ChunkerSpec, embedding: EmbeddingSpec, tokenizer,
) -> Iterator[Chunk]:
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Chunking requires a fast tokenizer with source offsets")
    limit = min(spec.max_tokens, embedding.max_length)
    fingerprint = canonical_hash({
        "chunker": spec.model_dump(mode="json"), "max_length": embedding.max_length,
        "passage_prefix": embedding.passage_prefix,
    })
    for document in sorted(documents, key=lambda item: item.doc_id):
        prefix = f"Title: {document.title}\n"
        overhead = len(tokenizer(embedding.passage_prefix + prefix, add_special_tokens=True, verbose=False)["input_ids"])
        available = limit - overhead
        if available <= 0:
            raise ValueError("Document title exceeds the chunk token budget")
        offsets = tokenizer(document.content, add_special_tokens=False,
                            return_offsets_mapping=True, truncation=False, verbose=False)["offset_mapping"]
        if not offsets:
            raise ValueError("Document content has no token spans")
        ends = [end for _, end in offsets]
        document_hash = canonical_hash(document.model_dump(mode="json"))
        start, index = 0, 0
        while start < len(offsets):
            stop = min(start + available, len(offsets))
            begin_char, end_char = offsets[start][0], offsets[stop - 1][1]
            if spec.strategy == "sentence_aware" and stop < len(offsets):
                boundaries = [begin_char + match.end() for match in
                              re.finditer(r"[.!?…](?:\s+|$)|\n+", document.content[begin_char:end_char])]
                boundaries = [position for position in boundaries if position >= (begin_char + end_char) // 2]
                if boundaries:
                    stop = max(start + 1, min(stop, bisect.bisect_right(ends, boundaries[-1])))
            while stop > start:
                end_char = offsets[stop - 1][1]
                body = document.content[begin_char:end_char]
                text = prefix + body
                count = len(tokenizer(embedding.passage_prefix + text, add_special_tokens=True, verbose=False)["input_ids"])
                if count <= limit:
                    break
                stop -= 1
            if stop == start:
                raise ValueError("A source span cannot fit the token budget")
            data = {
                "doc_id": document.doc_id, "doc_sha256": document_hash,
                "chunker_fingerprint": fingerprint, "chunk_index": index,
                "text": text, "body": body, "start_offset": begin_char, "end_offset": end_char,
                "token_count": count, "title": document.title, "url": document.url,
                "time": document.time, "year": document.year, "source": document.source,
                "category": document.category, "tickers": document.tickers,
            }
            yield Chunk(chunk_id=canonical_hash(data), **data)
            index += 1
            if stop == len(offsets):
                break
            overlap = 0 if spec.strategy == "article_level" else min(spec.overlap_tokens, (stop - start) // 2)
            start = max(start + 1, stop - overlap)
