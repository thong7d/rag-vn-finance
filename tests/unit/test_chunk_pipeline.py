"""Content IDs and token budgets remain deterministic while retaining source metadata."""
import re
import pytest

from rag_release.chunking import chunk_documents
from rag_release.corpus import validate_records
from rag_release.manifest import ChunkerSpec, EmbeddingSpec
from tests.unit.test_corpus_pipeline import article
from tests.unit.test_release_manifest import payload


class WordTokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False, truncation=False, verbose=True):
        offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        result = {"input_ids": list(range(len(offsets) + (2 if add_special_tokens else 0)))}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


def configuration(strategy="sentence_aware"):
    data = payload()
    data["chunker"].update(strategy=strategy, max_tokens=32, overlap_tokens=4)
    return ChunkerSpec.model_validate(data["chunker"]), EmbeddingSpec.model_validate(data["embedding"])


def test_chunks_preserve_source_spans_metadata_and_bounded_model_inputs():
    document = validate_records([article(content="Bằng chứng lịch sử được giữ nguyên. " * 100)]).documents[0]
    spec, embedding = configuration()
    tokenizer = WordTokenizer()
    chunks = list(chunk_documents([document], spec=spec, embedding=embedding, tokenizer=tokenizer))
    assert len(chunks) > 1
    for index, chunk in enumerate(chunks):
        assert chunk.doc_id == document.doc_id and chunk.chunk_index == index
        assert chunk.title == document.title and chunk.url == document.url
        assert chunk.year == document.year and chunk.tickers == document.tickers
        assert document.content[chunk.start_offset:chunk.end_offset] == chunk.body
        assert chunk.body in chunk.text and document.title in chunk.text
        assert chunk.token_count <= spec.max_tokens
        assert len(tokenizer(embedding.passage_prefix + chunk.text, add_special_tokens=True)["input_ids"]) == chunk.token_count


def test_content_ids_are_reproducible_and_change_after_document_or_chunker_updates():
    base = validate_records([article()]).documents
    changed = validate_records([article(content="Changed source evidence. " * 30)]).documents
    spec, embedding = configuration()
    tokenizer = WordTokenizer()
    first = list(chunk_documents(base, spec=spec, embedding=embedding, tokenizer=tokenizer))
    repeated = list(chunk_documents(base, spec=spec, embedding=embedding, tokenizer=tokenizer))
    updated = list(chunk_documents(changed, spec=spec, embedding=embedding, tokenizer=tokenizer))
    assert first == repeated
    assert {chunk.chunk_id for chunk in first}.isdisjoint({chunk.chunk_id for chunk in updated})
    different = spec.model_dump()
    different["overlap_tokens"] = 2
    revised = list(chunk_documents(base, spec=ChunkerSpec.model_validate(different),
                                   embedding=embedding, tokenizer=tokenizer))
    assert {chunk.chunk_id for chunk in first}.isdisjoint({chunk.chunk_id for chunk in revised})


@pytest.mark.parametrize("field,value", [("revision", "9" * 40), ("max_length", 128)])
def test_build_config_refuses_tokenizer_or_input_limit_mismatch(field, value):
    from rag_release.chunk_config import ChunkBuildConfig
    data = payload()
    data["embedding"][field] = value
    with pytest.raises(ValueError):
        ChunkBuildConfig.model_validate({"chunker": data["chunker"], "embedding": data["embedding"]})


def test_input_document_order_does_not_change_chunk_order_or_ids():
    documents = validate_records([article("doc-a"), article("doc-b")]).documents
    spec, embedding = configuration("fixed_size")
    expected = list(chunk_documents(documents, spec=spec, embedding=embedding, tokenizer=WordTokenizer()))
    assert expected == list(chunk_documents(list(reversed(documents)), spec=spec,
                                           embedding=embedding, tokenizer=WordTokenizer()))
