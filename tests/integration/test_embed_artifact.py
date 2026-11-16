"""Embedding output is ordered, normalized, resumable and never partially published."""
import json
import math

import numpy as np
import pytest

from rag_release.embedding import embed_chunks
from rag_release.manifest import canonical_bytes, canonical_hash, file_sha256
from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunking import chunk_documents
from rag_release.corpus import validate_records
from rag_release.io import write_chunks
from tests.unit.test_chunk_pipeline import WordTokenizer, configuration
from tests.unit.test_corpus_pipeline import article


def source_with_small_batches(tmp_path):
    spec, embedding = configuration()
    config = ChunkBuildConfig(chunker=spec, embedding=embedding.model_copy(update={"batch_size": 2}))
    documents = validate_records([article(content=" ".join(
        f"Bằng chứng mã {index} tăng trưởng HPG." for index in range(40)
    ))])
    source = tmp_path / "chunks"
    write_chunks(chunk_documents(documents.documents, spec=spec, embedding=config.embedding,
                                 tokenizer=WordTokenizer()), source, {
        "operation": "chunk", "corpus_sha256": documents.fingerprint,
        "config_sha256": canonical_hash(config.model_dump(mode="json")),
        "implementation_sha256": "a" * 64,
    })
    return source, config


def vectors(texts):
    result = np.zeros((len(texts), 1024), dtype=np.float32)
    for index, text in enumerate(texts):
        result[index, 0] = len(text)
        result[index, 1] = 1
    return result


def test_embed_resumes_verified_batches_and_publishes_exact_chunk_order(tmp_path):
    source, config = source_with_small_batches(tmp_path)
    output, cache = tmp_path / "out", tmp_path / "cache"
    checkpoint = tmp_path / "progress.json"
    calls = []
    def interrupted(texts):
        calls.append(texts)
        if len(calls) == 2:
            raise RuntimeError("injected GPU interruption")
        return vectors(texts)
    with pytest.raises(RuntimeError, match="interruption"):
        embed_chunks(source, config=config, cache_directory=cache, checkpoint_path=checkpoint,
                     output=output, encoder=interrupted)
    assert not output.exists()
    assert json.loads(checkpoint.read_bytes())["completed_rows"] == 2

    resumed = []
    def encoder(texts):
        resumed.extend(texts)
        return vectors(texts)
    report = embed_chunks(source, config=config, cache_directory=cache, checkpoint_path=checkpoint,
                          output=output, encoder=encoder)
    chunks = [json.loads(line) for line in (source / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    values = np.load(output / "vectors.npy", allow_pickle=False)
    ids = [json.loads(line) for line in (output / "chunk_ids.jsonl").read_text().splitlines()]
    assert ids == [row["chunk_id"] for row in chunks]
    assert values.shape == (len(chunks), 1024) and values.dtype == np.float32
    assert np.allclose(np.linalg.norm(values, axis=1), 1)
    assert resumed == ["passage: " + row["text"] for row in chunks[2:]]
    assert all(not text.startswith("passage: passage: ") for text in resumed)
    assert report["vectors_sha256"] == file_sha256(output / "vectors.npy")
    assert report["chunk_ids_sha256"] == canonical_hash(sorted(ids))
    assert report["chunk_count"] == len(chunks)
    assert math.isclose(values[0, 0] / values[0, 1], len("passage: " + chunks[0]["text"]), rel_tol=1e-6)
    assert json.loads(checkpoint.read_bytes())["completed_rows"] == len(chunks)

    def forbidden(_):
        raise AssertionError("Verified cache should avoid GPU work")
    assert report == embed_chunks(source, config=config, cache_directory=cache, checkpoint_path=checkpoint,
                                  output=output, encoder=forbidden)


def test_embed_refuses_invalid_vectors_without_publishing_success_or_progress(tmp_path):
    source, config = source_with_small_batches(tmp_path)
    output, checkpoint = tmp_path / "out", tmp_path / "progress.json"
    with pytest.raises(ValueError):
        embed_chunks(source, config=config, cache_directory=tmp_path / "cache",
                     checkpoint_path=checkpoint, output=output,
                     encoder=lambda texts: np.zeros((len(texts), 1024), dtype=np.float32))
    assert not output.exists() and not checkpoint.exists()


def test_embed_verifies_all_chunk_ids_before_invoking_an_encoder(tmp_path):
    source, config = source_with_small_batches(tmp_path)
    path = source / "chunks.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[-1]["body"] += " corrupt"
    path.write_bytes(b"".join(canonical_bytes(row) + b"\n" for row in rows))
    report = json.loads((source / "report.json").read_bytes())
    report["chunks_sha256"] = file_sha256(path)
    (source / "report.json").write_bytes(canonical_bytes(report))
    calls = []
    def encoder(texts):
        calls.append(texts)
        return vectors(texts)
    with pytest.raises(ValueError):
        embed_chunks(source, config=config, cache_directory=tmp_path / "cache",
                     checkpoint_path=tmp_path / "progress.json", output=tmp_path / "out", encoder=encoder)
    assert calls == []


def test_embed_cli_uses_same_verified_pipeline(tmp_path, monkeypatch, capsys):
    from rag_release.__main__ import main
    from rag_release import embedding
    source, config = source_with_small_batches(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(embedding, "E5Encoder", lambda *_args, **_kwargs: vectors)
    output = tmp_path / "out"
    assert main(["embed", "--chunks", str(source), "--config", str(config_path),
                 "--cache", str(tmp_path / "cache"), "--checkpoint", str(tmp_path / "progress.json"),
                 "--output", str(output), "--device", "cpu"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["vectors_sha256"] == file_sha256(output / "vectors.npy")
