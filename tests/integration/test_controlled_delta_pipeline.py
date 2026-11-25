"""Controlled document changes propagate through chunks, cache, vectors and SQLite."""
import json

import numpy as np

from rag_release.chunk_config import ChunkBuildConfig
from rag_release.chunking import chunk_documents
from rag_release.corpus import apply_delta, corpus_fingerprint, validate_records
from rag_release.embedding import embed_chunks
from rag_release.io import write_chunks
from rag_release.manifest import canonical_hash, file_sha256
from rag_release.sparse import SparseIndex, build_sparse
from tests.unit.test_chunk_pipeline import WordTokenizer, configuration
from tests.unit.test_corpus_pipeline import article


def test_controlled_delta_reuses_only_unchanged_inputs_and_removes_stale_sparse_rows(tmp_path):
    spec, embedding = configuration()
    config = ChunkBuildConfig(chunker=spec, embedding=embedding)
    base = validate_records([
        article('kept', title='Stable', content='unchangedmarker stable evidence. ' * 4),
        article('updated', title='Before', content='outdatedmarker earlier evidence. ' * 4),
        article('deleted', title='Removed', content='deletedmarker historical evidence. ' * 4),
    ]).documents
    target = apply_delta(base, [
        {'op': 'update', 'doc_id': 'updated', 'document': article(
            'updated', title='After', content='correctedmarker revised evidence. ' * 4)},
        {'op': 'delete', 'doc_id': 'deleted'},
        {'op': 'add', 'doc_id': 'added', 'document': article(
            'added', title='New', content='addedmarker new evidence. ' * 4)},
    ], expected_base_sha256=corpus_fingerprint(base))
    encoded = []

    def encoder(texts):
        encoded.extend(texts)
        vectors = np.zeros((len(texts), embedding.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            vectors[row, int(canonical_hash(text)[:8], 16) % embedding.dimensions] = 1
        return vectors

    def build(documents, name):
        chunks = list(chunk_documents(documents, spec=spec, embedding=embedding,
                                      tokenizer=WordTokenizer()))
        source, vectors, sparse = (tmp_path / name / part for part in ('chunks', 'vectors', 'sparse'))
        write_chunks(chunks, source, {'operation': 'chunk',
                     'corpus_sha256': corpus_fingerprint(documents),
                     'config_sha256': canonical_hash(config.model_dump(mode='json')),
                     'implementation_sha256': 'a' * 64})
        embed_chunks(source, config=config, cache_directory=tmp_path / 'cache',
                     checkpoint_path=tmp_path / name / 'checkpoint.json',
                     output=vectors, encoder=encoder)
        report = build_sparse(source, config=config, output=sparse)
        return chunks, vectors, sparse, report

    old, old_vectors, old_sparse, old_report = build(base, 'base')
    base_bytes = file_sha256(old_sparse / 'index.sqlite')
    assert len(encoded) == len(old) == 3
    encoded.clear()
    new, new_vectors, new_sparse, report = build(target, 'target')
    assert len(encoded) == 2
    assert set(encoded) == {embedding.passage_prefix + c.text for c in new if c.doc_id != 'kept'}
    old_by_doc = {c.doc_id: c for c in old}
    new_by_doc = {c.doc_id: c for c in new}
    assert old_by_doc['kept'].chunk_id == new_by_doc['kept'].chunk_id
    assert old_by_doc['updated'].chunk_id != new_by_doc['updated'].chunk_id
    old_matrix = np.load(old_vectors / 'vectors.npy', allow_pickle=False)
    new_matrix = np.load(new_vectors / 'vectors.npy', allow_pickle=False)
    np.testing.assert_array_equal(old_matrix[old.index(old_by_doc['kept'])],
                                  new_matrix[new.index(new_by_doc['kept'])])
    ids = [json.loads(line) for line in (new_vectors / 'chunk_ids.jsonl').read_text().splitlines()]
    assert ids == [c.chunk_id for c in new]
    with SparseIndex(new_sparse / 'index.sqlite', expected_sha256=report['sqlite_sha256'],
                     expected_count=len(new), expected_ids_sha256=report['chunk_ids_sha256']) as index:
        assert not index.search('deletedmarker', limit=5)
        assert not index.search('outdatedmarker', limit=5)
        assert index.search('correctedmarker', limit=5)[0][0] == new_by_doc['updated'].chunk_id
        assert index.search('addedmarker', limit=5)[0][0] == new_by_doc['added'].chunk_id
        assert not index.hydrate([old_by_doc['updated'].chunk_id, old_by_doc['deleted'].chunk_id])
    encoded.clear()
    repeated, repeated_vectors, repeated_sparse, repeated_report = build(target, 'replay')
    assert not encoded, 'An identical replay must perform zero encoder calls'
    assert repeated == new and repeated_report == report
    assert (repeated_vectors / 'vectors.npy').read_bytes() == (new_vectors / 'vectors.npy').read_bytes()
    assert (repeated_sparse / 'index.sqlite').read_bytes() == (new_sparse / 'index.sqlite').read_bytes()
    assert file_sha256(old_sparse / 'index.sqlite') == base_bytes == old_report['sqlite_sha256']
