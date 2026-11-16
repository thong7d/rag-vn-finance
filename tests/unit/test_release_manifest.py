"""An immutable release and cache fingerprint must detect every bound input change."""
import copy
import json

import numpy as np
import pytest
from pydantic import ValidationError

from rag_release.manifest import ReleaseManifest, canonical_hash, stage_fingerprint, validate_vectors


def payload():
    return {
        "schema_version": 2,
        "corpus": {"sha256": "a" * 64, "document_count": 2, "start_year": 2015, "end_year": 2024},
        "chunker": {"strategy": "sentence_aware", "revision": "b" * 40, "max_tokens": 256,
                    "overlap_tokens": 32, "tokenizer": "intfloat/multilingual-e5-large",
                    "tokenizer_revision": "c" * 40},
        "embedding": {"model": "intfloat/multilingual-e5-large", "revision": "c" * 40,
                      "dimensions": 1024, "query_prefix": "query: ", "passage_prefix": "passage: ",
                      "normalized": True, "dtype": "float32", "batch_size": 32, "max_length": 512},
        "sparse": {"engine": "sqlite-fts5-bm25", "tokenizer": "whitespace_vi_v1",
                   "sqlite_tokenizer": "unicode61 remove_diacritics 0", "revision": "d" * 40},
        "prompts": {"generation_sha256": "e" * 64, "decomposition_sha256": "f" * 64,
                    "max_input_bytes": 24000, "max_output_tokens": 1024, "temperature": 0.2},
        "decomposition": {"provider": {"name": "decompose", "provider": "google",
                                       "model": "gemma-4-31b-it", "key_env": "GEMINI_API_KEY",
                                       "timeout_seconds": 8.0},
                          "temperature": 0.4, "max_output_tokens": 1024},
        "providers": ({"name": "primary", "provider": "google", "model": "pinned-model-id",
                       "key_env": "GEMINI_API_KEY", "timeout_seconds": 8.0},),
        "reranker": {"provider": "cohere", "model": "rerank-multilingual-v3.0", "timeout_seconds": 8.0},
        "retrieval": {"candidates": 30, "final_k": 5, "rrf_k": 60, "max_subqueries": 3, "parallel_queries": 2},
        "sqlite": {"repo_id": "test/release-index", "revision": "1" * 40, "filename": "release/bm25.db",
                   "sha256": "2" * 64, "size_bytes": 4096},
        "qdrant": {"distance": "Dot", "collection": "vn_finance_release_0123456789ab", "point_count": 3,
                   "chunk_ids_sha256": "3" * 64, "vectors_sha256": "6" * 64},
        "chunk_count": 3,
        "build": {"git_commit": "4" * 40, "lock_sha256": "5" * 64},
    }


def test_release_roundtrip_and_key_order_do_not_change_identity():
    data = payload()
    release = ReleaseManifest.create(**data)
    assert len(release.release_id) == 64
    assert release.release_id == ReleaseManifest.create(**dict(reversed(list(data.items())))).release_id
    assert ReleaseManifest.model_validate_json(release.model_dump_json()) == release


@pytest.mark.parametrize("section,field,value", [
    ("corpus", "sha256", "9" * 64), ("chunker", "max_tokens", 320),
    ("embedding", "revision", "9" * 40), ("embedding", "batch_size", 16),
    ("embedding", "query_prefix", "different: "), ("prompts", "generation_sha256", "9" * 64),
    ("sqlite", "revision", "9" * 40), ("sqlite", "sha256", "9" * 64),
    ("qdrant", "collection", "vn_finance_release_999999999999"),
    ("sparse", "tokenizer", "whitespace_vi_v2"), ("retrieval", "rrf_k", 30),
])
def test_each_model_data_prompt_and_index_change_invalidates_the_release(section, field, value):
    original = payload()
    changed = copy.deepcopy(original)
    changed[section][field] = value
    assert ReleaseManifest.create(**original).release_id != ReleaseManifest.create(**changed).release_id


def test_manifest_refuses_tampering_and_nested_mutation():
    release = ReleaseManifest.create(**payload())
    changed = json.loads(release.model_dump_json())
    changed["embedding"]["dimensions"] = 768
    with pytest.raises(ValidationError):
        ReleaseManifest.model_validate_json(json.dumps(changed))
    with pytest.raises(ValidationError):
        release.embedding.dimensions = 768
    assert isinstance(release.providers, tuple)


@pytest.mark.parametrize("section,field,value", [
    ("sqlite", "revision", "main"), ("embedding", "revision", "latest"),
    ("sqlite", "filename", "../outside.db"), ("sqlite", "filename", "/absolute.db"),
    ("qdrant", "collection", "active_alias"), ("qdrant", "point_count", 4),
    ("chunker", "overlap_tokens", 256),
])
def test_release_refuses_unpinned_or_inconsistent_artifacts(section, field, value):
    data = payload()
    data[section][field] = value
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)


def test_secrets_and_unknown_fields_cannot_enter_the_manifest():
    data = payload()
    data["providers"][0]["api_key"] = "fake-secret"
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)


def test_provider_cannot_receive_a_different_providers_credential():
    data = payload()
    data["providers"][0]["provider"] = "mistral"
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)


def test_cache_fingerprints_bind_ordered_inputs_and_configuration():
    original = stage_fingerprint("embedding", ["chunk-a", "chunk-b"], {"model_revision": "a" * 40})
    assert original != stage_fingerprint("embedding", ["chunk-b", "chunk-a"], {"model_revision": "a" * 40})
    assert original != stage_fingerprint("embedding", ["chunk-a", "chunk-b"], {"model_revision": "b" * 40})
    assert original != stage_fingerprint("chunking", ["chunk-a", "chunk-b"], {"model_revision": "a" * 40})
    with pytest.raises(ValueError):
        canonical_hash({"score": float("nan")})


@pytest.mark.parametrize("vectors,rows,dimension", [
    ([[1.0, 2.0]], 1, 3), ([[1.0, float("nan")]], 1, 2),
    ([[1.0, float("inf")]], 1, 2), ([[0.0, 0.0]], 1, 2),
    ([[1.0, 2.0]], 2, 2),
])
def test_vector_contract_rejects_wrong_shapes_nonfinite_and_zero_vectors(vectors, rows, dimension):
    with pytest.raises(ValueError):
        validate_vectors(vectors, rows=rows, dimensions=dimension)


def test_vector_contract_validates_before_normalizing():
    result = validate_vectors([[3.0, 4.0]], rows=1, dimensions=2)
    assert result.dtype == np.float32 and np.allclose(result, [[0.6, 0.8]])

def test_manifest_requires_an_explicit_dense_distance_metric():
    data = payload()
    data["qdrant"].pop("distance", None)
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)
