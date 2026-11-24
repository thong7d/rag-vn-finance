# ADR-001: Bind serving and evaluation to an immutable data release

## Status

Accepted contract. CLI construction, publication and serving migration are tracked in D2–D4.

## Date

2026-11-12

## Context

The historical corpus covers 2015–2024. The existing pipeline resumes embedding from a batch
counter without binding input texts or encoder settings. Serving loads an unpinned SQLite
file and a mutable Qdrant collection separately. A deployment can therefore mix incompatible
dense/sparse data, and an evaluation cannot reliably identify what users were served.

## Decision

Use a credential-free ReleaseManifest shared by pipeline, serving and evaluation. Its
release_id is SHA-256 over canonical UTF-8 JSON for every payload field. It binds corpus hash
and counts, chunker/tokenizer revisions, embedding model/revision/prefixes/dimension/batching,
sparse tokenizer, prompt hashes and generation limits, ordered provider configuration,
reranker/retrieval settings, full Hugging Face SQLite commit plus checksum/size, physical
Qdrant collection/count/ID/vector fingerprints, source commit and dependency lock hash.

As of 2026-11-16, new manifests use schema version 2 and require an explicit decomposition
provider/model/key reference/timeout, temperature and output-token limit. V1 was never promoted
and is refused for new serving packages; missing settings are not inferred from process defaults.
Existing schema-v1 corpus/chunk/vector/dense/publication reports retain their formats and bytes.
A changed decomposition setting changes release_id. This does not attest provider availability
or wire the configuration into serving; those remain D4 acceptance work.

Use frozen nested models and tuples rather than mutable dictionaries. Strict validation
refuses unknown fields and credential/provider mismatches. This follows the limitations of
[Pydantic model immutability](https://docs.pydantic.dev/latest/concepts/models/#faux-immutability).
Hub artifacts require full commit hashes, using the
[Hugging Face revision contract](https://huggingface.co/docs/huggingface_hub/guides/download#download-a-single-file).

Embedding batches are keyed by exact ordered texts plus all encoder and chunker settings.
A batch is normalized to finite float32 vectors, checksum-verified and published by atomic
directory rename only after both vectors and metadata have been flushed. Existing completed
entries are never overwritten. Readers disable NumPy pickle loading and refuse corrupt entries.
Checkpoint progress is advisory: every reused completed batch is verified, and a different
input/model fingerprint refuses resume. Interrupted unpublished batches remain cache misses.

## Alternatives considered

Mutable active aliases and latest Hub revisions simplify updates, but a request could observe
different releases across dense and sparse lookup. They are unsuitable as the release identity.

A single batch counter is compact, but cannot detect changed inputs, model revisions or a
truncated/corrupt vector file. Content-addressed batches cost more filesystem entries while
supporting verified resume and reuse of unchanged batches.

Signed manifests would add authenticity controls and key management. For this project,
content hashes provide integrity; trusted image digests and a pinned expected release ID
provide the deployment trust boundary. A hash alone does not authenticate its publisher.

## Consequences and evidence

The serving adapter must validate actual Qdrant collection membership, vector configuration
and SQLite contents before readiness. A matching collection name or a valid JSON manifest
alone is insufficient. Actual publication and deployment remain separate acceptance evidence.

Sixty-four focused manifest/cache/checkpoint tests pass, including concurrent writers,
interruption, changed input/model identity and corrupt vectors. A regression found that
re-normalizing cached float32 values could change one ULP; unit vectors within 1e-6 retain
their exact float32 representation so a read/write cycle is idempotent.

The legacy pipeline and serving adapters still use their prior paths until D2–D4 replace
them. No published corpus release or production quality score is claimed by these tests.
