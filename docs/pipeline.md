# Versioned corpus pipeline

Use the Python 3.11 runtime lock. Install CPU pipeline dependencies with
`uv sync --frozen --group pipeline`. Runtime serving does not need that dependency group.

Implemented commands:

```text
python -m rag_release validate --input pipeline/data/processed/cleaned.parquet --output .artifacts/data/validated
python -m rag_release delta --base .artifacts/data/validated/documents.jsonl --batch delta.json --output .artifacts/data/delta
python -m rag_release chunk --input .artifacts/data/validated/documents.jsonl --config chunking.json --output .artifacts/chunks/candidate
python -m rag_release build-sparse --chunks .artifacts/chunks/candidate --config chunking.json --output .artifacts/sparse/candidate
python -m rag_release embed --chunks .artifacts/chunks/candidate --config chunking.json --cache .artifacts/embedding-cache --checkpoint .artifacts/progress.json --output .artifacts/vectors/candidate --device cuda
python -m rag_release build-dense --chunks .artifacts/chunks/candidate --vectors .artifacts/vectors/candidate --config chunking.json --qdrant-url http://127.0.0.1:56333 --output .artifacts/dense/candidate
```

Validation retains supplied doc_id values and derives missing IDs with the existing
SHA256(url)[:16] convention, preserving links to the QA corpus. Naive publication timestamps
use the project's UTC+07:00 source convention. Text is NFC-normalized while retaining case,
diacritics and internal whitespace. Invalid rows, identical duplicates and conflicting
document IDs receive explicit quarantine reasons. Conflicting versions are all excluded;
source row order cannot choose an arbitrary winner.

Artifacts are published as complete directories. Rerunning identical inputs/configuration
reuses identical output; a different artifact cannot overwrite an existing directory.
Reports contain hashes/counts and implementation fingerprints, without article content in logs.

A delta JSON contains base_sha256 and an operations array. Each operation has op
(add/update/delete), doc_id and a document for add/update. Add requires an absent ID,
update/delete require an existing ID, and duplicate operations for one ID are rejected.
Applying the same batch to the same immutable base reproduces the same corpus.

Chunking config contains the typed chunker and embedding objects from ReleaseManifest.
Both use the same full model/tokenizer commit. Token budgets include passage prefixes,
title context and special tokens. Every chunk retains its original body span and article
metadata; content IDs bind document content and chunker configuration. Sentence boundaries
are preferred within the token window. Oversized articles are split, including the
article_level strategy, so overflow text is retained.

The implementation uses
[fast tokenizer offset mappings](https://huggingface.co/docs/transformers/main_classes/tokenizer)
to retain source spans. SQLite build keeps complete original chunk JSON separately from
FTS tokens and uses [FTS5 BM25](https://www.sqlite.org/fts5.html#the_bm25_function)
with `unicode61 remove_diacritics 0`. Input file hashes, per-chunk content IDs, canonical
ordering, contiguous chunk indices and aggregate counts are checked before atomic publication.
The read-only reader checks the file hash/count/ID set and hydrates only requested IDs.
The embed command validates all chunk records before loading the encoder, resumes verified
batches and atomically publishes `vectors.npy`, ordered chunk IDs and a provenance report.
It uses the pinned E5 model in float32, masked mean pooling and unit normalization from the
[official model example](https://huggingface.co/intfloat/multilingual-e5-large#usage).
Inputs are never silently truncated. Install the separate worker group with
`uv sync --frozen --only-group gpu`; serving does not install Torch.
Four artifact tests cover interruption/resume, cache reuse, invalid vectors and corrupt input;
they use an injected encoder and do not prove a real GPU run.
GPU execution uses `scripts/kaggle_embedding_bootstrap.py` and
`scripts/run_gpu_embeddings.py`. The input bundle allowlists source, compressed chunks,
reports, config and hashed worker requirements. It excludes environment files and unrelated
workspace paths. A private notebook pins the job SHA256, checks every input file, installs
the worker in an isolated temporary environment, and requires CUDA. It records GPU/package
versions, a real-model batch/normalization canary, elapsed time and peak GPU allocation.
Encoding stops at a three-hour deadline; the notebook session is capped at four hours,
including installation. Checkpoints/cache are output artifacts, and no Hub/API token is needed.
The Kaggle connector lacks dataset creation, so the official CLI supplies that operation;
notebook execution/status use the connected Kaggle tools.
The dense builder validates complete vector artifacts, creates an isolated physical collection
and verifies every uploaded point/vector before marking the candidate complete. It uses
Dot on unit float32 vectors, requires exact IDs/count and refuses to repair a completed
but corrupt candidate. Use `QDRANT_BUILD_API_KEY` via environment for remote construction;
credentials are never CLI arguments or artifact fields. See ADR-002 for the verification contract.

The user authorized the private Kaggle input upload and a free GPU session up to four hours
on 2026-11-16. Dataset `phamtohng/finance-news-e5-input-20261116`, version 1, is verified private/READY.
The connector did not retain dataset attachments, so notebook submission uses the CLI too.
A diagnostic isolated an accidentally pinned CPU image; with the GPU image, driver initialization
and two T4 devices were confirmed. The encoding run uses Python 3.11.17 and the reviewed lock.
Version 6 completed successfully: 51,634 normalized float32 vectors of dimension 1,024,
encoded on a Tesla T4 in 2,273.408 seconds (including model setup). The real-model canary
passed; the downloaded full matrix, ordered IDs and input/config hashes were verified locally.
The vector SHA256 is `b3abe662464c7c517d0b479806f9e8d86617cbfb121d28927852f7a3b7881368`.
No GPU allocation remains reserved. Small raw reports are tracked in
[evidence/releases/historical-pinned-01](../evidence/releases/historical-pinned-01/README.md).
The full local Qdrant candidate contains 51,634 points and all IDs, document IDs and vectors
were read back and checked. After explicit authorization for the exact endpoint/payload,
the same candidate was built in the existing Qdrant Cloud cluster. All Cloud IDs, doc IDs
and float32 vectors were read back and matched before state became complete. An independent
post-check confirmed exact count 51,634, complete/green metadata and the unchanged 64,197-point
legacy collection. The physical collection is
`vn_finance_release_9a30ee0e6fa1184e8d044e8f05723e8e`. Both build reports and the Cloud
post-check receipt are tracked; no alias or serving release was promoted.
The `publish-sparse` command requires `HF_TOKEN` through environment, verifies the SQLite
file and embedded corpus/config metadata, and targets a private dataset repository.
It uploads one content-addressed SQLite path using optimistic parent-commit protection.
It then downloads the full pinned commit and checks size, SHA256, IDs/count and embedded
metadata before emitting a local publication receipt. Existing content paths are verified
and reused rather than overwritten; public repositories are refused without changing visibility.

```text
python -m rag_release publish-sparse --input .artifacts/sparse/candidate --repo-id YOUR_USER/finance-news-releases --output .artifacts/publication/candidate
```

Ten fake-Hub boundary tests cover private creation/reuse, checksum and embedded metadata
mismatches and the CLI. After separate explicit user authorization, the complete SQLite was
published to the private dataset `thong7d/finance-news-releases` at commit
`9ed3cbbc5633bfb95ba66274afd56a6762f2e4d8`, downloaded at that exact commit, and verified
against the local SHA256, size, 51,634 IDs and embedded corpus/config metadata. An independent
Hub read confirmed private visibility and only the approved SQLite plus Hub-generated
`.gitattributes`. The receipt is tracked with the other candidate evidence.
The local `package` command now validates complete chunk/vector/SQLite artifacts, including
all SQLite payload content IDs and sparse token rows, before combining their reports with a
pinned publication receipt and strict serving configuration. It verifies dense content identity,
all cross-artifact bindings and the actual lock bytes, then atomically writes `manifest.json`
and `report.json`. The report hashes the exact small source-report bytes, with an explicit
check against swapping/restoring reports during validation. Different output cannot overwrite
a completed package; identical inputs reuse byte-identical files. Packaging performs no remote
writes or promotion. Forty-seven independent/regression cases cover the CLI, real SQLite data,
rebound-checksum corruption, mixed reports, lock mismatch, ABA reads and atomic output failure.
The shared SQLite reader also checks the actual FTS5 DDL and embedded sparse-tokenizer identity,
so recomputing outer checksums cannot disguise a different tokenizer. The original full candidate
was reopened with this guard and its search/hydration verified; no artifact bytes were changed.
See [ADR-003](decisions/003-release-packaging-boundary.md) for its limits.

```text
python -m rag_release package --chunks .artifacts/chunks/candidate --vectors .artifacts/vectors/candidate --sparse .artifacts/sparse/candidate --dense .artifacts/dense/candidate --publication .artifacts/publication/candidate --config chunking.json --serving-config serving.json --lock-file uv.lock --output .artifacts/releases/candidate
```

`serving.json` contains the manifest's `sparse`, `prompts`, `decomposition`, `providers`,
`reranker`, `retrieval` and `build` objects. New manifests use schema version 2; decomposition
requires a provider object, temperature and max_output_tokens (at most 1,024). Existing data
artifact/report schema versions stay at 1. Credential fields contain only allowlisted environment-variable names;
unknown fields and credential values are refused. Prompt/provider declarations still need
verification against actual serving behavior, and quality gates remain separate.
Generation/decomposition now import shared definitions from `rag_release.prompts`.
`prompt_fingerprints()` hashes the actual system instructions and complete builder source;
line endings are normalized to LF. Wrapper/template changes therefore invalidate their hash.
Python source must remain present in the image for these fingerprints. Startup comparison
against a selected manifest remains part of D4; the helper alone does not attest a deployment.
`VerifiedSparseArtifact` now provides a verified-once, thread-safe resource boundary with
per-call read-only connections and no query-time full-file hash. See [ADR-004](decisions/004-verified-sparse-resource.md)
for filesystem trust assumptions and actual candidate evidence. FastAPI runtime wiring remains open.
The command has also packaged the complete actual artifacts into unpromoted v2 candidate
`94375d81a4d10721cd92285367c3530b9a118c7a62865bd59c8b5ce75e175779`.
Its manifest/report and a limited read-only retrieval canary are tracked under
[evidence/releases/historical-serving-v2-01](../evidence/releases/historical-serving-v2-01/README.md).
See [release retrieval](release-retrieval.md) for the shared adapter and remaining startup/API work.
Controlled add/update/delete index proof and manifest-bound serving migration remain open.

### Row reuse across controlled deltas

The embedding runner now publishes immutable singleton cache entries alongside completed
batches, under the same complete encoder/chunker identity. Changed batch membership can
reuse unchanged text without encoding it again. Missing duplicate texts within a batch
are encoded once and mapped back to their original positions. Normal warm replay reads
only completed batch entries; it does not rewrite or revalidate all singleton entries.

For older batch-only caches, replay the exact verified base input using `embed
--backfill-rows` before constructing a delta. This mode preflights complete batch coverage
and refuses missing batches before encoding, checkpoint writes or row backfill. It never
downloads a model to fill a missing legacy batch. Use the original base config/order/cache
and a compatible checkpoint. Conflicting vectors for identical text in older batches can
cause immutable singleton publication to fail; preserve the original cache and investigate
rather than overwrite a completed entry. Ordinary embedding can encode missing rows.

A synthetic local integration case checks keep/update/delete/add through validation,
chunking, cache, ordered vectors and real SQLite FTS, including stale-ID removal and
byte-identical replay without changing the base artifact. Its tokenizer and encoder are
fakes; full historical-corpus delta, dense rebuild/readback and real-model proof remain open.
The 512-row, 1,024-dimension synthetic Windows I/O probe measured cold 7.6847s, warm 0.1927s
and one-row delta 0.3468s, with 1,060 cache files. This is a small local diagnostic, not a
full-corpus performance claim. Cold singleton publication costs two fsynced files per
unique text; large-corpus filesystem scaling remains an explicit acceptance concern.

The actual-data subset probe in `evidence/validation/actual-delta-subset-20261125/`
first verifies all 9,322 documents and 51,634 recorded vectors against pinned hashes and
ID mappings. It then uses three actual articles and the cached pinned E5 tokenizer:
keep one, update another's category, delete the third and add a new document ID/URL
with the third article's text. All twelve target chunk vectors are reused with an encoder
that raises if called. Nine old chunk IDs disappear from sparse hydration; replay reports
and artifact hashes match. Separate embedded Qdrant base/target candidates pass the
builder's full vector/ID readback, and the base retains twelve points.

This metadata-only/cloned-text probe verifies a narrow actual-data reuse path. It does
not demonstrate new-text inference, full-corpus delta execution, Qdrant server/Cloud
behavior or large-cache scaling. The evidence contains hashes/counts and the harness,
not article text, vectors or credentials. Original artifacts remain local and unchanged.

Pinned candidate chunking has been exercised on all 9,322 accepted source documents with
`pipeline/configs/release-chunking.json` and the real E5 tokenizer. The resulting 51,634 chunks
range from 53 to 256 model-input tokens. Corpus hash:
`3141075021449c8cede5f4df72e26bc733df19d073dda6d3d554cc01b2c6898a`.
Chunk-file hash:
`7eec70ae43489e43235ce2502dbcb20fdf2bc4e2239dd30c2494b760b3af07d2`.
The full SQLite candidate contains the same 51,634 IDs and has SHA256
`c5b78a218247fdfeb3605ccbbcb43a8afc2f5f7899249dbeb3e6e42659d49ca9`
(324,968,448 bytes, built with SQLite 3.53.1). Embedding and pinned private SQLite publication
are verified as above. Evaluation and serving promotion remain open.

The current source audit contains 9,999 documents, including 677 from 2025. Under the
original 2015–2024 scope, validation produces 9,322 documents. Twelve of the 150 QA reference
11 documents from 2025. On 2026-11-16 the user confirmed retaining 2015–2024 and evaluating
138 in-scope QA, with 12 outside-scope QA preserved separately. See docs/evaluation.md for
the immutable document-group split and qrel metric contract.
