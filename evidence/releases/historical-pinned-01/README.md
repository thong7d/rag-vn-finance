# Historical candidate evidence, 2026-11-16

These small raw metadata files describe an **unpromoted candidate**, not the active serving release.
The private Kaggle input/notebook, private Hugging Face SQLite and isolated Qdrant Cloud
candidate uploads were explicitly authorized.
No article text, vectors, database bytes, API keys, signed download URLs or chat history are tracked here.

- `gpu-submission.json`: private dataset/notebook identities, bounded session, attempt history and verified completion. Earlier diagnostic attempts are retained.
- `gpu-bootstrap.json`: actual Python/uv versions and frozen worker requirements hash.
- `gpu-execution.json`: actual T4/CUDA/package versions, canary, timestamps, elapsed time and peak GPU allocation. Kaggle versions 1–5 were diagnostics/failures; version 6 produced this full result.
- `vectors.json`: hashes and dimensions of the complete locally downloaded and verified E5 matrix/ordered IDs.
- `dense-local.json`: complete **local Docker Qdrant** candidate. Every ID, doc ID and float32 vector was read back and verified. This does not prove cloud publication.
- `sqlite-publication.json`: actual private Hub commit and SHA256/size/ID-set provenance after pinned download verification.
- `dense-cloud.json`: actual Cloud build of the same content-addressed candidate, after full ID/doc-ID/vector readback matched. The content report is identical to the local build.
- `cloud-verification.json`: separate read-only post-check of the approved endpoint, complete/green state, exact count and unchanged legacy collection. No serving promotion.

All three artifacts bind the same 9,322-document, 51,634-chunk corpus/config hashes.
The 677 articles from 2025 remain outside the user-confirmed corpus scope. Evaluation uses the
138 eligible QA and preserves the 12 outside-scope QA separately; see `docs/evaluation.md`.
The vector norm check found maximum error `9.014089696890437e-08`; the real batch-vs-single
encoder canary found maximum component difference `2.0346487872302532e-07`.

The physical collection is `vn_finance_release_9a30ee0e6fa1184e8d044e8f05723e8e`.
The private Hub commit is `9ed3cbbc5633bfb95ba66274afd56a6762f2e4d8`.
Controlled index delta, manifest-bound serving, quality evaluation and promotion remain open
in `tasks/todo.md`. The package CLI is implemented/tested separately; these raw build receipts
do not imply an accepted serving manifest or passed evaluation.
