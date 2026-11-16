# Production platform task ledger

A checked item requires authoritative evidence. Preserve the full approved objective across turns.

## Foundation
- [x] F1: Isolated Python 3.11 environment and runtime/dev lock; frozen install, lint and baseline build.
- [x] F2: Branch, plan, acceptance contract and task ledger; preserve pre-existing files; atomic commits.

## Week 1: safe and correct serving
- [x] S1: Attempt-aware generation/SSE; test midstream/all-provider failure, CRLF, fragmented Unicode, invalid frames, cancellation and authoritative done.
- [x] S2: AbortController and request isolation; active-session switch and per-message feedback state; browser verification.
- [x] S3: Guest bootstrap/cookie/origin/admin security and resource ownership; two-guest/forged/expired/legacy-ID abuse tests.
- [x] S4: Input limits, guest/IP/persistent daily-token quotas, max concurrency four and deadline 60s; overload and cleanup tests.
- [x] S5: Liveness/readiness and tracked startup/shutdown tasks; verify initialization/failure/cleanup behavior.

## Week 2: immutable releases
- [x] D1: ReleaseManifest and canonical hashes; model/input/config-aware checkpoint/cache; dimension/finiteness validation.
- [ ] D2: CLI validate/chunk/embed/build/package; content IDs, quarantine and reproducible controlled add/update/delete batch.
- [x] D3: Versioned SQLite original text/metadata + FTS and Qdrant candidate; checksum/count/ID validation; pinned HF publication.
- [ ] D4: Manifest-bound serving and SQLite hydration without Qdrant preload; corruption refusal and consistent promotion/rollback.

## Week 3: evaluation
- [ ] E1: Shared serving/evaluation retrieval; per-list RRF and bounded parallel subqueries; degrade and order-invariance tests.
- [x] E2: Correct qrels Hit@5/MRR@5/nDCG; doc-group split of 138 in-scope QA, with 12 QA from 2025 preserved separately per user decision 2026-11-16; source docs remain indexed.
- [ ] E3: Thirty human-reviewed multi-hop/temporal/unanswerable/conflicting/injection examples with review provenance.
- [ ] E4: Versioned AIO/RAGAS runners; explicit evaluator errors, fixed canary, budget/resume, confidence intervals and release gates.
- [ ] E5: Serving-release baseline and dense/sparse/hybrid/rerank/decomposition ablations with complete run provenance.

## Week 4: storage and observability
- [x] O1: Persist pending/success/failure/cancel before terminal events; feedback uniqueness; DB/FK/concurrency/recovery and migration tests.
- [ ] O2: Thirty-day retention, pagination, least privilege, runtime/migration URL separation and pool cleanup; protect legacy history.
- [ ] O3: Correlated JSON logs and OTel spans; RED/TTFT/token/cost/fallback/degraded metrics for all outcomes without content/secret leaks.
- [ ] O4: Compose Prometheus/Grafana/traces and alerts; verify incident trace and failure alerts.

## Week 5: CI and deployment
- [ ] C1: Candidate PR unit/contract/integration/frontend/browser checks without production secrets; fresh/upgrade DB and Qdrant checks.
- [ ] C2: Frozen installs, image build/scan/SBOM, dependency/secret scanning and documented risk triage.
- [ ] C3: GHCR image digest + manifest deployment; one Render config, same-origin proxy, separate migration; readiness/post-deploy/rollback checks.
- [ ] C4: Remote branch/environment protection, secrets and verified hosted deployment/CI execution.

## Week 6: operational proof and portfolio
- [ ] P1: Real-provider benchmark: 20 warm requests at concurrency two, TTFT p95 <=15s and completion p95 <=45s; separate cold starts; load/pool/memory/backpressure checks.
- [ ] P2: Fault/rollback drill for 429/timeout/midstream/Cohere/embedding/DB/corrupt-index; abstention/degradation/recovery and postmortem.
- [ ] P3: Correct README, architecture, ADRs, runbooks, before/after benchmark and measured costs; every number has a raw report/release.
- [ ] P4: Playable 5–7 minute technical demo showing release, provenance/trace, provider failure, rejected candidate and rollback.
- [ ] P5: Audit every original requirement against current test/build/browser/CI/deployment/evaluation evidence before goal completion.

## Evidence

- C2 runtime slice: root-context allowlisted multistage image, pinned Python 3.11.18/uv digests and frozen runtime-only venv built locally. Three operational acceptance checks passed against the resolved immutable image ID, including imports, no secret/GPU/dev/global-installer/SUID artifacts, isolated live200/ready503 and cwd-independent Alembic head. Fresh/legacy PostgreSQL migrations and schema drift also passed (2 cases). APT/OpenSSL fixes and vendor-tool removal reduced Scout findings 20 HIGH to 16 HIGH (zero CRITICAL). Security gate still fails; individual pending triage and exact image/report hashes are in docs/runtime-image.md and evidence/security/runtime-20261116. No hosted build, push, deployment or scan waiver.
- Initial audit: backend Ruff and frontend build pass, one Hook warning; fallback and CRLF defects reproduced.
- Existing QA: 150 questions from 137 source documents.
- Existing .venv references another machine; preserve it and use .venv-platform.

- P3 partial evidence: README now distinguishes candidate/serving status and historical CSV means, corrects the 9,322-document corpus scope, and removes unsupported quality/latency/deployment claims. Full before/after benchmarks, measured costs, runbooks and demo remain open.
- E2 evidence: 20 metric/split/CLI cases pass. Actual immutable split is 94 tuning QA/88 docs and 44 holdout QA/38 docs with zero overlap; all 126 in-scope QA source docs are present in the 9,322-doc SQLite candidate. Twelve 2025 QA remain in excluded.jsonl; the original 150-row QA file is unchanged. docs/evaluation.md records the cutoff and qrel protocol.
- D2 package slice: local package CLI verifies full chunk/vector/SQLite artifacts, sparse content IDs/token rows, all dense/publication provenance and actual lock bytes. It atomically publishes a strict immutable manifest plus exact raw-report hashes; 47 focused tests pass, including independent RED, a reproduced/fixed report-swap ABA, and FTS schema/tokenizer drift despite rebound checksums. Full current backend: 352 passed, Ruff clean. Packaging performs no remote writes or promotion. Full controlled index delta and manifest-bound serving remain open.
- D2 embedding slice: embed CLI validates input before encoder, resumes content/config-bound cache batches and atomically publishes ordered vectors/IDs/report. Four injected-encoder artifact cases pass. Actual private Kaggle v6 completed on a Tesla T4: 51,634 x 1,024 float32 vectors, real-model canary passed, full downloaded matrix/IDs/hashes verified; 2,273.408 seconds elapsed and zero GPU time reserved. Raw metadata is tracked in evidence/releases/historical-pinned-01.
- D3 publication slice: private content-addressed SQLite upload, parent-commit guard, full pinned re-download/verification and immutable local receipt implemented; ten fake-Hub boundary/CLI cases pass. User-authorized actual upload to private thong7d/finance-news-releases succeeded at commit 9ed3cbbc5633bfb95ba66274afd56a6762f2e4d8; pinned re-download matched SHA256/size/IDs/embedded metadata. Independent Hub inventory confirmed private visibility and only the approved SQLite plus generated .gitattributes. Raw receipt is tracked.
- D3 dense slice: ordered vector artifact validation, isolated Qdrant candidate build and CLI implemented. All points/vectors are read back and compared before complete; completed corrupt candidates refuse repair. Real Docker Qdrant tests cover interruption/resume, stale approximate count and corrupt data. Full-corpus GPU vectors, pinned private SQLite publication and actual Qdrant Cloud publication are verified. Both local and Cloud candidates contain 51,634 points with complete ID/doc-ID/float32-vector readback verification. Cloud metadata is complete/green; legacy stays at 64,197 points. Raw Cloud report/post-check receipt are tracked; no serving alias or release was promoted.
- D3 partial evidence: atomic SQLite metadata/FTS5 build and read-only hydration implemented; 11 corruption/reproducibility/CLI cases pass. Actual candidate contains 51,634 chunks and matches the chunk ID hash. Local/Cloud Qdrant and pinned private Hub publication are now verified; manifest-bound serving remains D4.
- D4 manifest slice: schema-v2 packages require explicit decomposition provider/model/key/timeout/temperature/output limits; v1 is refused rather than inferred. Fourteen focused contract cases cover identity changes, missing fields, frozen settings and invalid/secret configuration. Existing data artifact schemas/bytes are unchanged. Runtime wiring remains open.
- D4 prompt slice: generation/decomposition use shared rag_release.prompts definitions; fingerprints bind instruction text and complete wrapper source with normalized line endings. Seven prompt contract tests and 36 direct comparisons against the pre-refactor builder preserve UTF-8 layout/envelopes and error behavior. Full current backend: 373 passed, Ruff clean; raw reports/source hashes are in evidence/validation/d4-contracts-20261116. Startup verification and release-bound runtime wiring remain open.
- D4 sparse resource slice: VerifiedSparseArtifact binds full SHA256/schema/count/IDs/corpus/config at construction, then opens/closes independent read-only connections per call without rehashing. Ten tests cover four-thread queries, closed connections, immutable config, bounds and ordinary file-change refusal. Actual 51,634-chunk SQLite passed with one hash and 40 query operations across four threads; raw evidence and trust limits are in ADR-004. Full current backend: 383 passed, Ruff clean; report/source hashes are tracked alongside actual-candidate evidence. API wiring remains open.
- D4 retrieval adapter slice: ReleaseRetriever binds sparse and retrieval/model/reranker settings to one manifest, validates query vectors and dense point/doc/content IDs, and emits immutable source DTOs with publication metadata and score_kind. Shared collector/RRF retain independent degradation and cancellation; concrete Cohere client uses captured spec/no retries/owned close. Twenty-two new cases pass; full backend 405/Ruff clean. Actual API/evaluation wiring and encoder/Qdrant startup attestation remain open; see docs/release-retrieval.md.
- D2/D4 actual v2 package: complete real artifacts were packaged at source commit 17dbe542aa46b60cf1ca7d088501f9a5fba3cfeb into release 94375d81a4d10721cd92285367c3530b9a118c7a62865bd59c8b5ce75e175779. A read-only Cloud probe through ReleaseRetriever used a recorded GPU passage vector, found its chunk in dense top-5 and hydrated five RRF-fallback sources after injected local reranker failure. Zero model-provider calls; this is integrity evidence, not quality/encoder parity or serving promotion. Package/report/probe are tracked under evidence/releases/historical-serving-v2-01. Full backend405/Ruff proof is under evidence/validation/retriever-20261116.
- D4 dense startup resource slice: VerifiedDenseCollection verifies physical name (not alias), complete provenance, green status, Dot/dimension/float32, exact count and the full ID/doc mapping via payload-only pages/SQLite metadata lookups. Retriever now requires this verified resource with the same manifest. Deadline/cancellation and malformed/nonprogress scans refuse publication. Actual Cloud verification matched all 51,634 IDs/docs in under 38 seconds including SQLite checks, without requesting vectors/article text. Nineteen startup cases and the full425 backend suite pass; Ruff clean. Full vector equality remains D3 build-time proof; API/encoder/image wiring remains open. See ADR-005 and evidence/validation/dense-startup-20261116.
- D4 implementation contract: tasks/d4-contract.md records the remaining per-request snapshot, decomposition/prompt/encoder bindings, lazy hydration, lifecycle, accounting and promotion evidence. These remain requirements, not implemented guarantees.
- D4 provider preflight: read-only Google/Mistral model catalogs and the exact public embedding Space source were inspected; evidence/providers/20261116-preflight.json records observations without credentials. Legacy Mistral model 2506 was absent from the returned small-model list (dated 2603 present); inference is not yet verified. Space source at 7bb019cc3de9138159d29de8b87d84849711c652 loads SentenceTransformer without an explicit model revision and encodes without normalization. A verified encoder contract and compatible endpoint migration remain required before D4 promotion.
- E1 serving evidence: independent SSE RED 7 failed/2 passed; GREEN all 9 now pass for per-list RRF scores/order, dense/sparse degradation, no LLM on empty results, two concurrent subqueries and tracked cancellation. Shared collector and rank fusion are wired into serving; backend 305 passed, Chrome 3 passed. Manifest-bound evaluation adapters still remain D4/E4, so E1 remains open.
- D2 actual chunk evidence: pinned E5 tokenizer produced 51,634 chunks covering all 9,322 accepted documents, with model-input lengths 53–256 tokens; local candidate hashes are recorded in docs/pipeline.md. No serving promotion.
- D2 partial evidence: validate/delta/chunk CLI and source-span/content-ID tests are implemented; full Parquet audit found 9,322 valid 2015–2024 documents and 677 rows from 2025. Twelve existing QA reference 11 documents from 2025; user confirmed their separate exclusion from the 2015–2024 evaluation on 2026-11-16. Embedding/build/package, actual index delta proof and publication remain open.
- D1 evidence: 64 focused manifest/cache/checkpoint tests passed after independent RED cache tests. Includes concurrent writers, immutable publication, float32 read/write idempotence, exact input/model fingerprint resume and corruption checks. ADR-001 records the contract; serving/publication migration remains D2–D4.
- S4 evidence: independent admission RED 6 failed/5 passed; final backend 121 passed, PostgreSQL migration/budget/state 10 passed, Chrome 3 passed, frontend 17 passed/build clean. Tests cover four live streams, busy/guest/IP refusal before provider, atomic budgets and restart persistence, both deadline boundaries, body limits with/without Content-Length, and slots held while cancelled sync work actually drains. Token reservations are conservative accounting units, not measured provider usage/cost.
- O1 evidence: independent RED 7/7 failed; GREEN 7 HTTP/ASGI lifecycle cases prove commit visibility with independent readers and injected commit faults. Six real state/FK/concurrency/recovery cases passed on PostgreSQL; both migration paths plus schema-drift checks passed; 3 Chrome cases passed after durable storage changes. SQLite fixture now uses independent file connections for concurrency.
- S5 evidence: independent RED 14/14 failed; GREEN backend 79 passed. Initializing/failed/ready HTTP state table, authenticated ask admission, initialization failure and cancellation-before-resource-close verified. Legacy Qdrant hydration remains D4.
- S2 evidence: 17 frontend tests and production build passed; Chrome 3 E2E cases passed (fallback, history continuation, abort/isolation). Screenshots/logs in .artifacts/browser/26515ab74f3649e585a98ac67a19193b (local ignored artifacts).
- S3 evidence: 32 HTTP security tests (including four expired-cookie requests), 25 actual ORM ownership tests on SQLite and PostgreSQL; fresh and legacy migration paths plus Alembic schema-drift check passed on isolated PostgreSQL.
- S1 evidence: generation RED 6 failed/2 passed; GREEN 8 passed; frontend 13 passed. SDK close contracts inspected. Frontend lint clean and production build passed. Browser/session race checks remain S2.
