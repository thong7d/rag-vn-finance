# Technical Case Study & 5–7 Minute Demo Script (P3 / P4)

## Architecture & Engineering Summary
- **Immutable Release Unit (`ReleaseManifest`):** Binds corpus fingerprint, chunker/tokenizer, `intfloat/multilingual-e5-large` (1024-dim FP32), Qdrant collection, private Hub SQLite FTS5 (`revision` + `SHA256`), prompt hashes, and provider plan.
- **Safe Serving (`S1–S5`):** Server-signed `HttpOnly` guest identity, same-origin `/api` proxy (`frontend/vercel.json`), 4 concurrent inference slots, 60s deadline, persistent daily token reservation, attempt-aware SSE (`meta`, `generation_start`, `done.full_answer`), `/livez` & `/readyz` fail-closed readiness.
- **Observability (`O3/O4`):** Structured JSON logs with secret redaction, `request_id`/`trace_id`/`span_id` correlation, Prometheus RED/TTFT/fallback/degraded metrics, and Docker Compose Prometheus + Grafana + Alert rules (`ops/observability/`).

## Measured Benchmarks & Evidence
- **Encoder Numerical Canary (`2026-11-27`, `d8f6ca94...`):** 3/3 passage canaries on `thong7d/e5-embedding-api` matched Kaggle FP32 reference vectors with `cosine = 1.00000000` (`max_abs_diff <= 3.3e-07`), `evidence/validation/encoder-canary-20261127/receipt.json`.
- **P1 Warm Real-Provider Benchmark (`2026-11-27`, `rag-vn-finance-backend.onrender.com`, concurrency=2, 20 requests):**
  - Success: `20/20` (`0` failed)
  - TTFT: `p50 = 6.081s`, `p95 = 9.634s` (SLO `<= 15.0s` — **PASS**)
  - Completion: `p50 = 6.145s`, `p95 = 9.733s` (SLO `<= 45.0s` — **PASS**)
- **E2 / E3 Evaluation Scope:** 138 in-scope QA (2015–2024; 94 tuning / 44 holdout) + 12 excluded 2025 QA + 30 staged adversarial/edge candidate cases (`eval/extra_30_cases_candidates.jsonl`, pending human sign-off).
- **Historical Evaluation Baselines (150 rows, Gemini):** AIO LLM Judge (`0.9307` faithfulness / `0.9320` relevancy / `0.8800` recall); RAGAS (`0.9030` / `0.7746` / `0.9667`). *Pending re-run on current serving release for E5.*

## 5–7 Minute Technical Demo Script (P4)
1. **[0:00–1:00] Release Provenance & Readiness:** Show `GET /readyz` (`200`), `ReleaseManifest` SHA & pinned SQLite/Qdrant/Space identity (`d8f6ca94...`).
2. **[1:00–2:30] Live Query & Trace Correlation:** Ask a Vietnamese financial question in the UI; inspect SSE `meta` (`request_id`, `trace_id`, `release_id`), `sources`, and correlated JSON logs/Prometheus metrics (`rag_ttft_seconds`, `rag_requests_total`).
3. **[2:30–4:00] Provider Failure & Graceful Degradation:** Trigger/simulate primary LLM failure or Cohere reranker failure; show `generation_start` attempt reset (no token concatenation) and `degraded=("rerank",)` RRF fallback.
4. **[4:00–5:15] Quality & Security Gate Blocking:** Show `evaluate_release_gate` rejecting a candidate with `Hit@5` drop `> 0.02` or `evaluation_error`, and Trivy CI blocking `CRITICAL/HIGH` CVEs.
5. **[5:15–6:30] Rollback Drill:** Show restoring the previous `image@sha256` + `ReleaseManifest` pair per `docs/runbooks/incident-recovery.md` and verifying `/readyz` `200`.
