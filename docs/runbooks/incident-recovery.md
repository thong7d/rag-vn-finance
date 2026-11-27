# Incident Recovery & Rollback Runbook (P2)

## 1. Provider 429 / Timeout / Mid-stream Failure
- **Detection:** `RagProviderFallbackSpike` alert or `rag_requests_total{outcome="failed"}` > 5%.
- **Behavior:** Generation switches to next fallback provider using a fresh `attempt_id` (`generation_start` SSE event); frontend discards partial tokens from prior attempt.
- **Recovery:** Verify provider keys in Render env (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `MISTRAL_API_KEY`). If all providers fail, endpoint emits terminal `error` event and records `failed` state in PostgreSQL.

## 2. Cohere Reranker or Embedding Space Outage
- **Detection:** `RagDegradedRetrievalSpike` alert (`rag_degraded_total{modality="rerank"}` or `modality="dense"`).
- **Behavior:**
  - Reranker outage: `ReleaseRetriever` falls back to RRF ordering (`score_kind="rrf"`, `degraded=("rerank",)`).
  - Dense/Embedding outage: `collect_rank_lists` preserves SQLite FTS5 sparse results (`degraded=("dense",)`).
  - Total retrieval failure: returns `RETRIEVAL_UNAVAILABLE` without calling LLM.
- **Recovery:** Check `https://thong7d-e5-embedding-api.hf.space` (`Keep Alive Embedding Space` workflow) and verify `HF_TOKEN` quota.

## 3. Database (Neon PostgreSQL) Outage
- **Detection:** `/readyz` returns `503`, `begin_request` fails with `STORAGE_UNAVAILABLE`.
- **Behavior:** Fail-closed admission rejects requests before LLM inference; never emits a false `done` event.
- **Recovery:** Verify Neon compute status and pooler URL; run `python backend/retention_cli.py` (dry-run) if storage approaches 0.5 GiB.

## 4. Corrupt Release Artifact / Checksum Mismatch
- **Detection:** `RuntimeInitializer` refuses startup with `INITIALIZATION_FAILED` and `/readyz` stays `503`.
- **Behavior:** Never falls back silently to legacy serving when `retrieval_mode="release"`.
- **Recovery (Rollback Pair):**
  1. Identify the last known-good **image digest (`ghcr.io/thong7d/rag-vn-finance@sha256:...`) + `ReleaseManifest` pair**.
  2. Restore both together on Render and verify `/readyz` returns `200` before routing traffic.
  3. Keep backward-compatible Alembic migrations during the rollback window.

---

# Postmortem: 2026-11-16 Render OOM & Embedding Dict TypeError
- **Impact:** Render instance (`512MB` RAM) entered OOM restart loop during Nightly Regression; dense retrieval failed with `float() argument must be a string or a real number, not 'dict'`.
- **Root Causes:** Startup preloaded 64,197 chunk payloads (~350MB RAM) into process memory; `embedding.py` passed wrapped dict responses from Gradio directly to `np.array(..., dtype=np.float32)`.
- **Mitigations Applied:** Indexed `chunk_id` in Qdrant, replaced full preload with bounded on-demand lookup + LRU cache (2,000 items), unwrapped dict payloads in `embedding.py`, and enforced `ReleaseRetriever` SQLite hydration for release-mode serving.
