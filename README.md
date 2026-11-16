# RAG Finance VN

Vietnamese financial-news retrieval and question answering with FastAPI, React, Qdrant,
SQLite BM25, Cohere reranking and streamed generation across multiple LLM providers.

The `feature/production-platform` branch implements a production-platform upgrade.
Its acceptance contract is [CONSTRAINTS.md](CONSTRAINTS.md); completed work and remaining
remote/deployment/evaluation evidence are tracked in [tasks/todo.md](tasks/todo.md).
The current candidate has not been promoted to the hosted demos.

[Existing web demo](https://rag-vn-finance.vercel.app) ·
[Existing Gradio demo](https://huggingface.co/spaces/thong7d/financial-news-rag) ·
[Legacy BM25 dataset](https://huggingface.co/datasets/thong7d/rag-vn-finance-bm25)

## Data and release construction

The processed source contains 9,999 articles, including 677 published in 2025.
The chosen historical scope, 2015–2024, contains **9,322 validated articles**.
The pinned E5 tokenizer produces **51,634 chunks**, with 53–256 model-input tokens.
These are corpus/build measurements, not retrieval or answer-quality scores.

The new `rag_release` pipeline provides:

- Validation with explicit quarantine, stable source IDs and original Vietnamese text.
- Version-checked add/update/delete batches and content-addressed chunk IDs.
- Model/input/config-aware embedding cache and resumable, verified checkpoints.
- Atomic SQLite original-text/metadata + FTS5 BM25 artifacts.
- Isolated Qdrant candidates with exact count, ID/payload and full vector verification.
- A frozen release manifest binding data, encoder, prompts, provider order and physical artifacts.

The full-corpus E5 GPU run, pinned private Hub SQLite publication and isolated Qdrant Cloud
candidate have been verified. The package CLI validates cross-artifact provenance and emits
an immutable manifest. Controlled index delta proof and manifest-bound serving remain open;
the active serving adapter still uses its legacy index-loading path.
See [pipeline commands and build hashes](docs/pipeline.md),
[ADR-001](docs/decisions/001-immutable-data-releases.md) and
[ADR-002](docs/decisions/002-dense-candidate-verification.md),
[package boundary](docs/decisions/003-release-packaging-boundary.md) and
[raw candidate evidence](evidence/releases/historical-pinned-01/README.md).

## Serving guarantees implemented on this branch

- Server-issued, signed HttpOnly guest cookies and ownership checks for history/feedback.
- Separate administrative credentials; browser requests use the same-origin API proxy.
- Attempt-aware SSE: fallback resets the previous partial answer, and done is authoritative.
- Cancellation and session-switch isolation in the React client.
- Pending requests persisted before inference; success committed before the terminal event.
- Explicit failed/cancelled states, unique feedback and restart recovery.
- Four concurrent inferences per process, a 60-second deadline, input/rate limits and persistent
  conservative daily token reservations.
- Separate liveness/readiness and tracked initialization/shutdown work.

Token reservations are accounting bounds. Actual provider token usage, costs and production
latency remain to be measured. The TTFT/completion targets are defined in the acceptance
contract and are not claimed results.

## Evaluation protocol and historical results

The original **150 QA** are preserved. Per the confirmed 2015–2024 scope, **138 QA** are
eligible: **94 tuning / 44 holdout**, grouped by source article with zero overlap.
Twelve QA from 2025 remain in a separate excluded partition. All 126 eligible source
articles remain in the full candidate index.

A fixed tuning canary and explicit document qrels replace rotating samples and chunk-ID
prefix matching. nDCG uses all relevant qrels and avoids duplicate document gains.
See the [evaluation protocol](docs/evaluation.md) and
[split manifest](evaluation/datasets/split-2015-2024-v1.manifest.json).

These historical CSV row means are retained for audit. AIO and RAGAS are different evaluators:

| Historical report, 150 rows | Faithfulness | Answer relevancy | Context recall |
|---|---:|---:|---:|
| [Gemini — AIO](pipeline/evaluation/evaluation_report_aio_gemini.csv) | 0.9307 | 0.9320 | 0.8800 |
| [Gemini — RAGAS](pipeline/evaluation/evaluation_report_ragas_gemini.csv) | 0.9030 | 0.7746 | 0.9667 |

The historical reports lack the new immutable serving-release provenance and use the old
dataset/protocol. They are not the new release baseline or promotion evidence.
The old README's RAGAS and retrieval benchmark tables have been replaced because their
numbers did not match a reproducible current-release report. Reproduced ablations,
human-reviewed edge cases, judge error handling and holdout gates remain in the task ledger.

## Repository

| Path | Purpose |
|---|---|
| `backend/` | FastAPI routes, security, admission, request lifecycle and provider adapters |
| `frontend/` | React/Vite chat, history, feedback, SSE and cancellation |
| `rag_release/` | Typed release contract, corpus/chunk/vector builders and evaluation data |
| `pipeline/` | Historical preprocessing, QA sources and research/evaluation scripts |
| `tests/unit`, `tests/integration` | Deterministic application and artifact checks |
| `tests/operational`, `tests/browser` | Real storage/migration/CLI and Chrome checks |
| `docs/` | API/storage/pipeline/evaluation contracts and architecture decisions |

The old research scripts and hosted deployments are preserved while their replacements are
verified. Candidate CI, image/SBOM/scanning, protected deployment, rollback drills, measured
SLOs/costs and the technical demo still require their own evidence.

## Local development

Use Python 3.11 and the checked-in `uv.lock`. Install runtime/dev dependencies with
`uv sync --frozen`; add `--group pipeline` for tokenizer/Parquet tools.
Torch is isolated in the `gpu` worker group and is unnecessary for API serving.

Copy `backend/.env.example` to `backend/.env`, supply local service credentials and
configure PostgreSQL. Follow [storage and migration instructions](docs/storage.md)
before starting the API. Never commit environment files.

From the repository root, with the virtual environment active:

```text
python -m uvicorn main:app --app-dir backend --env-file backend/.env --reload --port 8000
```

In `frontend/`:

```text
npm ci
npm run dev
```

Open `http://localhost:5173`. Leave `VITE_API_URL` empty: Vite proxies `/api` and
`/readyz` to the API. `BACKEND_PROXY_TARGET` can override the local proxy target.
Production needs a same-origin proxy and the production security settings from the env example.

## Validation

Local evidence on 2026-11-16: **477 backend tests passed** and **9 isolated Qdrant server/CLI
cases passed**. The [backend report/source snapshot](evidence/validation/encoder-contract-20261116/README.md)
records the exact scope. These do not establish hosted CI or production deployment success.

```text
python -m pytest -q
ruff check backend rag_release tests/unit tests/integration tests/operational tests/browser tests/support
```

The real Qdrant cases additionally run with `QDRANT_TEST_URL=http://127.0.0.1:56333`:

```text
python -m pytest tests/integration/test_dense_artifact.py tests/operational/test_dense_cli.py -q
```

Frontend validation, from `frontend/`:

```text
npm test
npm run lint
npm run build
```

PostgreSQL, browser and fault/deployment checks have separate operational prerequisites.
Read [API behavior](docs/api.md), [storage tests](docs/storage.md) and the task ledger
for exact boundaries and outstanding acceptance evidence.

## License

[MIT](LICENSE).
