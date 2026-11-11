# Production platform implementation

Execute the complete six-week AI Platform/MLOps plan approved in chat. Work starts from
microservices-migration on feature/production-platform. Preserve all pre-existing untracked files.

## Architecture decisions

- React/Vite and a modular FastAPI service, initially one instance and four concurrent inferences.
- Same-origin browser API proxy; signed HttpOnly guest cookie; server-side ownership and separate admin credential.
- Immutable release binds corpus, chunker, embedding/tokenizer, prompt/provider config, physical Qdrant
  collection and SQLite checksum/revision. Never mix dense/sparse versions within one request.
- Persist requests before inference and commit success before SSE done. Production requires PostgreSQL.
- Serving and evaluation share implementation; AIO and RAGAS remain separate and evaluator errors are explicit.
- Validate candidate before deployment; promote and roll back an image digest plus release manifest together.
  Separate runtime/migration URLs; migrations remain backward-compatible.
- Keep the historical 2015–2024 corpus. Prove add/update/delete using a controlled batch.
- Use free services and local Docker Compose for integration/observability.

## Execution and completion

Ordered work and evidence live in tasks/todo.md. Numerical gates live in CONSTRAINTS.md.
Every slice gets red/green tests, relevant runtime/build checks, diff review and an atomic commit.
The whole original objective remains active: local code alone does not complete real-provider benchmarks,
human-reviewed cases, remote CI/deployment, rollback drill or a playable 5–7 minute technical demo.
Record evidence or the exact outstanding external dependency for every requirement. Never infer completion
from mocked tests, intent, a verifier that lacks coverage, or passing checks on an older deployment.
