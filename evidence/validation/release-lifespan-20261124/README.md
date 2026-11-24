The full backend suite passes 667 cases, zero skips. Focused lifecycle/drain and initializer
binding receipts supplement the full run; all gzip receipts include raw and compressed hashes.
Source snapshots preserve tested bytes across Git newline normalization.

Tests exercise real FastAPI lifespan, ASGI disconnects, database transactions and blocking
threads with local external retrieval/provider fixtures. Independent review identified lost
ownership when cancelling retained drains. Both cancellation during waiting and before the
first task step were reproduced and corrected; replacement drains are included in shutdown.

This is local source acceptance. Actual image rebuild/pairing, pinned complete startup,
latest encoder numerical checks, security/quality and hosted deployment remain separate.
Absent deployment pins still selects the transitional legacy path; configured release failures
cannot fall back to it. D4 remains open.
