# Verified sparse resource evidence, 2026-11-16

The final local backend suite passed 383 tests with no failures/errors/skips; Ruff passed.
The raw JUnit report and exact tested worktree hashes are bound by summary.json.
Configured credential values were checked against the XML before copying without printing them.

actual-candidate.json records a local read-only validation of the complete published SQLite:
51,634 chunks, 9,322 documents, one full hash, 20 search calls plus 20 hydration calls across
four worker threads, 100 hydrated rows, no persistent connection. It uses an in-memory manifest
constructed from the actual build/publication reports plus declared provider settings solely
for this resource check. No model/API inference was performed and no serving manifest was
published or promoted. These timings are local sparse operations, not end-to-end SLO results.

Ten focused tests cover manifest bindings, query bounds, changed/missing files, frozen config,
thread-safe access and connection cleanup. The parallel case verifies 40 independent read-only
connections are closed and rejects any query-time full-file hash. See ADR-004 for the immutable
filesystem assumption and stat-check limits. Current FastAPI runtime wiring remains incomplete;
this evidence does not approve the existing image scan or a production deployment.
