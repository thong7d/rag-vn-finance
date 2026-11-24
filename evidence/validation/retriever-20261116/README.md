# Release retriever contract evidence, 2026-11-16

The final local backend suite passed 405 tests with zero failures/errors/skips; Ruff passed.
summary.json binds raw junit.xml and the tested source map, whose source revision is recorded.
Configured credential values were checked against the raw XML before copying without printing them.
Twenty-two focused tests cover release/metadata binding, vector and payload corruption,
source provenance, reranker errors/invalid output, cancellation and independent degradation,
plus the concrete Cohere SDK boundary's model/timeout/retry/close behavior.

The actual candidate package and read-only Cloud/SQLite canary are recorded separately under
../../releases/historical-serving-v2-01. The canary uses a recorded passage vector, not a live
query encoder. Actual API runtime selection, encoder/provider inference, quality/SLO gates,
image rebuild/scan and deployment acceptance remain open; these tests are not a security waiver.
