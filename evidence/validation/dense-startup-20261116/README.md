# Dense startup resource evidence, 2026-11-16

The final local backend suite passed 425 tests with no failures/errors/skips; Ruff passed.
summary.json binds raw junit.xml and the exact tested worktree source map. Configured credential
values were checked against the XML before copying without printing them.

actual-cloud.json records the final verifier's read-only scan of all 51,634 chunk IDs and doc
IDs in the actual isolated Cloud candidate, matched against verified SQLite. It checked physical
collection identity, exact count, green/completed provenance, Dot/1,024 dimensions and default
float32 storage. The run took 37.782 seconds including SQLite verification. Pages requested
only chunk_id/doc_id and no vectors or article text. The initial pre-datatype-guard verification
is retained separately with its own source hash; it is not substituted for the final proof.

Nineteen focused startup cases cover incorrect configuration/membership, aliases, datatype,
mid-scan changes, cancellation, deadline and nonprogress pagination. Shared retriever tests now
require the verified dense resource; the total focused startup/retriever set has 39 cases.
The deadline test patches only the verifier's clock reference, preserving the global clock.

This is data-resource verification against an unpromoted manifest. It does not revalidate every
vector at startup (D3 did full build-time readback), attest source/image correspondence, verify
a query encoder, prove model quality or complete API/lifecycle wiring. No model-provider calls,
collection mutations, alias changes or deployment occurred. See ADR-005 for synchronous RPC
cancellation/ownership limits. The outstanding production security gate is unchanged.
