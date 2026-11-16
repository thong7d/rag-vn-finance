# ADR-005: verify dense membership before selecting a retrieval resource

Status: implemented resource boundary; full API startup/runtime wiring remains open.

VerifiedDenseCollection requires the physical content-derived collection name to exist in the
collection listing, preventing an alias from standing in for an immutable physical name.
It checks completed provenance against the manifest and verified sparse chunk report, green
status, exact count, unnamed Dot vectors, declared dimensions and float32 storage (explicit or
the server default). Approximate points_count is not an acceptance input.

The verifier scrolls at most 500 points per page with only chunk_id/doc_id payload fields and
with_vectors=false. It checks each deterministic point ID, unique membership, doc ID against
bounded SQLite lookups and the complete sorted ID-set checksum. Neither article text nor
vectors are requested or retained. Counts/configuration/provenance are checked again after
the scan; no-progress/repeated cursors, corruption and mid-scan state changes are refused.

Initialization uses a cooperative deadline and optional cancellation event, checked between
synchronous operations. The owning caller must configure finite RPC timeouts: cancellation
cannot interrupt an in-flight synchronous request before its RPC timeout. The constructor
publishes no global/app state and retains no partial scan on failure. The runtime factory must
own/close clients and drain startup work; that lifecycle integration is still D4 work.

ReleaseRetriever now requires a verified dense resource with the exact same manifest as its
verified sparse resource. The wrapper refuses requests for another collection. Client lifetimes
remain externally owned; references must not be repointed or closed while request work runs.

This startup check verifies data membership and configuration, not every vector value. Full
float32 vector readback occurred at build time in D3. Startup assumes trusted immutable
publications/read-only runtime access; it is not a replacement for protecting writer credentials,
attesting the query encoder, binding image/source versions or passing quality/security gates.

Actual Cloud receipts and local test/source reports are in
evidence/validation/dense-startup-20261116. The pre-datatype-guard receipt is retained separately.
No alias/data mutation or serving promotion occurs during these checks.
