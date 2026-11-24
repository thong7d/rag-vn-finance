# Captured release runtime

`ReleaseRuntime` composes one `ReleaseRetriever` and one `ReleaseModelPlan`. Construction
refuses different manifests and requires a `VerifiedQueryEncoder` bound to that same manifest.
The retriever already requires verified sparse/dense resources. The composition publishes no
readiness state and creates no clients.

Callers retain the selected instance through decomposition, retrieval, token reservation and
generation. All operations use the instance's captured resources and model plans. Generation
accepts a nonempty bounded tuple of source DTOs from the same release and preserves their
provenance and score_kind fields in SSE. Empty or mixed-release sources are refused before
opening a provider.

The generation method returns the engine's original async iterator directly. Its caller must
close it on completion, cancellation or disconnect. Startup/shutdown ownership remains outside
this immutable value: the factory must close SDK clients only after request workers drain,
including failures during initialization.

Component integration cases exercise manifest/encoder mismatch refusal, frozen fields, a pointer
replacement during retrieval, captured decomposition, source provenance, rejection before
generation and provider stream/client cleanup through the runtime iterator.
The FastAPI request path now captures `app.state.runtime` once before its first admission or
storage await. A present value must be a `ReleaseRuntime`; an invalid value returns 503 before
DB writes or inference. The captured instance determines persisted release identity and token
reservation, decomposition, retrieval and generation. Changing either the runtime pointer or
the separate legacy release ID during an admission await cannot change that request's plan.
`begin_request` accepts the explicit positive integer reservation and charges/persists it in
the same transaction as the pending message. Omitted reservations retain the legacy calculation.

ASGI tests exercise pointer replacement during admission/persistence, pending-before-response,
success-before-done, decomposition, cancellation/stream cleanup and empty-source refusal using
real SQLite transactions with local retrieval/provider fixtures. They are not live model or
deployment acceptance. An absent runtime still selects the existing legacy request path during
this transition. Configured release mode now drives the [startup factory](release-startup.md)
from FastAPI lifespan and publishes the verified pointer only on success. Actual complete startup,
new image/release pairing, latest-source numerical checks and quality/security acceptance are
still required before declaring D4 complete.
