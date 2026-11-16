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

Eight integration cases exercise manifest/encoder mismatch refusal, frozen fields, a pointer
replacement during retrieval, captured decomposition, source provenance, rejection before
generation and provider stream/client cleanup through the runtime iterator.
These are component-composition checks with local fixtures. They do not prove FastAPI captures
the instance before admission/persistence. The [startup factory](release-startup.md) is now implemented and tested independently;
FastAPI lifecycle/admission wiring and actual complete startup remain required before declaring D4 complete.
