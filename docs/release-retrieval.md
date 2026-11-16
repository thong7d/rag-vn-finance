# Release-bound retrieval adapter

ReleaseRetriever captures one frozen manifest plus VerifiedSparseArtifact and
VerifiedDenseCollection resources bound to that exact release. It uses the physical Qdrant collection and passes the captured embedding/reranker specs
to explicit client interfaces. Its async retrieve method uses the existing collect_rank_lists
and RRF implementation for both serving and evaluation consumers.

Dense queries require finite, normalized vectors of the declared dimension before any Qdrant
request. Returned point IDs, chunk IDs, doc IDs and finite scores are checked; source hydration
checks each complete chunk content ID. Missing or mixed metadata is refused before reranking.
Only the configured candidate/final counts are used. Sources retain original text, doc_id,
publication time/year and release_id, with score_kind=cohere or rrf.

Reranker errors and invalid/incomplete index-score responses preserve the RRF order and report
rerank degradation. Cancellation propagates. Empty results skip the reranker. Ordinary modality
failures use the shared collector's independent degradation behavior.

CohereReranker provides the concrete SDK boundary: model/timeout come from the captured spec,
retries are disabled and its per-call client is closed. Credentials are SecretStr values hidden
from repr; they never enter source DTOs or manifests. Real provider inference remains unverified.

The adapter does not attest an encoder's weights merely because a callback accepts a spec.
The dense resource constructor now verifies physical Qdrant configuration, exact count,
ID/doc membership and completed provenance without article/vector preload (ADR-005).
The startup factory must still verify encoder metadata/canaries and own the complete lifecycle
before selecting these resources. Client references must remain owned by
the runtime until all tracked request work drains. Actual FastAPI request snapshotting, generation
and decomposition settings, startup verification and frontend score-kind rendering remain D4 work.
The existing API still uses the legacy path; this module is not a promotion or deployment.

The focused startup/retriever set has 39 passing cases, alongside the provider-boundary tests;
the full current local suite has 425 passing cases.
These local tests do not establish real-model quality, hosted CI or a production security waiver.
