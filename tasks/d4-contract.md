# D4 implementation contract

Status: decomposition manifest v2, shared prompts, verified sparse resources and a shared
retrieval adapter are implemented/tested. An actual v2 package and recorded-vector Cloud
integrity canary are verified; neither is a serving promotion.
Dense configuration/membership verification is implemented and verified on the actual Cloud
candidate. Space source 665ddab09efd97000092228fdb9bff1c1a6db137 passed actual metadata and
three GPU passage canaries plus a query. Latest source d8f6ca947c10d7214b9a555c84c0a5dd35afa317
corrects legacy normalization; its metadata/pip check pass, with fresh numerical validation
awaiting additional authorized inference. Immutable model plans and ReleaseRuntime composition
are implemented/tested. The tracked startup factory and owned HTTP encoder transport are implemented/tested, including
actual private SQLite download and CPU-only Space metadata observations. Per-request selection,
DB reservation wiring, complete real startup acceptance and serving migration remain open.
References: CONSTRAINTS.md, tasks/plan.md, ADR-001/003 and the actual receipts under
evidence/releases/historical-pinned-01.

## Inputs and known gaps

- The actual 9,322-document / 51,634-chunk SQLite is pinned at private Hub commit
  9ed3cbbc5633bfb95ba66274afd56a6762f2e4d8. Local and Cloud Qdrant candidates were fully
  read back and verified; Cloud state is complete/green. Legacy remains at 64,197 points.
- E5 passage vectors bind model/tokenizer commit 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3,
  float32, masked mean pooling, unit normalization, 1,024 dimensions and explicit prefixes.
- Former Space source 7bb019cc3de9138159d29de8b87d84849711c652 did not pin the model revision.
  Correction: its SentenceTransformer model includes a Normalize module, so the false encode
  flag did not imply unnormalized output. Current d8f6 source preserves unit legacy output;
  fresh numerical acceptance is pending after four authorized calls were consumed on source 665.
- The dated Mistral model returned by the account's model catalog is mistral-small-2603;
  legacy mistral-small-2506 was absent. Bounded real inference remains to be verified.
- Manifest v1 omits explicit decomposition provider/model/temperature/output limits.
  Bind these before declaring the complete per-request behavior immutable.

## Ordered slices

1. Add an explicit decomposition contract and a versioned manifest format. V1 has never
   been promoted, so reject an incomplete format for new serving rather than inferring
   missing settings. Preserve existing schema-v1 corpus/vector/publication reports.
2. Move generation/decomposition prompt text and wrappers to shared prompt definitions.
   Compute stable hashes from all actual prompt templates. Preserve current behavior;
   serving startup must compare the loaded definitions with the selected manifest.
3. Introduce one immutable release resource object captured once before request persistence.
   Its release_id, retrieval, prompts, provider order, reranker, decomposition settings and
   token reservation must remain the same throughout that request. Credentials stay outside
   the manifest and use only allowlisted provider/environment mappings.
4. Load the exact Hub commit, verify bytes/size/ID set/count/schema/embedded provenance, and
   use read-only SQLite connections safe across request threads. Avoid rehashing 325 MB on
   every query; establish a verified immutable resource at startup, then hydrate only requested
   IDs. Never preload article text from a full Qdrant scroll.
5. Verify the physical Qdrant collection, completed provenance, Dot/1,024 dimensions, exact
   count and matching ID set. Build-time full-vector verification already exists; document
   and test what startup verifies rather than claiming a narrower check verifies all vectors.
6. Prepare a pinned embedding gateway with explicit model/tokenizer/revision/pooling/dtype/
   dimensions/prefix/normalization/max-length metadata and per-response validation.
   Preserve the existing endpoint while adding the new contract. Check actual passage vectors
   against the GPU artifact before acceptance; mismatch or unknown metadata must fail readiness.
7. Wire serving and evaluation to the same release-bound retrieval adapter and existing
   collect_rank_lists/RRF. Preserve bounded parallel queries, independent degradation, tracked
   cancellation and no generation when no usable sources exist. Reranker errors retain RRF order.
8. Hydrate original text plus doc_id/publication metadata from SQLite. Include score_kind so
   fallback RRF scores cannot be presented as calibrated confidence or Cohere relevance.
   Verify the React sources flow in Chrome after this contract change.
9. Pin generation/decomposition/reranker settings from the captured release; remove request-time
   global configuration reads for those decisions. Token reservations must cover the selected
   prompt envelopes, all attempts and bounded decomposition; retain the four-inference and 60s
   global limits. Enforce decomposition input/output bounds before provider use.
10. Own startup downloads/threads/clients and close them on failure, cancellation and shutdown.
    No late initializer may publish a runtime after readiness has failed. Keep health/error
    responses generic and do not log article/question/credential content.
11. Promote or roll back an image digest plus a verified manifest as one pair. Keep previous
    immutable artifacts; do not mutate aliases or mix index versions mid-request. Unknown
    quality/security checks still block production deployment.

## Required evidence

- Independent corruption/mismatch/refusal and per-request snapshot tests, including an attempted
  release switch while retrieval/generation is in flight.
- Actual pinned SQLite/Qdrant startup and search without a whole-corpus text preload.
- Actual encoder metadata/canary verification; source inspection or mocked vectors alone is
  insufficient. Record the exact gateway source/version and observed runtime contract.
- Existing guest/ownership/quota/durable SSE/cancellation cases remain green; real Chrome checks
  after source DTO changes; relevant image checks on a newly built committed-source image.
- A package built from the actual artifacts and complete serving configuration, with its own
  report/release ID. No promotion before evaluation, operational and unresolved security gates.
