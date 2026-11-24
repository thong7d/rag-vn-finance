# Encoder Space deployment, 2026-11-16

Scope: the existing public thong7d/e5-embedding-api Space. No backend release promotion or
Qdrant alias mutation occurred. The user authorized a six-file code/config upload and at most
four inference calls / forty seconds of declared GPU allocation for acceptance.

## Observed sequence

- 60420a1ccbfe6285cb13aaf612e86c8522a87e4c uploaded the prepared source and conventional
  hash-option requirements. The build failed before inference: Spaces adds its own pip
  requirements, and an unhashed Gradio requirement was rejected after global hash mode was
  activated by the exported --hash options.
- 14479b0019d861a2b8508e23f8da94e3727956ed restored the original source with parent/checksum
  guards. The rebuilt original was observed RUNNING. Zero inference calls had been made.
- The exporter was changed to exact reviewed Linux/CPython wheel URLs carrying SHA-256
  fragments. Eight unit cases cover host/hash/identity/tag/pin refusal. An actual pip 26.3
  dry-run accepted a correct tiny-wheel hash and rejected an incorrect hash while a platform
  requirement was also supplied. The complete Spaces-injected command was resolved by UV
  without installing packages locally.
- d704acebdd53c31721056fd5152897c5c962cc94 built and ran. Its real pip log exposed two
  conflicts with preinstalled datasets: Hub must be below 2 and fsspec at most 2026.6.0.
- 665ddab09efd97000092228fdb9bff1c1a6db137 included datasets 5.0.1 in the solved graph.
  Transformers requires Hub at least 1.31; Hub 1.33.0 satisfies both constraints, with fsspec
  2026.6.0. All 107 selected Linux wheels have reviewed URL hashes. Startup now requires a
  bounded pip check to succeed before loading model weights.
- That exact source passed runtime metadata/pip checks and three actual passage comparisons
  with the verified GPU artifact, plus one query. Maximum component difference was
  3.259629011154175e-7 and minimum cosine similarity 0.9999999999968838.
  The ledger records all four authorized inference submissions. The reported 29.329 seconds
  is verifier RPC elapsed time, not measured GPU usage. Forty seconds is the sum of the four
  ten-second decorator allocation caps, not a claim that forty seconds were consumed.
- A subsequent full model-config inspection found a compatibility mistake: modules.json
  includes a Normalize module. The original SentenceTransformer pipeline therefore returned
  unit vectors even when encode(normalize_embeddings=False) was passed. The earlier inference
  that this flag meant unnormalized output was wrong.
- d8f6ca947c10d7214b9a555c84c0a5dd35afa317 corrects only that legacy normalization behavior
  and its explanation. Six handler tests cover unit output, empty-input avoidance and prefix
  preservation. The pinned encoder function/pooling algorithm and dependency export are
  unchanged. This source is RUNNING and its exact metadata/startup pip check are verified.
  Fresh numerical canaries and a real nonempty legacy comparison await additional user
  authorization, because the first four-call budget is exhausted.

## Causes and guards

The initial deployment preparation omitted a dry-run including the platform's injected pip
arguments. The model review also treated an encode option as the complete normalization
contract without inspecting the serialized module pipeline. The initial review contract
inherited that incorrect premise.

The repair preserves artifact hashes through pinned wheel URLs, includes platform extras and
datasets in the dependency graph, and fails startup when installed requirements conflict.
It preserves the raw failure/rollback receipts instead of replacing them with successful logs.
The normalization correction is backed by the original pinned modules/pooling/max-sequence
configuration and an explicit handler regression. The preflight JSON's observed false encode
flag remains valid as an observation; it must not be read as an output-normalization claim.

Latest-source numerical acceptance, API startup/admission/persistence wiring, model quality,
SLO and production security remain open. The earlier source's canary does not accept a changed
source fingerprint. No inference beyond the authorized budget may be submitted without a new
authorization.

## Sources

- [pip secure installs](https://pip.pypa.io/en/stable/topics/secure-installs/): global hash mode
  and URL-style hashes.
- [pip check](https://pip.pypa.io/en/stable/cli/pip_check/): installed dependency consistency.
- [Pinned E5 modules.json](https://huggingface.co/intfloat/multilingual-e5-large/blob/3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3/modules.json):
  Transformer, mean pooling and Normalize.
- [Sentence Transformers Normalize](https://sbert.net/docs/package_reference/sentence_transformer/modules.html):
  unit-length normalization of pooled embeddings.
