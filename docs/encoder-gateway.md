# Release encoder gateway

Status: the pinned Space is published and source 665ddab09efd97000092228fdb9bff1c1a6db137
passed three actual passage canaries plus a query. Its maximum component difference from the
verified GPU artifact was 3.259629011154175e-7. A later legacy normalization correction is running
at d8f6ca947c10d7214b9a555c84c0a5dd35afa317; its exact metadata and startup pip check are verified,
but new-source numerical/legacy validation awaits additional inference authorization.
Production startup wiring and API runtime selection remain open.

`rag_release.encoder_gateway.VerifiedQueryEncoder` takes a captured manifest, an expected
`EncoderContract`, two to four distinct passage canaries and an owned-by-caller submit/result client.
The expected contract binds the model/tokenizer full commits, masked mean pooling, unit
normalization, float32 output, dimensions, prefixes and maximum token length, plus the reviewed
gateway implementation and dependency-lock hashes. Batch size is not part of this RPC contract:
the build encoded batches of 32, whereas serving encodes a single query.

Before publishing the resource, it compares `/metadata` exactly and encodes every supplied
reference through `/encode_pinned` with `kind=passage`. Both a maximum component difference of
5e-5 and cosine similarity of at least 1-1e-5 are required. The thresholds are fixed in code.
References must be finite unit vectors of the declared dimensions, with distinct text and vectors.
The startup factory must derive them from the verified release artifacts; caller-supplied fixture
vectors are not production evidence.

Every query response must repeat the exact contract and the canonical SHA-256 of
`{"kind":"query","text":<original input>}`. The endpoint owns prefix application: a question
beginning with "passage: " still gets encoded as a query. Shape, finiteness and unit normalization
are checked before Qdrant. The returned NumPy array uses immutable bytes, preventing concurrent
consumers from modifying it. An observed contract change fails that call, with no legacy fallback.

Each requested result deadline is positive and at most 15 seconds, with no hidden retries. Failed waits
attempt job cancellation. Cancellation is best effort and does not prove a remote GPU process
stopped. The outer startup/request deadline and worker drain logic remain responsible for total
elapsed time and lifecycle ownership. This module does not create or close the supplied client;
the factory must close it after startup failure and on shutdown. The new factory uses an
[owned HTTP client](release-startup.md), with up to 3s shared cleanup grace after the operation
deadline, and reuses the application's running loop instead of creating SDK helper executors.

This is operational identity checking, not cryptographic remote attestation. A malicious service
can forge metadata or special-case canary inputs. TLS, a controlled Space repository, observed
source commit and retained deployment provenance are part of the trust boundary. A concurrent
remote rollout can be detected by changed response metadata, but cannot be prevented by the
client. An honest service returning incorrect weights/pooling must fail the numerical check.

The existing `OpenRouterEmbeddingAPI` compatibility class continues to use `/encode`. It is not
accepted as a verified release encoder; FastAPI has not yet migrated to the new resource.
The former Space at commit 7bb019cc3de9138159d29de8b87d84849711c652 had neither a metadata
endpoint nor an explicit model revision. Correction to the initial inspection: the E5 model's
modules.json includes Normalize, so SentenceTransformer produced unit vectors even with
normalize_embeddings=False. The legacy endpoint must preserve that behavior. Six handler
regressions now cover normalization, prefixes and empty input; real nonempty legacy comparison
on the corrected source remains pending. See the deployment incident record.

Implementation sources:

- [Gradio HTTP/SSE API](https://gradio.app/guides/querying-gradio-apps-with-curl): controlled
  JSON submission and per-event output streams. The legacy adapter still uses gradio-client
  2.7.2; the new startup factory owns its HTTP transport directly.
- [Official multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-large):
  query/passage prefixes, attention-mask mean pooling and normalized embeddings.
- [Hub download guide](https://huggingface.co/docs/huggingface_hub/guides/download): full commit
  revisions for immutable model snapshots.
- [ZeroGPU compatibility](https://huggingface.co/docs/hub/spaces-zerogpu): Gradio runtime,
  supported Torch/Python versions and module-level model placement. Preparing a Space against
  these docs does not replace an actual runtime/canary run.
