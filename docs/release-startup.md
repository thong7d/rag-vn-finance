# Release startup ownership

`RuntimeInitializer` builds one captured `ReleaseRuntime`. It is implemented and locally
verified, but is not yet connected to FastAPI lifespan or request admission. D4 remains open.
The [offline deployment loader](release-deployment.md) supplies checksum-pinned files and an
independently supplied build pair. The [image metadata producer](image-build-identity.md)
is implemented; complete image/release pairing and promotion remain C3 gates.

Construction first validates the model plan, deployed build pair, encoder contract and a
deployment-owned SHA-pinned canary file. The file must bind the selected release ID, the verified
vector matrix hash and two to four distinct reference rows. The trusted build that produced this
file must verify the complete matrix; merely writing a matrix hash into a JSON file does not
prove its vectors. The factory then verifies each reference's chunk ID, document ID and exact
text against the verified SQLite resource.

The asynchronous phase checks the exact Hub Space ID, source SHA, running SHA and RUNNING stage.
It obtains only an HTTPS `.hf.space` origin from this trusted Hub response. It downloads the
manifest's exact private SQLite commit into an immutable content-addressed cache. The synchronous
worker verifies the full SQLite bytes/schema/provenance and complete Qdrant ID/document mapping,
then performs the exact encoder handshake and reference canaries. A final Hub check must still
match the source, running state and origin before the caller receives the runtime.

## Downloads and cancellation

The downloader streams bounded chunks, enforces exact size and SHA, fsyncs and atomically
publishes a read-only SQLite file. Interrupted, truncated, oversized, encoded or mismatched
downloads leave no published partial entry. Existing cache files are still fully verified by
`VerifiedSparseArtifact`; a matching filename/size alone is not sufficient.

Redirects are explicitly limited to Hub-owned download origins, and the bearer token is sent
only to `huggingface.co`, never the signed CDN destination. Low-level HTTPX transport calls
avoid INFO request logs exposing private signed download URLs. Error messages omit response
bodies, credentials, article text and query strings.

The initializer retains its async task, synchronous worker and cleanup driver. Timeout or
cancellation prevents publication and signals checkpoints between synchronous operations.
Cleanup drains any in-flight/late worker before closing its resources. The builder never writes
application state. Repeated close is idempotent, and an already completed runtime does not
inherit the expired startup deadline on later access. Qdrant calls have a finite 10s RPC timeout;
the initializer's normal total budget is 120s (configuration is bounded at 300s).

## Encoder HTTP ownership

The production factory uses the JSON/SSE routes documented in the
[official Gradio curl guide](https://gradio.app/guides/querying-gradio-apps-with-curl).
Each synchronous result schedules I/O on the running application loop. It creates no SDK
prediction/helper/stream executors or telemetry thread, and it owns/closes its HTTP transport
and SSE response. The application's shared DNS executor remains application-owned; a timed-out
call does not join a separate resolver pool. Keep the application loop alive while workers drain.

A result allows at most 15s for dispatch/configuration/remote queueing/output, plus at most 3s
shared cleanup grace. Response close, remote cancellation and transport close use the same
absolute deadline. Failed jobs attempt the remote cancel route when an event ID was acknowledged.
Cancellation is best effort: a lost acknowledgement cannot supply an event ID, and local cleanup
does not attest that remote GPU work stopped. There are no retries.

The client accepts only the four controlled scalar/JSON endpoints. It rejects redirects,
unexpected configuration/signatures, malformed or unfinished SSE, oversized bodies/event counts,
multiple outputs and nonfinite numbers including exponent overflow. The gateway separately
checks the complete encoder contract, input fingerprint, vector shape, unit norm and numerical
reference agreement. No generic Gradio file upload/download behavior is enabled.

These choices address two observed properties of the installed gradio-client 2.7.2: its close
method stops heartbeat but does not drain its helper executors, and constructing from a Space ID
can poll BUILDING indefinitely. They are reasons for this narrow owned transport, not claims
that other Gradio versions have identical behavior.

## Evidence and remaining gates

The actual private SQLite (324,968,448 bytes, 9,322 documents, 51,634 chunks) was downloaded with
this downloader in 119.187s and fully verified in 153.609s total. That cold path exceeds the
normal 120s startup budget before Cloud membership/canary work. It is not evidence that cold
startup meets the budget. Build-time prefetch or a warm immutable cache and a measured complete
startup remain required; the timeout has not been raised to hide the result.

The owned HTTP client also verified the current Space's exact metadata and runtime/pip-check
through real CPU-only endpoints. It used zero GPU inference calls. Current-source numerical
acceptance still needs the separately requested inference allowance; the earlier accepted
canaries belong to source 665ddab, before the legacy normalization correction at d8f6ca9.

Local tests cover failures before clients exist, corrupted cached bytes, exact deployment
refusal, complete HTTP handshake, cancellation at download/metadata boundaries, timeout,
late successful workers, response/transport close, DNS executor ownership and idempotent drain.
FastAPI now selects release startup when both `RELEASE_DEPLOYMENT_PATH` and
`RELEASE_DEPLOYMENT_SHA256` are configured. The initializer factory reads the code-owned
image root's `build-info.json` and actual `uv.lock`, then loads the checksum-pinned deployment
bundle and captures allowlisted credentials from settings. Neither image identity nor provider
URLs are inferred from mounted bundle credentials. `RELEASE_CACHE_DIR` defaults to
`/tmp/finance-news-releases`; a warm cache is still fully reverified.

Lifespan publishes the runtime/release ID and readiness only after initialization completes.
Configured release failures never initialize or fall back to legacy retrieval, including a
missing runtime at request time. With no deployment pins, the transitional legacy path remains.
On shutdown, readiness drops first; retained request drains complete before runtime clients
close, and DB disposal runs even if closing a client fails. Cancelling a drain preserves its
real thread ownership; cancelling it before its first execution creates a replacement drain.
Lifespan checks the cleanup set again so that replacement cannot be missed.

The [request path](release-runtime.md) captures that instance before admission and persists its
explicit token reservation. Lifecycle tests drive the real initializer with local external
fixtures as well as failure/cancellation cases; these do not establish real provider quality,
production startup latency, image/release promotion or hosted shutdown behavior. A fresh image
build, actual pinned complete startup, latest-source numerical checks and the evaluation/security
gates remain required before completing D4.
