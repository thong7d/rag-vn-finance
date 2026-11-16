# Browser API and SSE contract

Browser traffic uses a same-origin /api reverse proxy. Cookies are never read by JavaScript.

## Guest identity and access

POST /api/identity sets a signed HttpOnly rag_guest cookie with a 30-day lifetime and SameSite=Lax.
Production requires a stable SESSION_SECRET (at least 32 characters), explicit ALLOWED_ORIGINS and Secure cookies.
The response contains user_id and new_identity; the ID is descriptive and grants no authority by itself.
A new identity starts a fresh browser session; old browser UUIDs cannot claim historical data.
Unsafe browser requests with an untrusted Origin are rejected.

All history, ask and feedback requests require that cookie. Session/message IDs are UUIDs.
Session lists derive their owner from the cookie; a supplied user_id never overrides it.
Foreign, missing and unverified legacy session/message IDs return 404.
Feedback accepts message_id, vote (up/down), and optional comment (max 2,000 characters).

GET /api/admin/metrics and GET /metrics require Authorization: Bearer ADMIN_API_KEY.
An absent admin key disables administrative access. The dashboard accepts the key in memory and clears
it on close; it is never a VITE_* build variable or persistent browser value.

## Chat streaming

POST /api/ask accepts question (trimmed, 1–4,000 characters), decompose and an optional session_id.
The authenticated owner is checked before provider work. The response is UTF-8 text/event-stream.

| Event | Payload / behavior |
| --- | --- |
| meta | request_id, message_id, release_id (release-bound serving increment) |
| progress | step, label, eta_s |
| decomposition | original, sub_queries |
| sources | sources array |
| generation_start | model, attempt_id; discard text from any previous attempt |
| token | token, model, attempt_id; accept only the current attempt |
| done | authoritative full_answer, model, attempt_id, message_id |
| error | stable code and public message; no raw upstream errors |

Exactly one terminal done/error event completes a stream. EOF without a terminal event is an error.
Clients accept LF, CRLF or CR framing and fragmented UTF-8; malformed JSON or oversized frames fail.
A session switch or new chat aborts the current request and discards responses from older requests.
Accepted requests are committed as pending before streaming; done follows the matching succeeded/answer commit.
Failures and disconnects leave failed/cancelled records. See [storage transitions and migration preflight](storage.md).

## Process health

GET/HEAD /livez reports process liveness. GET/HEAD /readyz and /api/health return 503
during initializing, failed or stopping; only completed initialization returns 200/ready.
Authenticated asks are rejected with 503/NOT_READY before provider work until ready.
The tracked startup task has a bounded startup timeout, is cancelled and awaited on shutdown,
then retrieval clients and the database pool are closed. Production requires persistent storage.
Dependency errors exposed to callers contain no upstream exception text.

Lifecycle follows [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/);
startup cancellation follows [asyncio task cancellation](https://docs.python.org/3.11/library/asyncio-task.html#task-cancellation).
## Admission and resource limits

Each API process admits at most four concurrent inferences. Busy requests return 503 with
Retry-After. A guest may start eight requests/minute and a peer IP twenty/minute by default;
429 responses precede provider work. The server uses its ASGI peer address; do not trust
arbitrary client-supplied forwarding headers when configuring a reverse proxy.

JSON request bodies are bounded at 64 KiB even without Content-Length. Uploads exceeding
ten seconds return 408. Questions remain limited to 4,000 characters. Prompt input is capped
by UTF-8 byte size, preserving the question and truncating context at a valid character boundary.

A UTC daily global and guest token reservation is committed atomically with pending. It
charges the full input allowance, protocol overhead and output ceiling for all five possible
generation attempts, plus decomposition when requested. It survives app restarts and does
not refund failed/cancelled attempts. These are conservative accounting units; actual provider
usage and billed cost require separate measurements. The upsert ceiling follows
[PostgreSQL ON CONFLICT](https://www.postgresql.org/docs/current/sql-insert.html).
SDK retries are disabled; explicit provider fallbacks remain visible.

The pipeline has a 60-second deadline (admission/storage has a separate five-second bound).
Timeout/cancellation closes provider streams. If a synchronous call is still running, its
inference slot stays occupied until the tracked call finishes. Shutdown waits for tracked
drainers before closing retrieval and DB pools. Token/cost metrics and fault drills remain
tracked under O3/P2.

## Retrieval behavior

Each query/modality contributes an independent ranked list to RRF; ranks restart for each
list, duplicate IDs within one list count once, and ties sort by chunk ID. Decomposition
keeps its existing query selection policy, capped at three unique subqueries. At most two
subqueries run concurrently by default (`RETRIEVAL_PARALLEL_QUERIES`, maximum three).
Dense and sparse lookup run sequentially within each subquery, bounding simultaneous workers.

A failed modality leaves the other modality available, and Cohere failure keeps fused ranking.
If there are no usable rankings or hydrated sources, the request terminates with
RETRIEVAL_UNAVAILABLE before the LLM is called. Error text contains no upstream content.
Cancellation propagates through the query tasks; synchronous work remains owned by WorkTracker
until it actually finishes. Independent SSE regressions cover score/order invariance, both
degradation directions, empty retrieval, concurrency and cancellation/drain.
Manifest-bound adapters and the evaluation runner still require D4/E4 integration.

## Development verification

Use Python 3.11.17 and uv.lock; keep the isolated local virtualenv outside version control.
Run backend regressions with python -m pytest tests/unit tests/integration, and frontend tests with
node --test tests/*.test.mjs from frontend. Browser E2E and external deployment evidence remain separate.
