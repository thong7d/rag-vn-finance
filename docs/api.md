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
Request deadline and durable terminal states are separate S4/O1 acceptance items.

## Development verification

Use Python 3.11.17 and uv.lock; keep the isolated local virtualenv outside version control.
Run backend regressions with python -m pytest tests/unit tests/integration, and frontend tests with
node --test tests/*.test.mjs from frontend. Browser E2E and external deployment evidence remain separate.
