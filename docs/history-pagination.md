# History pagination

Both authenticated history endpoints accept `limit` (1–100) and `offset` (0–10,000).
Session lists default to 20 rows; message lists default to 100. Response fields remain
`sessions` and `messages`. A page shorter than the requested limit marks the current end.
Out-of-range parameters return 422 before storage access.

Session order is updated_at descending, then session ID descending. Message order is
created_at ascending, then message ID ascending. The ID tie-breaker makes equal timestamps
deterministic. Every session page filters the server-authenticated verified owner; every
message page first verifies session ownership. Foreign, legacy and missing sessions remain 404.
The browser cannot choose an owner through query parameters.

Offset pagination does not provide a snapshot across requests. Concurrent inserts or updated
sessions can shift page boundaries; clients should refresh/deduplicate by ID. This bounded
API slice does not complete retention or the O2 storage gate.

The session sidebar now loads additional 20-row pages on demand, deduplicates IDs and stops
on short pages or the offset cap. Failed pages preserve existing rows and retry the same offset.
Closing/reopening, changing the user or active session cancels/invalidates old page requests;
duplicate synchronous clicks cannot start parallel page loads. Message history pagination is
available through the API; its UI remains separate work.

All 19 frontend unit cases and six isolated Chrome cases pass, including page retry, stale
responses, duplicate clicks and existing chat/SSE regressions. Vite build and frontend/browser
lint pass. Browser receipt: evidence/validation/history-ui-20261124. This is local fixture
acceptance, not hosted deployment or live-provider quality evidence.

After independent review, all 75 local SQL/HTTP cases pass, including equal-timestamp session
ordering, denied pages with no message query, and default/maximum parameter forwarding.
Byte-preserved raw evidence is in `evidence/validation/history-pagination-20261124`.
