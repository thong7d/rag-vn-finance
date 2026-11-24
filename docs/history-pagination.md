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
API slice does not complete frontend load-more behavior, retention or the O2 storage gate.

After independent review, all 75 local SQL/HTTP cases pass, including equal-timestamp session
ordering, denied pages with no message query, and default/maximum parameter forwarding.
Byte-preserved raw evidence is in `evidence/validation/history-pagination-20261124`.
