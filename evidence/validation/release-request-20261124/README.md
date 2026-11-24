The request path captures one verified runtime before admission/persistence awaits and uses
its release identity, token reservation, decomposition, retrieval and generation. Local ASGI
tests verify committed state at response boundaries and cancellation/stream cleanup. Storage
tests use real SQLite transactions, including rollback after a global reservation write when
the guest budget fails. Provider/retrieval boundaries are fixtures.

The full backend run passes 652 cases. Independent review then identified two test coverage
gaps. Their added assertions and one additional rollback case pass in the final 39-case focused
run; production code did not change between those runs. Counts are kept separate. Source
snapshots preserve the actual final focused-run bytes; raw/gzip hashes are in report.json.

Lifespan configuration/publication and actual complete startup remain open. Without a runtime,
the API temporarily uses legacy serving. These results do not approve a live release or image
for deployment, and the native candidate still fails its security gate.
