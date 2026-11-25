# Durable request storage

The server commits a pending ChatMessage before accepting an SSE response. A successful
answer becomes succeeded in the database before done is observable. Failed retrieval,
generation, deadline and client disconnects terminate the pending record with a safe
error_code. The response owns and closes its nested async iterators on disconnect.

A database failure cannot produce done. If storage stays unavailable during failure cleanup,
the pending row remains recoverable; startup marks only requests older than 70 seconds as
PROCESS_RESTARTED. This avoids cancelling a live request during a rolling restart.
Periodic recovery and retention are tracked in O2. Production requires PostgreSQL.

request_id is unique; configured release requests capture one verified runtime before admission
and persist its release_id and explicit token reservation. Legacy unpinned serving may still
have a null release_id. Actual full release startup/promotion acceptance remains D4 work.
Historical rows preserve their content
and receive succeeded status, while legacy session owners remain unverified.

Feedback has a unique constraint on (message_id, user_id), an atomic upsert and a foreign key
to the owned, succeeded message. Incomplete answers return 409. Session deletion cascades
through messages and votes.

## Migration preflight

Use DATABASE_MIGRATION_URL with a direct schema-owner connection. The runtime URL should
use a separate least-privilege credential and pooled endpoint. Run Alembic upgrade head
before the new service can pass readiness.

Before migration 003, inspect duplicate feedback with:

```sql
SELECT message_id, user_id, count(*)
FROM user_feedbacks
GROUP BY message_id, user_id HAVING count(*) > 1;
```

An existing duplicate blocks the unique constraint. Export the affected rows, reconcile the
current vote with the owner, and retain the export before applying the migration. Migration
003 deliberately does not delete historical votes. Fresh and legacy upgrade tests use
isolated PostgreSQL schemas, preserve unverified ownership, and run Alembic schema-drift checks.

## Runtime pool ownership

Each API process owns one pool with size five, no overflow and a three-second checkout wait.
SQL parameters are hidden, and initialization failures log only exception type. Calling init_db
again reuses the existing engine/factory; changing credentials requires explicit disposal or a
process restart. This does not configure a hosted provider's separate pool limits.

Shutdown detaches the engine and session factory before awaiting physical cleanup, so get_db
cannot issue a session from the retired factory. Retired pools remain owned through failures
and cancellation: failed cleanup can be retried, and caller cancellation propagates after its
cleanup finishes. A replacement engine created during cleanup is retained. Concurrent cleanup
callers re-read the registry before retrying, preventing stale duplicate disposal tasks.

Main lifespan drains retained request workers before disposing database resources. Checked-out
connections must return before pool shutdown; this ownership contract does not forcibly cancel
arbitrary external sessions. The cleanup CLI has a separate single-connection pool.
