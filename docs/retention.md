# Thirty-day history retention contract

Bounded message expiry, expired first-question clearing and empty-session cleanup are
implemented; scheduled activation remains open.

Use a single timezone-aware UTC cutoff computed as run time minus 30 days. The boundary
is strict: records exactly at the cutoff remain. Cleanup must not use client-supplied time
or infer ownership from a UUID. Only sessions with owner_verified=true are eligible.
Unsigned legacy sessions and their messages/feedback remain untouched by this job.

Expire terminal messages whose created_at is before the cutoff and whose completed_at is
either absent (historical rows) or also before the cutoff. Pending requests remain protected;
stale-request recovery is a separate state transition before later retention eligibility.
Messages created long ago but completed recently remain until their terminal timestamp expires.
Feedback must be removed through the existing database cascade with its expired message.

Session.updated_at alone is insufficient: an active conversation can contain expired messages.
Clear the duplicated first_question when its session creation predates the cutoff, without
artificially refreshing updated_at. Remove verified sessions only when empty and inactive
before the cutoff. Preserve sessions containing pending or retained recent messages.

The cleanup operation must be bounded, transactional and repeatable. A dry run reports counts
without writes or question/answer/owner content. Before enabling any scheduled production job,
verify PostgreSQL concurrency with request admission/completion, including inserts into sessions
selected for deletion, and ensure newly created feedback cannot escape the cascade. Batch
selection must not erase concurrently updated sessions based on an earlier unlocked snapshot.

Acceptance requires local SQLite and isolated PostgreSQL cases for cutoff boundaries, legacy
protection, pending requests, recent completion, active-session old messages, feedback cascade,
duplicated first-question removal, rollback on failure, repeated execution and concurrent
admission. Production activation and least-privilege job credentials remain separate from
writing the implementation. Never run cleanup against Neon as a test.

`services.retention.expire_messages` implements only terminal-message expiry. It defaults to
dry-run, accepts batches of 1–1,000, and leaves commit/rollback to its caller. Selection runs
without ORM autoflush, including when the caller has pending changes. PostgreSQL write-mode
selection uses FOR UPDATE SKIP LOCKED and deletion rechecks eligibility. Dry-run counts only
the bounded batch, not all eligible records. Use a clean dedicated session for a cleanup job.

Fifteen SQLite tests pass, plus sixteen tests on a disposable pinned PostgreSQL server. The
PostgreSQL case holds worker A's deletion transaction open while worker B completes another
one-row batch, then verifies both commits. Test resources were localhost-only and removed
afterward. These results establish this message-expiry slice, not session cleanup, scheduler
operation, full retention compliance or production Neon behavior.

`clear_session_questions` clears only duplicated question text from verified sessions created
strictly before the cutoff. It preserves updated_at explicitly, supports bounded dry-run and
caller rollback, and uses locked batches for PostgreSQL workers. It neither deletes sessions
nor changes their messages. Focused coverage now passes 23 SQLite cases and 25 isolated
PostgreSQL cases, with separate dirty-session, rollback and concurrent question-worker checks.
Byte-preserved receipts are in evidence/validation/retention-questions-20261124.

`prune_empty_sessions` removes only verified sessions with updated_at strictly before the
cutoff and no messages. Write-mode locks selected parents with FOR UPDATE SKIP LOCKED and
rechecks emptiness in DELETE. It shares dry-run, validation and caller-transaction guarantees.
Thirty-two SQLite and thirty-six isolated PostgreSQL cases pass. A writer holding a parent
FK lock causes cleanup to skip that session; a separate cleaner-first rollback case preserves
the writer's parent/message. Its task-incompletion observation does not independently prove a
PostgreSQL lock-wait state. Evidence: evidence/validation/retention-empty-20261124. Scheduling,
least-privilege job credentials and operational production proof remain open.

## Bounded job orchestration

`services.retention_job.run_retention` takes a factory for fresh dedicated async DB sessions.
It captures one UTC time, runs message expiry, question clearing and empty-session pruning
in that order, and commits all three steps in one transaction per cycle only with apply=true.
Dry-run is the default and previews one bounded cycle. Output contains only counts, batch
count and dry-run status; it contains no message text or guest identifiers.

Defaults are 500 rows per operation, ten cycles and a 30-second deadline. Allowed maxima
are 1,000 rows, 1,000 cycles and 300 seconds. A deadline or failure rolls back the current
cycle; already committed earlier cycles persist. Counts are published only after a cycle's
transaction completes. A returned result is bounded execution, not proof of global exhaustion:
concurrent workers may have locked other eligible rows. Repeat jobs are safe for remaining rows.

The orchestrator creates no schema and does not run migrations. Use a dedicated cleanup role
and fresh session factory when wiring a scheduler. No CLI, automatic startup cleanup or hosted
schedule has been activated by this implementation. PostgreSQL integration tests run only on
disposable localhost databases; production activation and operational monitoring remain open.

## Standalone command

Provide `RETENTION_DATABASE_URL` through the process environment using a dedicated cleanup
credential. The command does not load a .env file or fall back to runtime/migration URLs.
Run `python backend/retention_cli.py` from the repository root for a dry run; add `--apply`
to commit. Optional flags are `--batch-size`, `--max-batches` and `--timeout-seconds`, with
the bounds above. Successful output is a JSON count report. Failure returns exit1 and a
generic error code/type; earlier completed cycles may already be committed, so retry safely.

PostgreSQL URLs may use postgresql or postgresql+asyncpg and optional sslmode=require or
verify-full. Other query options are rejected. Remote connections always verify certificates
and hostnames through the default trusted CA context. `RETENTION_ALLOW_LOCAL_PLAINTEXT=1`
is accepted only for localhost, 127.0.0.1 or ::1 test servers. The engine has one pooled
connection, no overflow, hidden parameters and guaranteed disposal on success/failure.

The isolated CLI test uses a temporary role with schema USAGE, SELECT/DELETE on the three
history tables, UPDATE(first_question,updated_at) on sessions and UPDATE(id) on messages
for row locking. It has no schema CREATE grant, migration ownership or unrelated table grants.
Eleven unit cases and sixty isolated PostgreSQL cases pass, including a real CLI subprocess
preview/apply with that restricted role. No production role or scheduler is created by these
tests. CLI raw receipts are in evidence/validation/retention-cli-20261124.
