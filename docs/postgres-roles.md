# PostgreSQL role separation

Use distinct credentials for runtime, migration owner and cleanup. The runtime must not own
the schema/tables or inherit an owner/admin role. Guest isolation remains enforced by signed
identity and API ownership checks; a shared database service role is not per-guest row security.

`ops/postgres/runtime-grants.sql` provides the application's additive runtime grants after
migrations. It grants schema USAGE, SELECT/INSERT on sessions/messages/feedback/budgets,
UPDATE only on columns used by application transitions, and read-only evaluation logs.
It grants no DELETE, schema CREATE or ownership, and no UPDATE on session user_id/owner_verified.

Apply only to a newly provisioned non-owner role after auditing effective privileges, including
PUBLIC and inherited roles. The script does not revoke existing privileges or make an existing
administrator account least-privileged. PostgreSQL grants accumulate; column-level restrictions
do not override broader table grants. See [official GRANT documentation](https://www.postgresql.org/docs/current/sql-grant.html).

For an operator-approved database, supply the owner connection through a protected libpq
service/environment and run psql with ON_ERROR_STOP, a single transaction, and schema/runtime_role
variables. For example, with the connection already selected:

```text
psql --set=ON_ERROR_STOP=1 --single-transaction --set=schema=public --set=runtime_role=finance_runtime --file=ops/postgres/runtime-grants.sql
```

Keep runtime credentials in DATABASE_URL; only the schema owner uses DATABASE_MIGRATION_URL.
RETENTION_DATABASE_URL uses a separate cleanup role as described in retention.md. Do not grant
the runtime membership in the cleanup role to avoid maintaining separate credentials.

The operational PostgreSQL test consumes this exact policy and performs real pending/success
request transactions, feedback upsert and owned history reads. It requires permission-denied
SQLSTATE42501 for DDL, DELETE and ownership-column mutations. It runs on a disposable localhost
server/schema, never Neon. A passing local test does not prove the deployed roles have these
effective privileges; production configuration/audit and scheduled retention remain open.

The final isolated run passes pending/success/failed/cancelled transactions, session reuse,
history reads and persisted feedback vote/comment edits with this exact policy. The four
negative statements return SQLSTATE42501. Ruff and independent targeted review pass.
Receipt and policy hash: evidence/validation/runtime-role-20261125.
