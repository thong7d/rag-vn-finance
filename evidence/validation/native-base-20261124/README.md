The candidate image from df726bc passes five image/native checks, 69 source/lock comparisons,
isolated PostgreSQL migration/driver probes, verified public TLS metadata and real private
SQLite compatibility checks. `report.json` binds each gzip receipt to both compressed and raw
SHA-256. Gzip preserves original bytes across Git newline conversion. The private SQLite file
and its compressed transfer are deliberately excluded.

SQLite comparison covers four fixed queries plus hydration/content integrity, not the full QA
set or production cold-start performance. PostgreSQL is a disposable isolated test server,
not Neon. TLS metadata makes zero GPU calls and does not complete encoder numerical checks.
The strict JSON probe correction and earlier transport timeouts are described in the report;
no raw failure receipt is claimed for observations that were not retained.

Security still fails; see ../../security/trixie-20261124/summary.json. No promotion is authorized
by these compatibility results.
