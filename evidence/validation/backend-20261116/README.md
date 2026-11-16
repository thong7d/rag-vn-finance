# Local backend validation, 2026-11-16

- `junit.xml` is the unmodified pytest report: 352 passed, zero failures/errors/skips.
- `summary.json` records its SHA256, Python/tool versions, local test scope and byte hashes
  of the exact tested source/test/lock files. The base Git commit plus this worktree snapshot
  identifies what was tested; do not infer the tested state from the parent commit alone.
- This run used local Python 3.11.17. The separately accepted Docker candidate uses Python
  3.11.18; its three image checks/security results are recorded under evidence/security.
- The configured 50ms/100ms deadlines and four-worker capacity assertions remain unchanged.
  Functional stage-specific cancellation tests control the expiry of real asyncio.Timeout
  scopes after their required state is reached; a separate elapsed-deadline test remains real.
  Both stage-specific scenarios were also verified with injected 80ms executor delay.
- Worker setup sequences database admission while retaining four simultaneously blocked real
  workers, then expires their scopes and verifies a fifth request is refused until drain.
- The new sparse schema/tokenizer corruption cases reproduced failure with rebound outer
  checksums before the reader guard. The actual 51,634-chunk candidate also passed the new
  guard and search/hydration; its SQLite bytes/SHA256 were not changed.

Before copying the XML, configured credential values were checked against its bytes without
printing those values. The report contains test metadata, not production article/chat data.
This evidence does not establish hosted CI, real-provider quality/latency, deployment success
or acceptance of the 16 unresolved HIGH findings in the separate image scan.
