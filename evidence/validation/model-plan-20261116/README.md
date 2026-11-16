# Release model plan evidence, 2026-11-16

The final backend suite passed 492 tests with no failures/errors/skips, with 11 third-party
Pydantic deprecation warnings. Ruff passed for backend, rag_release, unit/integration/
operational/browser/support tests and embedding_space. The summary binds the raw JUnit and
exact tested worktree source map.

Fifteen new tests cover captured credentials, missing declared credentials, prompt hash
mismatches, frozen/nested plan settings, plan/manifest consistency and reservation arithmetic.
They also exercise both shared provider engines with settings reads forbidden: selected
order/models/timeouts/prompt/output bounds, cancellation and closure remain enforced.
The focused set including existing provider-boundary regressions passed 29 tests.

Independent adversarial review found no actionable defects in the scoped plan/engine changes.
Additional read-only probes covered decomposition-only missing keys, maximum Unicode questions
and masked JSON serialization. Cross-model CLI review was skipped in this autonomous context.

actual-release.json records an actual offline configuration check against manifest
94375d81a4d10721cd92285367c3530b9a118c7a62865bd59c8b5ce75e175779 and three previously verified
artifact passages. All five declared provider credentials were present (values are excluded);
prompt definitions matched, the generation prompt used 3,976 bytes and decomposition used
2,176 bytes. The reservation was 130,240 units without decomposition or 156,288 with it.
The generator's source prefix was checked and closed before opening any model client.
The exact verification script is retained as actual-release.py.txt and bound by its hash.
This is not evidence of credential authorization, model inference/quality, latency or billing.

FastAPI still uses transitional legacy-plan adapters and does not yet capture the complete
release runtime before persistence. DB reservation still uses the existing conservative global
settings path until that cutover. Source/manifest/worker lifecycle and API snapshot tests remain
required; full D4 is not complete.

The six-file public Space upload remains unperformed after automatic review rejected the
missing explicit public-payload authorization. Its approval question is still pending.
No remote provider inference, publication, deployment or promotion occurred in this increment.
