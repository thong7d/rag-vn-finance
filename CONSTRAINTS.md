# Production platform acceptance contract

- User branch instruction: implementation stays on `microservices-migration`; `main` is promoted only after the stability and acceptance gates pass.
- No authorization by browser-supplied UUID; signed guest identity and owner checks on every resource.
- Protect admin and operational metrics; no credentials/content in bundles, logs, test fixtures or images.
- Same-origin browser API; explicit origin validation; max question 4,000 characters.
- Four concurrent inferences per API instance; 60s deadline; persistent daily token reservation plus guest/IP quotas.
- One immutable release per request binds dense/sparse/model/prompt configuration.
- Production done means authoritative answer durably committed. Failure/cancellation have explicit states.
- Fallback starts a new attempt; never concatenate tokens from different attempts.
- History retention 30 days; unsigned legacy UUIDs cannot claim existing history.
- Serving/evaluation share behavior. Fixed canary; doc-level tuning/holdout split; 30 human-reviewed extra cases.
- User scope decision 2026-11-16: retain corpus 2015–2024; evaluate 138 in-scope QA, preserve the original 150 QA and separately retain 12 QA sourced from 2025. Numerical release gates remain unchanged.
- AIO and RAGAS reported separately. Evaluator/infrastructure errors never masquerade as quality scores.
- Release gate: Hit@5 and MRR@5 decline <=0.02 from reproduced baseline; holdout RAGAS faithfulness >=0.90
  and answer relevancy >=0.80. Unknown or incomplete evaluation blocks promotion.
- Target, not a claimed result: 20 warm real-provider requests at concurrency 2, TTFT p95 <=15s,
  completion p95 <=45s; cold starts reported separately.
- Candidate, migration and image/security checks precede deployment; rollback image and manifest together.
- No skipped/deleted/weakened tests or suppressions to hide failures.
- Completion requires reviewed data, operational/remote evidence and a playable 5–7 minute demo.
