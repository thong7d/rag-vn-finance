# Runtime and encoder Space evidence, 2026-11-16

The final local backend suite passed 514 tests with no failures/errors/skips, with eleven
third-party Pydantic deprecation warnings. Ruff passed for the platform directories and the new
wheel exporter. summary.json binds raw junit.xml and the exact tested source map.

New component cases cover frozen ReleaseRuntime composition, refusal of mixed releases and
unverified encoders, source preservation, pointer replacement during retrieval, and owned
provider iterator cleanup. These are not ASGI admission/startup tests; route/factory/DB
reservation wiring remains open.

The Space deployment receipts and build logs preserve an actual initial failure and guarded
rollback. The conventional hash-option export was incompatible with the requirements Spaces
adds to pip. The repaired exporter uses reviewed exact Linux/Python3.12 wheel URLs with SHA-256
fragments. Eight exporter regressions passed. Real pip accepted a correct tiny-wheel hash and
rejected an incorrect one; the complete platform-injected requirement set was resolved by UV.
The platform datasets dependency was added to that graph, producing 107 reviewed Linux wheels.
Startup now refuses an inconsistent installed graph using pip check.

encoder-665ddab.json records the actual successful numerical run on Space source
665ddab09efd97000092228fdb9bff1c1a6db137: three real passage vectors matched the pinned GPU
artifact with maximum component difference 3.259629011154175e-7; one query returned finite
unit float32 output of shape [1024]. Four inference submissions are recorded in the matching
ledger. Forty seconds is the maximum sum of decorator allocation caps, not measured usage.

A later source correction preserves legacy unit normalization. The original pinned model's
modules.json contains Normalize, so its false encode flag did not imply raw output. Six
handler tests reproduce/guard normalization, empty inputs and prefixes. The model's mean
pooling and 512-token/non-lowercasing configuration were also checked.

The latest Space source is d8f6ca947c10d7214b9a555c84c0a5dd35afa317.
encoder-current-metadata.json verifies its exact source/contract and successful startup pip
check using CPU-only endpoints. source-readback-current.json independently matches all six
public source/config files against the pinned Hub commit and current worktree bytes. Its fresh numerical/real nonempty legacy check is pending
additional user authorization, because the first four-inference budget was exhausted.
The earlier source's canary must not be represented as acceptance of the revised source.

See docs/incidents/2026-11-16-encoder-space.md for the complete sequence and corrected
normalization assumption. No article text or vector values are included in this evidence
directory; only IDs, hashes, metrics, code/config receipts and logs. Logs are retained as
deterministic gzip archives, with compressed and decompressed SHA-256 values in proofs.json.
This preserves their original whitespace and EOF bytes without weakening source diff checks. The verification scripts
are retained as text and bound by hashes. No Qdrant alias, backend serving release or
production security/quality acceptance was changed.
