# Encoder contract evidence, 2026-11-16

The final backend suite passed 477 tests with no failures, errors or skips. Ruff passed for
backend, rag_release, tests/unit, tests/integration, tests/operational, tests/browser,
tests/support and embedding_space. The raw JUnit, source map and summary bind the exact
tested worktree. Eleven third-party Pydantic deprecation warnings remain.

Thirty-nine focused gateway cases cover exact metadata and response identity, revision and
normalization drift, replayed inputs, invalid vector dimensions/values/norms, wrong numerical
canaries, fixed precision tolerances, bounded waits/cancellation and manifest switching.
Thirteen CPU protocol cases cover the prepared Space input/metadata boundary.

Independent adversarial review found two defects: Literal boolean/numeric substitution in
Pydantic and using a dot product without dividing by the actual vector norms. Five new test
cases reproduced both defects before fixes; all now pass. The second review found no remaining
actionable issues within the client-contract scope. A separate review found no actionable
issues in the prepared Space source. Cross-model CLI review was skipped in this autonomous
continuation; no external CLI was invoked.

The six-file, 162,055-byte code/config bundle under embedding_space/ pins Gradio 6.30.0,
Spaces 0.51.3, Torch 2.8.0, Transformers 5.22.2, NumPy 2.4.6 and huggingface-hub 2.4.0.
Its separate uv.lock was resolved and requirements.txt exported with package hashes.
Local syntax/CPU tests do not verify dependency installation or GPU execution.

Automatic approval review rejected upload to the existing public Space
thong7d/e5-embedding-api because explicit public-payload approval was missing. A precise
approval question is pending. No upload, Space restart, GPU inference or serving promotion
occurred in this increment. The old Space source is still
7bb019cc3de9138159d29de8b87d84849711c652.

reference-preparation.json records an actual offline verification of the full chunk/vector
artifacts against the manifest and verified SQLite. Three references were selected at rows 0,
25,817 and 51,633, with matching content-addressed payloads and 1,024-dimensional finite unit
vectors. Their local canary-file hash and individual text/vector hashes are recorded; no raw
article text or vector values are included here. The exact preparation script is retained as
reference-preparation.py.txt and bound by script_sha256. No model-provider calls occurred.

Actual private SQLite and Cloud dense resource verification remain recorded in
../dense-startup-20261116/. The encoder still needs an actual metadata/runtime observation
and numerical passage comparison against the verified GPU artifact. FastAPI is not yet
wired to this new resource; full D4, model quality, SLO and production security gates remain open.
