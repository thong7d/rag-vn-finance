# ADR-003: package verified artifacts before serving or promotion

Status: implemented and tested, 2026-11-16; actual serving migration and quality acceptance remain separate.

A package is an immutable local directory containing `manifest.json` and a small provenance
`report.json`. Packaging reads the complete chunks/vector/SQLite artifacts, dense build report
and pinned SQLite publication receipt. It checks their common corpus, chunk/config hashes,
ID set, counts, embedding dimensions and vector digest. Dense collection identity must match
its content fingerprint, and the receipt must bind the exact SQLite build report and file.
The serving configuration supplies pinned prompt/provider/retrieval/reranker settings and
source commit. Its lock hash must match the supplied lockfile. Only the implemented
`whitespace_vi_v1` sparse tokenizer is accepted. No credential values enter the package.

Every small source report is hashed from the bytes actually parsed. The package records those
hashes and its own manifest hash; changed inputs cannot overwrite an existing output. Identical
inputs can reuse byte-identical output. Corruption or disagreement fails before atomic publication.
The command performs no remote writes and makes no serving or promotion decision.

This is a provenance boundary, not proof that the candidate meets quality or latency gates.
A local dense build receipt does not establish cloud publication. Serving must separately verify
the selected manifest, pinned artifact bytes, actual Qdrant collection and encoder/prompt contract.
Evaluation must bind that same release, and unknown or failing results still block promotion.
The source commit is a declared reviewed reference; packaging validates its shape and the actual
lock bytes, while image/deployment verification must establish correspondence with executable code.
