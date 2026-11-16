# ADR-004: verify sparse bytes once, own query connections per call

Status: implemented resource boundary; full D4 serving wiring remains open.

A VerifiedSparseArtifact is constructed with a validated immutable ReleaseManifest v2.
Construction checks regular-file identity/size, SHA256, FTS schema/tokenizer, counts and ID
set, then binds embedded corpus/document/config provenance to the manifest. It retains only
the frozen manifest, small chunk report, artifact path and filesystem identity stamp.
Temporary startup ID validation does not retain article text or a whole-corpus metadata map.

Each search/hydration opens its own SQLite mode=ro&immutable=1 connection in the caller's
thread and closes it before returning, including exception paths. Search and hydration
limits reuse the same implementation as the existing full-verification reader. No connection
is shared between request threads and no full-file hash runs on the query path.

This optimization requires a trusted immutable artifact path with no untrusted filesystem
writer. Device/inode/size/mtime/ctime/mode checks before and after queries reject ordinary file
replacement, deletion or modification. These checks are not a cryptographic rescan of every
page on every request, and do not promise detection of all metadata-preserving attacks or
silent hardware corruption. Deployments must publish new artifacts at new paths and verify
them before selection; a changed file is refused rather than refreshed in place.

Ten cases cover concurrent threads, frozen configuration, manifest mismatch, bounds, file
changes and absent-file refusal. The parallel test verifies 40 independent read-only
connections are closed, while making any query-time hash fail. The actual 324,968,448-byte
candidate also passes: one full hash, 20 searches plus 20 hydrations over four threads,
100 returned rows, no persistent connection. Its bytes and published SHA256 are unchanged.
Raw local evidence is under evidence/validation/verified-sparse-20261116.

The current FastAPI startup still uses its legacy loading path. This resource alone does
not complete per-request snapshotting, pinned downloads, Qdrant/encoder verification, provider
configuration, evaluation or promotion. It does not change the prior image security disposition.
