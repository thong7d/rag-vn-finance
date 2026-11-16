# ADR-002: Verify dense candidates against ordered float32 artifacts

## Status and date

Accepted for candidate construction, 2026-11-16. Serving migration and promotion remain D4/E4.

## Context

A count or collection name cannot show that Qdrant contains the intended chunk/vector pairs.
Qdrant's collection points_count is an approximate statistic. Re-running a builder against
a completed but damaged collection must report the corruption rather than repair it silently.

## Decision

Build a physical candidate collection from a fingerprint of the chunk file, embedding file,
encoder configuration and distance metric. Each point uses UUIDv5 over the complete content
ID and stores only chunk_id/doc_id in its payload. Original text remains in versioned SQLite.
The candidate's metadata records provenance and building/complete state.

Use Dot on verified unit float32 embeddings. Dot is cosine for unit vectors, and avoids a
second upload-time normalization that can change stored float32 values.
[Qdrant documents its automatic cosine normalization](https://qdrant.tech/documentation/manage-data/collections/).
The manifest now explicitly requires distance=Dot. No production manifest has yet been
published under the new release contract; future manifests must declare this field.

Before any database mutation, validate chunk contents/order/config and the embedding file,
ordered IDs, dimensions, finite values, unit norms and checksums. Upload only to the candidate.
Then use exact count and stream every point back in bounded batches, checking UUID, complete
ID membership, source doc_id and each float32 vector against the ordered artifact. Mark complete
only after verification. Recheck the embedding file checksum after upload.

An interrupted building candidate with identical provenance can resume idempotent uploads.
A completed candidate is verified and reused without writes. Corruption or mismatched
provenance is an error, with no automatic repair or publication. This is application-level
immutability; runtime credentials and deployment controls must restrict external writes.

## Evidence and limits

The builder and actual CLI have been exercised against isolated Qdrant 1.20.0 in Docker.
Cases cover exact vector/payload identity, missing/corrupt points, corrupt source vectors,
NaN despite a recomputed outer checksum, interruption/resume and stale approximate statistics.
The embedding stage in these small tests is injected; it does not prove the real E5 workload.
Full-corpus GPU results, candidate publication and serving/evaluation gates remain separate.
