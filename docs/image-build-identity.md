# Declared image build identity

The runtime image now requires an explicit full lowercase Git commit through `VCS_REF`.
After copying the source and frozen dependency manifests, the Dockerfile runs
`python -m rag_release.build_identity` to write `/app/build-info.json`. Missing, symbolic,
short or malformed refs fail the image build. The producer computes the SHA-256 of the
actual packaged `uv.lock`; it does not read a deployment manifest.

The small JSON file contains only `BuildSpec.git_commit` and `BuildSpec.lock_sha256`.
It is created once, fsynced and marked read-only while the build still runs as root.
The runtime remains UID 10001, with a root-owned application directory. Neither the metadata
nor its parent/lock should be writable by that user. The OCI revision label uses the same
explicit source argument.

`read_image_build` bounds the file at 4 KiB, rejects missing/nonregular/symlink files and
unknown schema fields, and compares the declared lock hash with the actual packaged lock.
Its errors omit invalid input. The offline deployment loader compares this independently
obtained BuildSpec with the selected release. FastAPI still needs to call these boundaries;
creating metadata alone does not complete the serving cutover.

Docker Compose requires `VCS_REF` explicitly. A local candidate should be built from a Git
archive extracted into a new directory context, then addressed by its resolved image ID for acceptance.
`scripts/build_runtime_image.py` validates the commit object, applies the committed directory's
Dockerfile/ignore rules, captures Docker's iidfile and snapshots its own source before launch.
This avoids attributing dirty or unrelated untracked files to a clean commit. The trusted
builder/CI must supply and verify that relationship; a caller-controlled label by itself
cannot prove source contents.

This is a declared build record and local integrity boundary, not signed provenance or
cryptographic attestation. Registry digest publication, protected CI inputs, attestations,
quality/security gates and image-plus-manifest deployment/rollback remain C2–C4 work.

Sources:

- [Docker build variables](https://docs.docker.com/build/building/variables/): ARG values
  can become image history/provenance. Only the public source SHA belongs here; credentials
  must not be passed as build arguments.
- [Docker provenance attestations](https://docs.docker.com/build/metadata/attestations/slsa-provenance):
  attestations are a separate delivery mechanism from application JSON/OCI labels.

Thirteen unit cases validate source refs, overwrite refusal, file bounds, invalid/secret fields
and real lock mismatch. An additional isolated-container test compares the image-owned record
with its actual lock and OCI label, and checks runtime write permissions. The pre-existing
image fails that new acceptance test because the required deliverable was not present.

The directory-context replacement built from f1753b6 passed all four local image checks and
matched 69 packaged source/lock files against its archive. The full backend suite passed 638 tests.
These reports, including an earlier import-observation timeout, are retained in
evidence/validation/directory-context-20261124. Its fresh security scan still fails with 20 HIGH
findings, so the integrity result is not permission to promote or deploy this image.
