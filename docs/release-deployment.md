# Pinned runtime deployment inputs

`services.release_deployment.load_runtime_config` is an offline boundary between deployment
inputs and `RuntimeInitializer`. It validates configuration before network I/O, storage writes
or application readiness. The loader and [image metadata producer](image-build-identity.md) are implemented and tested;
FastAPI lifecycle/request cutover and complete image/release acceptance remain required.

The caller supplies a deployment JSON path, its expected SHA-256, an independently obtained
`BuildSpec`, and an external credential mapping. The image build identity must come from trusted
image-owned metadata. It must never be copied from the manifest to make the comparison pass.
The loader does not produce or attest that image identity.

The strict version-1 `RuntimeDeployment` model contains:

- `manifest`: basename and SHA-256 of the schema-v2 release manifest.
- `reference`: basename and SHA-256 of the private canary JSON artifact.
- `encoder`: exact Space ID, full source commit and complete `EncoderContract`.

The three JSON files live in the same deployment directory. Artifact filenames are basenames;
slashes, backslashes, absolute paths and drive syntax are refused. Files must be regular, not
symlinks. Deployment/manifest reads are bounded at 256 KiB and reference reads at 1 MiB.
All checksums are verified before returning configuration; the manifest additionally verifies
its release identity. Unknown fields and schema versions are refused.

```mermaid
flowchart LR
  Pin[Deployment SHA] --> D[Deployment JSON]
  D --> M[Manifest file + SHA]
  D --> C[Private canary file + SHA]
  D --> E[Encoder source + contract]
  M --> L[Offline loader]
  C --> L
  E --> L
  I[Independent image BuildSpec] --> L
  K[External credentials] --> L
  L --> R[RuntimeStartupConfig]
  R --> S[Tracked startup verification]
```

Credentials do not belong in the deployment JSON. `ReleaseModelPlan` binds only the declared
allowlisted model credentials. The loader separately captures `HF_TOKEN`, `QDRANT_URL`,
`QDRANT_API_KEY` and `COHERE_API_KEY`. Other mapping entries, such as a database URL, are not
retained in the runtime configuration. Secret values are excluded from representations.
Errors remain generic, including when a forbidden inline secret caused Pydantic validation
to fail.

`RuntimeStartupConfig` refuses a build/lock or encoder mismatch. The initializer then verifies
canary semantics, SQLite content and IDs, Qdrant membership, the running Space and real numerical
canaries. The offline loader alone does not prove any of those remote/runtime properties.

A local bundle for historical release
`94375d81a4d10721cd92285367c3530b9a118c7a62865bd59c8b5ce75e175779` was prepared from the
already verified manifest/reference files, without external calls. Its declared historical
build pair is schema-compatible; the current checkout build pair is correctly refused.
The historical pair is a package declaration, not running-image attestation. The private canary
file contains reference texts/vectors and stays in ignored local artifacts. Only the preparation
script, hashes and summary receipt belong in tracked evidence.

Nineteen focused tests cover pins, traversal, missing credentials, independent build mismatch,
forbidden inline secrets, size limits and strict schema versions. These checks do not close
D4/C3 or authorize deployment. Complete image identity, latest-source numerical acceptance,
actual complete startup and quality/security gates remain open. FastAPI now loads the bundle
when both `RELEASE_DEPLOYMENT_PATH` and `RELEASE_DEPLOYMENT_SHA256` are set. Its factory reads
the image-owned build metadata/packaged lock independently, uses `RELEASE_CACHE_DIR` for the
verified SQLite cache and captures only declared model/retrieval credentials. Missing or wrong
files fail readiness; configured release startup never selects legacy serving as a fallback.
These code paths do not make the historical package compatible with a newly built image.
