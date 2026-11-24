# Runtime image and current security gate

Build from the repository root. The example uses POSIX shell syntax; in PowerShell, set
`$env:RUNTIME_IMAGE = 'finance-news-runtime:candidate'` and then run the pytest command
without the inline environment assignment.

```text
python scripts/build_runtime_image.py --output .artifacts/images/candidate-UNIQUE
RUNTIME_IMAGE=sha256:IMAGE_ID python -m pytest tests/operational/test_runtime_image.py tests/operational/test_image_build_identity.py -q
docker run --rm --network=none sha256:IMAGE_ID alembic -c /app/backend/alembic.ini heads
docker scout sbom --format spdx --output sbom.spdx.json local://IMAGE_ID
docker scout cves --only-severity critical,high --exit-code --format sarif --output cves.sarif.json local://IMAGE_ID
```

The builder prints the resolved image ID/tag; use that ID as RUNTIME_IMAGE for acceptance.
Its output directory must be new. It validates a full commit object, extracts a Git archive
to a private directory context, uses that directory's Dockerfile/ignore rules, and inspects
the immutable ID recorded by Docker's iidfile. Builder source and hashes are retained before
launch. No registry publication occurs. See the [build-context incident](incidents/2026-11-24-runtime-build-context.md).

Latest local candidate (2026-11-24): source aee8ff9, image
sha256:33a069e4b73c94d2782d2893852f106a8317421c1658798221ecea901ede5cc9.
Five unchanged image/native checks pass and 70 packaged source/lock files match. The initial
import check exceeded its 30-second guard; a separate main-import diagnostic measured 6.792s,
and serial replay passed without raising the guard. Cause is not established. Fresh SBOM exits0;
CVE scan exits2 with four unresolved OpenSSL HIGH findings and no CRITICAL in the filter.
Raw evidence is in evidence/validation/loaded-lifespan-image-20261124 and
evidence/security/loaded-lifespan-20261124. No image/release promotion or deployment is claimed.

Previous native compatibility candidate: source df726bc, image
sha256:fecf372685104095228977fdc841e013fa3c4b250f1b48cadf4e1037cc0f66ea.
Five isolated image/native checks and 69 source/lock comparisons pass. Real pinned SQLite
verification/search/hydration, isolated PostgreSQL migrations/driver and actual TLS metadata
also pass. Fresh Scout reports 4 HIGH and zero CRITICAL in the requested filter, down from
20 HIGH on the prior directory-context Bookworm image. Security acceptance still fails:
CVE exit is 2, and the SBOM command timed out after writing its output. Exact evidence and
limits are in evidence/validation/native-base-20261124 and evidence/security/trixie-20261124.
Older scans below are historical evidence, not the current candidate's result.

The build now requires `VCS_REF` to be the full committed source SHA and generates a
root-owned read-only `/app/build-info.json` with the actual packaged lock hash. See
[image build identity](image-build-identity.md). This declared record does not replace
registry/CI provenance or security acceptance.

The local builder explicitly uses `--load`. With the Docker container driver, an unspecified
output can remain only in BuildKit cache, as documented by [Docker](https://docs.docker.com/build/builders/drivers/docker-container/).
The first lifecycle-source build reached metadata generation but produced no locally loadable
image; it is rejected, not acceptance evidence. Raw output and the original builder snapshot
are retained in evidence/validation/builder-export-20261124. Thirteen builder tests pass after
adding explicit local export; the corrected actual image still needs building and verification.

The root `.dockerignore` allowlists runtime Python source, Alembic configuration/template and
`pyproject.toml`/`uv.lock`. Real `.env` files, corpus/evaluation data, Git metadata, credential
material and local caches do not enter the context. `backend/docker-compose.yml` uses this
root context; its `.env` is supplied at runtime only. Do not publish `docker compose config`
output containing resolved credentials. Migration configuration resolves relative to its own
file, so discovery works from the image's default `/app` directory.

The experimental Dockerfile now uses a shared Python 3.11.18 Trixie base pinned by digest,
with six exact native binary upgrades described in [ADR-006](decisions/006-native-base-security-refresh.md).
Its image/native compatibility checks pass; security and production promotion remain open.
The dependency stage pins uv by digest and installs only
frozen runtime dependencies. The final image contains the venv,
backend and shared `rag_release` modules. It runs as UID 10001 and has a `/livez` health check.
Global pip/setuptools/wheel/vendor copies, ensurepip and SUID/SGID executable bits are removed
from the runtime layer. Torch, transformers, dev tests and the uv installer are absent from
runtime. The server honors `PORT` and currently ignores forwarded proxy headers; trusted proxy
configuration for hosted deployment remains C3. A missing dependency leaves `/readyz` at 503.

On 2026-11-16 the new image passed all three operational acceptance checks, including shared
imports, a credential-free/network-isolated liveness/readiness probe and migration-head discovery.
The image's observed local ID/manifest is
`sha256:70e4bba91455e141e8591445ca2eb07d635e97a17b1eacac5239f3ab110dab06`.
This is a local candidate, not a pushed/deployed image. Its source revision label identifies the
base commit used for the build; final CI must rebuild from the committed Dockerfile and bind
its own exact source revision/digest.

The actual APT version is 2.6.2; libssl3/openssl are 3.0.22-1~deb12u2. These match available
[Debian APT fixes](https://security-tracker.debian.org/tracker/CVE-2026-109518) and
[Debian OpenSSL fixes](https://security-tracker.debian.org/tracker/CVE-2026-84782).
The new SBOM contains no wheel, jaraco.context, setuptools, Torch, transformers or pytest.
The scanner previously found vulnerable Python vendor copies inside global setuptools;
changing top-level venv dependencies would not have removed those copies.

**The security gate is still failing:** Docker Scout 1.28.0 reports 16 HIGH, zero CRITICAL,
across six source packages, down from 20 HIGH across ten. Four findings disappeared after
patching/removal; the remaining findings were not suppressed. Runtime tests passing does not
approve this image for deployment. See the individual triage below. C2 remains open.

Raw local reports are `.artifacts/security/runtime-platform/cves-updated.sarif.json`,
`sbom-updated.spdx.json`, `native-inventory.json` and `image-updated-id.txt`.
The tracked [summary and inventory](../evidence/security/runtime-20261116/README.md) bind
those exact report hashes. Hosted CI must publish fresh SBOM/scan artifacts for its own image;
this local scan cannot stand in for that evidence.

## Residual findings

Owner for every item: repository maintainer. Review due **2026-11-23**, and immediately on a
new Debian fix, source-record correction, changed image or new input/native-library path.
All rows below remain unresolved deployment blockers; no waiver or scanner ignore list is
introduced. The observations narrow investigation and are not proof of universal unreachability.

| CVE | Observed component and prerequisite | Current evidence / next verification |
| --- | --- | --- |
| [2026-53613](https://security-tracker.debian.org/tracker/CVE-2026-53613) | util-linux 2.38.1; user-authorized mount target path race | No SUID/SGID executable and `/etc/fstab` has only an unconfigured comment. Verify actual hosted capabilities, mount restrictions and writable path ancestors. |
| [2026-78410](https://security-tracker.debian.org/tracker/CVE-2026-78410) | util-linux; restricted bind-mount source race with relevant mount options | Same observed mount controls; verify platform controls separately. Non-root alone is insufficient. |
| [2026-53615](https://security-tracker.debian.org/tracker/CVE-2026-53615) | libblkid disk partition parsing, distinct from mount races | No supported API for uploading/probing disk images. Verify native callers/device access in final deployment; do not infer safety from mount observations. |
| [2026-84243](https://security-tracker.debian.org/tracker/CVE-2026-84243) | glibc 2.36; attacker-controlled locale/LANGUAGE and crafted gettext catalog | Observed LANG=C.UTF-8 and unset LANGUAGE/LC_ALL/LC_MESSAGES. Verify environment/catalog trust boundary and any gettext consumers. |
| [2026-112314](https://security-tracker.debian.org/tracker/CVE-2026-112314) | krb5 1.20.1; GSS-RPC client retry/auth path | No libgssrpc, kadmind or krb5kdc path in inventoried system library/bin directories. Audit linked/bundled client copies and auth paths; PostgreSQL use alone proves neither reachability nor absence. |
| [2026-112320](https://security-tracker.debian.org/tracker/CVE-2026-112320) | krb5; GSS-RPC service/context path | Same inventory; verify exact affected binary/library and final service set. |
| [2026-112321](https://security-tracker.debian.org/tracker/CVE-2026-112321) | krb5; RPC decoded-argument path | Same inventory; retain pending binary/range check. |
| [2026-112322](https://security-tracker.debian.org/tracker/CVE-2026-112322) | krb5; kadmind/RPC path | No inventoried server; retain pending binary/range check. |
| [2026-112323](https://security-tracker.debian.org/tracker/CVE-2026-112323) | krb5; RPC service path | No inventoried server; retain pending binary/range check. |
| [2026-119079](https://security-tracker.debian.org/tracker/CVE-2026-119079) | krb5; KDC ASN.1 request decoding | No inventoried KDC; distinguish client libraries from server parser and verify bundled copies. |
| [2026-82560](https://security-tracker.debian.org/tracker/CVE-2026-82560) | perl-base 5.36 source-package match; issue is Pod::Text | No `Pod/Text.pm` found under `/usr`; verify source-to-binary overmatch and final image inventory before disposition. |
| [2026-76844](https://security-tracker.debian.org/tracker/CVE-2026-76844) | scanner maps zlib 1.2.13, while authoritative CVE names webpack-dev-middleware | Confirmed source identity inconsistency: [CVE record](https://raw.githubusercontent.com/CVEProject/cvelistV5/main/cves/2026/76xxx/CVE-2026-76844.json) names the npm package; linked [zlib commit](https://github.com/madler/zlib/commit/df84af25dc1942490e1d1c899a07619152a46148) addresses 85091. Keep distinct and await corrected mapping; do not hide 85091. |
| [2026-85091](https://security-tracker.debian.org/tracker/CVE-2026-85091) | zlib 1.2.13; failed gz* write, gzclearerr and later write | Audit native gz* writers/error recovery. HTTP decompression or generic compression alone does not establish this path. No Bookworm fix is listed in the reviewed tracker. |
| [2026-119373](https://security-tracker.debian.org/tracker/CVE-2026-119373) | SQLite 3.40.1; FTS5 detail=none, negative rowids and prefix MATCH | The new `rag_release` SQLite builder uses default detail=full and tokenized terms. The active API still uses the mutable legacy HF database, whose schema is unverified. Inspect legacy schema or finish D4 before a serving disposition. |
| [2026-119374](https://security-tracker.debian.org/tracker/CVE-2026-119374) | SQLite; FTS5 secure-delete/corrupt footer | [Upstream introduced secure-delete in 3.42.0](https://sqlite.org/releaselog/3_42_0.html); exact Debian 3.40.1 backport/range must be checked. Do not assume either tracker or upstream-only range settles it. |
| [2026-119379](https://security-tracker.debian.org/tracker/CVE-2026-119379) | SQLite session changeset-apply extension | Inspect actual compile options and native call graph; no application changeset API has been identified. Read-only mode alone does not settle all SQLite findings. |

Review cycle 1 found four actionable classes: missing available OS patches, unremoved vendored
Python tooling, an unjustified future-reader assumption for current legacy serving, and ambiguous
source/range mappings. The first two are fixed and tested; legacy-serving/range/native-path
investigations remain open. Cross-model review was skipped in this autonomous continuation;
no external model CLI was invoked. Cycle 2 additionally caught mutable-tag reuse in the
acceptance fixture and ambiguous wording about the legacy SQLite schema; both were corrected.
Cycle 3 identified the POSIX-only environment-assignment example; its shell requirement and
PowerShell equivalent are now explicit. The bounded three-cycle review is complete for this slice.
