# ADR-006: refresh the native runtime on pinned Debian Trixie

Status: isolated image and native compatibility verified; security acceptance failed.

The Bookworm candidate built from f1753b6 passed local integrity checks, but its fresh Scout
gate contains 20 HIGH findings. Debian publishes Trixie fixes for several affected source
packages while Bookworm remains affected, including
[util-linux](https://security-tracker.debian.org/tracker/CVE-2026-53613),
[PAM](https://security-tracker.debian.org/tracker/CVE-2025-6020) and
[zlib](https://security-tracker.debian.org/tracker/CVE-2026-85091).
Some other findings remain unfixed in Trixie; changing the base does not establish zero CVEs.

Use the official Python 3.11.18 slim-Trixie index digest
`sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535`.
The registry's amd64 manifest identifies docker-library/python source
83054588043b3a7ac1ce8324c9242164b632beb9 and a 2026-11-05 build. APT policy preflight against
signed Debian HTTPS metadata shows newer packages than that digest. The common base therefore
pins six selected binary upgrades: libc-bin/libc6 2.41-12+deb13u5,
libssl3t64/openssl/openssl-provider-legacy 3.5.9-1~deb13u1,
and zlib1g 1:1.3.dfsg+really1.3.1-1+deb13u1.

Both dependency and runtime stages inherit this same base. Python remains 3.11.18, uv and the
Python dependency lock remain pinned, and runtime UID/privilege stripping stay unchanged.
APT runs before removing SUID/SGID bits and global installer/vendor copies. Versions unavailable
on live mirrors cause a build failure; this change does not make Debian mirror retention
equivalent to a permanent snapshot or imply bit-for-bit rebuilds indefinitely.

Validation must explicitly include tests/operational/test_native_stack.py because default
pytest discovery excludes operational tests. Preserve the existing four image checks, then
check Debian 13, Python version, in-memory FTS5 ranking and certificate/hostname verification.
Also require the real pinned 325 MB SQLite artifact to verify/search/hydrate read-only in the
new image, plus native PostgreSQL migration paths and an actual TLS metadata request.
The [SQLite compatibility guarantee](https://sqlite.org/formatchng.html) motivates the test;
it does not replace artifact/FTS behavior checks.

The actual candidate from df726bc is
`sha256:fecf372685104095228977fdc841e013fa3c4b250f1b48cadf4e1037cc0f66ea`.
Five image/native checks pass, with 69 packaged source/lock files matching the committed archive.
The packaged lock SHA is f4fc4216de22efb73bf05e1c6e611cde7b5e33aa45c24e8e8f8b356dc42e36f2.
Fresh and legacy PostgreSQL migration cases pass on an isolated internal Docker network,
including repeat upgrade/schema checks and asyncpg SELECT 1. This is not a Neon migration.
An actual verified TLS CPU metadata request confirms the current encoder Space identity;
it adds no GPU calls or numerical encoder acceptance.

The private SQLite artifact retains its original c5b78a2 checksum. Both SQLite 3.40.1 and
3.46.1 verify 51,634 chunks/9,322 documents and return identical ordered IDs on four fixed
queries, followed by strict JSON hydration/content verification. Windows bind I/O and direct
uncompressed Docker copy first exceeded their guards; bounded gzip transfer to an owned Linux
volume resolved the transport issue. A probe-only JSON/tuple validation error was corrected at
the same strict JSON boundary used by production. Neither observation was hidden by weakening
the model or increasing query guards. These four cases do not establish full retrieval quality
or cold-start latency. The compressed private corpus is excluded from tracked evidence.

Fresh Scout 1.28.0 reports four HIGH findings, all mapped to OpenSSL, and zero CRITICAL
within the requested severity filter; CVE command exit is 2. The SBOM command wrote its file
but exceeded its 300-second guard; that phase has no successful exit receipt. The separately
continued CVE phase used the cached 197-package index. This improves the previous 20-HIGH
candidate while leaving security acceptance failed. Exact raw receipts, hashes, probe source
and limitations are in [native validation](../../evidence/validation/native-base-20261124/report.json)
and [security summary](../../evidence/security/trixie-20261124/summary.json).

The existing Bookworm image/receipts remain historical comparison evidence. There is no
production promotion, scanner ignore list, VEX waiver or lowered severity threshold. Fresh
SBOM/CVE results govern the next security assessment, and the D4/API/evaluation/deployment
gates remain separate.
