# Candidate build context allowed a configuration template into the image

Status: the original candidate was rejected. The replacement directory-context image
passed local integrity acceptance; its separate security gate still fails with 20 HIGH findings.

The first archive-input build at source 9f3e10416dee729e833b83a5daca1242c586669b produced local
image sha256:c4fe40a64fd204c35e50459bf516a33f2bd1a2833bffd03493acf33d53ba289b.
Three isolated checks passed; the source-artifact check failed with one forbidden file.
A path-only inspection identified `/app/backend/.env.example`. The raw build receipt, log
and failed acceptance remain in the ignored 20261116 artifact directories. This candidate
was not promoted or deployed, and its passing checks do not cancel the rejection.

The helper sent a prebuilt Git tar archive through Docker's stdin. The archive contained the
committed configuration template as well as `.dockerignore`; the observed image included
the template despite the directory build's intended exclusions. We preserve the rejection
and change how the context reaches Docker, rather than treating a template as an exception.

The replacement builder extracts committed regular files into a new task-owned directory and
passes that directory to Docker. Its Dockerfile path also points into the same extracted source.
This uses the local-directory context/ignore processing described in the
[official Docker build-context documentation](https://docs.docker.com/build/concepts/context/).
The unchanged container acceptance continues to reject every `.env.*` source artifact.
Traversal, Windows drive/backslash paths, links and devices are refused before extraction.
Temporary cleanup is checked against the explicitly named output directory.

Adversarial review found three additional provenance gaps before the replacement was accepted:
a 40-character tree object could pass the ref check; inspection by mutable tag could race
another build; and hashing the builder after execution could describe a later edit. Three
regressions reproduced those failures. The builder now verifies Git object type `commit`,
captures `--iidfile` and inspects its immutable ID, and retains the initial builder source/hash
with an unchanged check before writing a success receipt. All twelve focused cases pass.

The replacement was built from f1753b61085eeca99b270aea9a093608078f2c01 as immutable image
sha256:1ab3ba1018abfdf8dd77a786f5ca4fa6e9fa0c753cf76af1f2ee87a5c7029aba.
All four unchanged isolated-container checks passed, including zero forbidden source artifacts,
read-only image build identity, liveness/readiness behavior and migration discovery. An additional
read-only/network-disabled probe compared all 69 packaged source/lock files with the commit archive.

The first import/artifact probe on this image exceeded its unchanged 30-second guard while Scout
indexing was active. The test-owned container was verified removed before a separate per-module
diagnostic completed: main imported in 11.828s, with diagnostic peak RSS 153,948 KiB. A serial replay
after the scanner finished passed all four checks within the same guards. Resource contention is
suspected; that cause is not established by these observations. Both the timeout and successful
JUnit reports are retained, and this observation is not a serving performance benchmark.

Raw reports, source hashes, build logs and diagnostic limits are recorded under
evidence/validation/directory-context-20261124. The fresh SBOM/CVE report is under
evidence/security/runtime-20261124: 20 HIGH, zero CRITICAL, exit code 2. No findings were suppressed.

These are source/context integrity controls. Registry signing, hosted CI provenance,
security/quality evaluation and image-plus-manifest production rollout remain separate gates.
