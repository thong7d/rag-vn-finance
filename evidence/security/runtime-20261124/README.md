# Fresh candidate security gate: failed

Source commit: f1753b61085eeca99b270aea9a093608078f2c01.
Image: sha256:1ab3ba1018abfdf8dd77a786f5ca4fa6e9fa0c753cf76af1f2ee87a5c7029aba.

Docker Scout 1.28.0 generated the SBOM successfully and returned exit 2 for the critical/high
CVE gate. Twenty HIGH findings and zero CRITICAL findings remain across seven reported source
packages. No base-image exclusions, suppression filters or risk waiver were applied.

The compressed SARIF/SPDX files preserve raw scanner output. summary.json records raw/compressed
hashes, package/version/CVE identities and the scanner-reported fixed-version fields. Those fix
fields are scanner observations, not verified vendor remediation. The original scan helper and
stderr are retained for reproduction. Known credentials were checked before archiving.

The previous 2026-11-16 report is historical. Its triage deadline of 2026-11-23 is overdue;
this new observation does not silently extend it. Further vendor-based triage/remediation is
required. Passing local image/source integrity checks does not override this failed gate.
