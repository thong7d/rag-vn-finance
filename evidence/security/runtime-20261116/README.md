# Local runtime security evidence, 2026-11-16

`summary.json` records the exact observed image ID, scanner version, report hashes and remaining
CVE IDs. `native-inventory.json` is the safe, credential-free inventory from that image in a
network-isolated container, including actual linked SQLite/OpenSSL versions, compile options,
locale values, native library mappings and relevant filesystem observations.

The full SBOM and SARIF remain local ignored artifacts, named in `docs/runtime-image.md`.
Their SHA256 hashes in the summary permit comparison with exported reports. No deployment
approval is implied: the scan exits nonzero with 16 HIGH findings and all residual dispositions
remain pending. No ignore list or weakened threshold is introduced. A committed-source image
and hosted CI/security artifacts are still required by C1–C4.
