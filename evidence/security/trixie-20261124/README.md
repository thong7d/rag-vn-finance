Docker Scout 1.28.0 reports four HIGH OpenSSL findings and no CRITICAL in the requested filter
for image sha256:fecf372685104095228977fdc841e013fa3c4b250f1b48cadf4e1037cc0f66ea.
The CVE command exits 2. The preceding SBOM command writes its output but exceeds its
300-second guard; output existence is not recorded as command success. The CVE continuation
uses Scout's cached 197-package index. No findings are suppressed and security acceptance fails.

`summary.json` records finding IDs, source package, scanner-reported fix status and hashes of
all compressed/raw receipt bytes. Scanner mapping and severity do not themselves settle vendor
reachability or justify a waiver. The previous Bookworm scan remains in ../runtime-20261124.
