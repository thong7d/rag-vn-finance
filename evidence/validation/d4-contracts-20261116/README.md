# D4 contract and prompt evidence, 2026-11-16

The complete local backend suite passed 373 tests, with zero failures/errors/skips; Ruff passed.
`junit.xml` is the raw final run; `summary.json` binds it and the tested raw-byte source map.
The configured credential values were checked against the XML before copying, without printing them.
`prompt-equivalence.json` records 36 generation cases compared with the builder at the stated
pre-refactor commit, including Unicode, empty context, byte envelopes and rejection behavior.
Both system instruction strings remain identical. Seven prompt-contract cases additionally
cover wrapper/system fingerprint changes. Fourteen decomposition-manifest cases cover explicit
v2 settings, missing fields, immutable identity and invalid/secret config.

This proves local contracts and preserved prompt behavior. The manifest settings are not yet
wired into a per-request serving runtime. No actual provider, encoder handshake, rebuilt image,
quality gate, hosted CI or deployment acceptance is implied. Prior 352-test evidence remains
unchanged in the adjacent backend-20261116 directory.
