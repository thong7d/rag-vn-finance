# ADR-007: publish one verified release from FastAPI lifespan

Status: implemented and locally tested; live startup and promotion acceptance remain open.

Require paired deployment path/checksum settings to select release serving. The startup factory
reads build-info.json and uv.lock from the code-owned image root, independently of the mounted
deployment bundle. It passes captured, allowlisted settings credentials into the deployment
loader and retains one RuntimeInitializer as the resource owner. The image declaration remains
distinct from signed registry provenance.

Publish the runtime pointer, release ID and readiness only after the owner returns a verified
ReleaseRuntime while startup is still initializing. Configured release failures leave readiness
at 503 and cannot select legacy retrieval. Absence of deployment pins retains legacy serving
during this transition; it does not approve the legacy path as the finished D4 implementation.

Requests capture the published pointer before admission and DB awaits. Shutdown drops readiness,
waits retained request drains, closes the release owner, then disposes DB even on client-close
failure. A synchronous SDK thread cannot be stopped by cancelling its asyncio wrapper.
WorkTracker therefore shields and retains its drain until real workers finish, then propagates
cancellation. A drain cancelled before its first step is replaced; lifespan rechecks the mutable
cleanup set before closing clients. Admission lease release is idempotent and runs in finally.

Independent review reproduced the lost-drain ownership case. Regression checks use both real
blocking threads and ASGI disconnects, including cancellation before the drain starts. Additional
tests cover late startup results, cleanup failure, image/manifest mismatch, paired settings,
ready-state publication and the actual initializer with local external fixtures. They do not
substitute for a new image build, real pinned startup/canaries, hosted graceful shutdown,
full quality evaluation or the currently failing native security gate.
