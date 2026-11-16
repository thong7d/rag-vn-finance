"""Bounded, cancellable retrieval of immutable Hub artifacts into deployment-owned cache.

Existing cache bytes are always reverified by VerifiedSparseArtifact before serving.
The optional HTTP transport is owned and closed here, including cache-hit/error paths.
"""
import hashlib
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_url

from rag_release.io import publish_directory
from rag_release.manifest import HubArtifact


def _trusted_url(value) -> httpx.URL:
    url = httpx.URL(value)
    host = url.host
    allowed = (host == "huggingface.co" or host.endswith(".hf.co")
               or host in {"cdn-lfs.huggingface.co", "cdn-lfs-us-1.huggingface.co",
                           "cdn-lfs-eu-1.huggingface.co"})
    if (url.scheme != "https" or not allowed or url.port not in {None, 443}
            or url.username or url.password or url.fragment):
        raise ValueError("Artifact redirect is outside the trusted HTTPS Hub/CDN boundary")
    return url


@asynccontextmanager
async def hub_response(transport, url, token):
    """Use the public transport interface, avoiding URL-bearing Client INFO logs.

    https://www.python-httpx.org/advanced/transports/
    Requests carry explicit public timeout extensions and have no automatic retries.
    """
    url = _trusted_url(url)
    for attempt in range(6):
        headers = {"Accept-Encoding": "identity", "User-Agent": "finance-news-runtime/0.2"}
        if token and url.host == "huggingface.co":
            headers["Authorization"] = "Bearer " + token
        request = httpx.Request(
            "GET", url, headers=headers,
            extensions={"timeout": {"connect": 3.0, "read": 10.0, "write": 10.0, "pool": 3.0}},
        )
        response = await transport.handle_async_request(request)
        try:
            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location or len(location) > 16384 or attempt == 5:
                    raise ValueError("Artifact redirect did not make bounded progress")
                url = _trusted_url(url.join(location))
                continue
            if (response.status_code != 200
                    or response.headers.get("content-encoding", "identity").lower() != "identity"):
                raise ValueError("Artifact HTTP status or encoding is invalid")
            yield response
            return
        finally:
            await response.aclose()


async def fetch_sqlite(spec: HubArtifact, *, cache: Path, token: str | None,
                       transport: httpx.AsyncBaseTransport | None = None) -> Path:
    """Publish only a complete size/hash-matching download; never replace cache bytes."""
    cache = Path(cache).absolute()
    if cache.is_symlink():
        raise ValueError("Artifact cache must be deployment-owned")
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / spec.sha256
    target = destination / "index.sqlite"
    active = transport or httpx.AsyncHTTPTransport(
        retries=0, limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
    )
    async with active:
        if destination.exists() or destination.is_symlink():
            if (destination.is_symlink() or not destination.is_dir()
                    or {item.name for item in destination.iterdir()} != {"index.sqlite"}
                    or target.is_symlink() or not target.is_file()
                    or target.stat().st_size != spec.size_bytes):
                raise ValueError("Artifact cache entry is incomplete or has changed")
            # Hash/schema/provenance verification runs in the tracked startup worker.
            return target
        url = hf_hub_url(
            spec.repo_id, spec.filename, repo_type="dataset", revision=spec.revision,
        )
        with tempfile.TemporaryDirectory(prefix=".download-", dir=cache) as temporary:
            staging = Path(temporary)
            path = staging / "index.sqlite"
            size, digest = 0, hashlib.sha256()
            async with hub_response(active, url, token) as response:
                length = response.headers.get("content-length")
                if length is not None and length != str(spec.size_bytes):
                    raise ValueError("Artifact response size differs from the manifest")
                with path.open("xb") as stream:
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        size += len(chunk)
                        if size > spec.size_bytes:
                            raise ValueError("Artifact exceeds the manifest size")
                        digest.update(chunk)
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
            if size != spec.size_bytes or digest.hexdigest() != spec.sha256:
                raise ValueError("Artifact download is incomplete or has a different checksum")
            os.chmod(path, 0o444)
            publish_directory(staging, destination)
    return target
