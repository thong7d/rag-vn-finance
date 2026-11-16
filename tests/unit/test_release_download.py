"""Cancellable pinned downloads must not leak credentials or publish partial data."""
import asyncio
import hashlib

import httpx
import pytest

from rag_release.manifest import HubArtifact
from services.release_download import fetch_sqlite


def artifact(data):
    return HubArtifact(repo_id="fixture/private",revision="1"*40,filename="sqlite/index.sqlite",
                       sha256=hashlib.sha256(data).hexdigest(),size_bytes=len(data))


class Stream(httpx.AsyncByteStream):
    def __init__(self,chunks,gate=None):
        self.chunks=chunks
        self.gate=gate
        self.entered=asyncio.Event()
        self.closed=False
    async def __aiter__(self):
        self.entered.set()
        for chunk in self.chunks:
            yield chunk
            if self.gate is not None:
                await self.gate.wait()
    async def aclose(self):
        self.closed=True


async def test_pinned_download_follows_cdn_without_forwarding_token(tmp_path,caplog):
    data=b"immutable sqlite bytes"
    seen=[]
    async def respond(request):
        seen.append(request)
        if request.url.host=="huggingface.co":
            return httpx.Response(302,headers={"location":"https://us.aws.cdn.hf.co/object?secret=signed-value"})
        return httpx.Response(200,headers={"content-length":str(len(data))},content=data)
    caplog.set_level("INFO",logger="httpx")
    result=await fetch_sqlite(artifact(data),cache=tmp_path,token="fixture-private-token",
                              transport=httpx.MockTransport(respond))
    assert result.read_bytes()==data
    assert "/resolve/"+"1"*40+"/sqlite/index.sqlite" in str(seen[0].url)
    assert seen[0].headers["authorization"]=="Bearer fixture-private-token"
    assert "authorization" not in seen[1].headers
    assert "signed-value" not in caplog.text and "fixture-private-token" not in caplog.text
    assert not list(tmp_path.glob(".download-*"))


@pytest.mark.parametrize("location",[
    "http://us.aws.cdn.hf.co/object","https://attacker.invalid/object",
    "https://huggingface.co:8443/object","https://user:password@huggingface.co/object",
    "https://127.0.0.1/object",
])
async def test_untrusted_redirect_is_refused_before_contact(tmp_path,location):
    seen=[]
    async def respond(request):
        seen.append(request)
        return httpx.Response(302,headers={"location":location})
    with pytest.raises(ValueError):
        await fetch_sqlite(artifact(b"ok"),cache=tmp_path,token="private",
                           transport=httpx.MockTransport(respond))
    assert len(seen)==1 and not list(tmp_path.glob(".download-*"))


@pytest.mark.parametrize("kind",["truncated","oversized","wrong_hash","wrong_length","encoded","status"])
async def test_invalid_data_never_publishes_a_cache_entry(tmp_path,kind):
    expected=b"correct artifact"
    data=expected
    status=200
    headers={}
    if kind=="truncated":
        data=data[:-1]
    if kind=="oversized":
        data+=b"unexpected"
    if kind=="wrong_hash":
        data=b"!"*len(expected)
    if kind=="wrong_length":
        headers["content-length"]="123"
    if kind=="encoded":
        headers["content-encoding"]="gzip"
    if kind=="status":
        status=403
    async def respond(_):
        return httpx.Response(status,headers=headers,stream=httpx.ByteStream(data))
    with pytest.raises(ValueError):
        await fetch_sqlite(artifact(expected),cache=tmp_path,token="private",
                           transport=httpx.MockTransport(respond))
    assert not list(tmp_path.iterdir())


async def test_cancelled_stream_is_closed_and_temporary_files_removed(tmp_path):
    gate=asyncio.Event()
    stream=Stream([b"prefix",b"suffix"],gate)
    async def respond(_):
        return httpx.Response(200,stream=stream)
    task=asyncio.create_task(fetch_sqlite(artifact(b"prefixsuffix"),cache=tmp_path,token="private",
                                        transport=httpx.MockTransport(respond)))
    await asyncio.wait_for(stream.entered.wait(),1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stream.closed and not list(tmp_path.iterdir())


async def test_redirect_loop_is_bounded_and_closes_responses(tmp_path):
    calls=0
    async def respond(_):
        nonlocal calls
        calls+=1
        return httpx.Response(302,headers={"location":"/another"})
    with pytest.raises(ValueError):
        await fetch_sqlite(artifact(b"ok"),cache=tmp_path,token="private",
                           transport=httpx.MockTransport(respond))
    assert calls<=6 and not list(tmp_path.iterdir())


async def test_existing_cache_is_not_overwritten_or_redownloaded(tmp_path):
    spec=artifact(b"immutable")
    directory=tmp_path/spec.sha256
    directory.mkdir()
    target=directory/"index.sqlite"
    target.write_bytes(b"immutable")
    before=target.stat().st_mtime_ns
    async def forbidden(_):
        pytest.fail("A present cache entry must be verified by the sparse resource, not overwritten")
    path=await fetch_sqlite(spec,cache=tmp_path,token="private",transport=httpx.MockTransport(forbidden))
    assert path==target and target.stat().st_mtime_ns==before
