"""Publication retries reuse charged checkpoint results without new retrieval."""
import asyncio
import json

import pytest

from rag_release.eval_artifact import resume_to_directory
from rag_release.manifest import file_sha256
from tests.integration.test_retrieval_eval_runner import case, inline
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_retriever import resource_source as resource_source


async def test_failed_publication_retries_from_checkpoint_without_new_provider_calls(
        adapter, tmp_path, monkeypatch):
    import rag_release.eval_artifact as artifact

    original = artifact.publish_directory
    checkpoint, output = tmp_path / 'checkpoint.json', tmp_path / 'evaluation'

    def fail(*args):
        raise OSError('injected publication failure')

    monkeypatch.setattr(artifact, 'publish_directory', fail)
    with pytest.raises(OSError):
        await resume_to_directory(adapter.value, [case()], run_sync=inline, checkpoint=checkpoint,
                                  max_attempts=1, deadline_seconds=5, output=output)
    assert checkpoint.exists() and not output.exists()
    calls = len(adapter.calls)
    assert calls
    monkeypatch.setattr(artifact, 'publish_directory', original)
    report = await resume_to_directory(adapter.value, [case()], run_sync=inline, checkpoint=checkpoint,
                                       max_attempts=1, deadline_seconds=5, output=output)
    assert len(adapter.calls) == calls and report['attempts_reserved'] == 1
    assert json.loads((output / 'report.json').read_bytes()) == report
    receipt = json.loads((output / 'receipt.json').read_bytes())
    assert receipt['report_sha256'] == file_sha256(output / 'report.json')
    with pytest.raises(ValueError, match='already exists'):
        await resume_to_directory(adapter.value, [case()], run_sync=inline, checkpoint=checkpoint,
                                  max_attempts=1, deadline_seconds=5, output=output)
    assert len(adapter.calls) == calls


@pytest.mark.parametrize('overlap', ['same', 'child', 'lock', 'parent-file', 'parent-lock'])
async def test_checkpoint_output_overlap_is_refused_before_retrieval(adapter, tmp_path, overlap):
    parent = tmp_path / 'not-created'
    output = parent / 'evaluation'
    checkpoint = output if overlap == 'same' else output / 'checkpoint.json'
    if overlap == 'lock':
        checkpoint = parent / 'checkpoint.json'
        output = parent / 'checkpoint.json.lock'
    elif overlap in {'parent-file', 'parent-lock'}:
        checkpoint = parent / 'checkpoint.json'
        containing = checkpoint if overlap == 'parent-file' else parent / 'checkpoint.json.lock'
        output = containing / 'evaluation'
    with pytest.raises(ValueError, match='overlap'):
        await resume_to_directory(adapter.value, [case()], run_sync=inline, checkpoint=checkpoint,
                                  max_attempts=1, deadline_seconds=5, output=output)
    assert not adapter.calls and not output.exists()
    assert not checkpoint.exists()
    assert not parent.exists()


async def test_cancelled_resume_has_no_final_artifact_but_retains_attempt(adapter, tmp_path, monkeypatch):
    async def cancel(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(type(adapter.value), 'retrieve', cancel)
    checkpoint, output = tmp_path / 'checkpoint.json', tmp_path / 'evaluation'
    with pytest.raises(asyncio.CancelledError):
        await resume_to_directory(adapter.value, [case()], run_sync=inline, checkpoint=checkpoint,
                                  max_attempts=1, deadline_seconds=5, output=output)
    state = json.loads(checkpoint.read_bytes())['payload']
    assert len(state['attempts']) == 1 and state['attempts'][0]['report'] is None
    assert not output.exists() and not list(tmp_path.glob('.retrieval-eval-*'))


async def test_staging_allocation_failure_prevents_retrieval(adapter, tmp_path, monkeypatch):
    import rag_release.eval_artifact as artifact

    def fail(*args, **kwargs):
        raise OSError('staging unavailable')

    monkeypatch.setattr(artifact.tempfile, 'TemporaryDirectory', fail)
    checkpoint, output = tmp_path / 'checkpoint.json', tmp_path / 'evaluation'
    with pytest.raises(OSError):
        await resume_to_directory(adapter.value, [case()], run_sync=inline, checkpoint=checkpoint,
                                  max_attempts=1, deadline_seconds=5, output=output)
    assert not adapter.calls and not checkpoint.exists()
