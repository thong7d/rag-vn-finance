"""Evaluation publication is complete, content-free and refuses provider reruns."""
import json
import asyncio

import pytest

from rag_release.eval_artifact import evaluate_to_directory
from rag_release.manifest import file_sha256
from rag_release.manifest import canonical_hash
from tests.integration.test_retrieval_eval_runner import case, inline
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_retriever import resource_source as resource_source


async def test_publishes_checksummed_report_and_refuses_existing_output_before_provider(adapter, tmp_path):
    output = tmp_path / 'evaluation'
    report = await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                         max_cases=1, output=output)
    assert json.loads((output / 'report.json').read_bytes()) == report
    receipt = json.loads((output / 'receipt.json').read_bytes())
    assert receipt['report_sha256'] == file_sha256(output / 'report.json')
    assert receipt['release_id'] == report['release_id']
    assert receipt['input_sha256'] == report['input_sha256']
    assert receipt['case_count'] == 1
    original = (output / 'report.json').read_bytes()
    calls = len(adapter.calls)
    with pytest.raises(ValueError, match='already exists'):
        await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                     max_cases=1, output=output)
    assert len(adapter.calls) == calls
    assert (output / 'report.json').read_bytes() == original


async def test_publication_failure_leaves_no_partial_directory(adapter, tmp_path, monkeypatch):
    import rag_release.eval_artifact as artifact

    def fail(*args):
        raise OSError('simulated publish failure')

    monkeypatch.setattr(artifact, 'publish_directory', fail)
    output = tmp_path / 'evaluation'
    existing = set(tmp_path.iterdir())
    with pytest.raises(OSError):
        await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                     max_cases=1, output=output)
    assert not output.exists()
    assert set(tmp_path.iterdir()) == existing


async def test_failed_evaluation_is_published_as_incomplete_not_success(adapter, tmp_path, monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError('private-question-and-key')

    monkeypatch.setattr(type(adapter.value), 'retrieve', fail)
    output = tmp_path / 'evaluation'
    report = await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                         max_cases=1, output=output)
    assert not report['complete'] and report['metrics'] is None
    assert 'private-question-and-key' not in (output / 'report.json').read_text()
    receipt = json.loads((output / 'receipt.json').read_bytes())
    assert receipt['evaluation_errors'] == 1 and not receipt['gate_eligible']


async def test_cancelled_evaluation_removes_only_its_staging(adapter, tmp_path, monkeypatch):
    async def cancel(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(type(adapter.value), 'retrieve', cancel)
    existing = set(tmp_path.iterdir())
    output = tmp_path / 'evaluation'
    with pytest.raises(asyncio.CancelledError):
        await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                     max_cases=1, output=output)
    assert not output.exists()
    assert set(tmp_path.iterdir()) == existing


@pytest.mark.parametrize('different', [False, True])
async def test_concurrent_publishers_reuse_identical_or_refuse_different_artifact(
        adapter, tmp_path, monkeypatch, different):
    original = type(adapter.value).retrieve
    both_started, release = asyncio.Event(), asyncio.Event()
    starts = 0

    async def barrier(*args, **kwargs):
        nonlocal starts
        starts += 1
        if starts == 2:
            both_started.set()
        await release.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(type(adapter.value), 'retrieve', barrier)
    output = tmp_path / 'evaluation'
    other = {**case(), 'qa_id': canonical_hash('other')} if different else case()
    tasks = [asyncio.create_task(evaluate_to_directory(
        adapter.value, [row], run_sync=inline, max_cases=1, output=output)) for row in [case(), other]]
    try:
        await asyncio.wait_for(both_started.wait(), timeout=5)
    finally:
        release.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    successes = [result for result in results if isinstance(result, dict)]
    assert len(successes) == (1 if different else 2)
    if different:
        assert sum(isinstance(result, ValueError) for result in results) == 1
    assert json.loads((output / 'report.json').read_bytes()) == successes[0]
    assert not list(tmp_path.glob('.retrieval-eval-*'))
