"""Evaluation calls the serving adapter and refuses incomplete quality claims."""
import asyncio
import json

import pytest

from rag_release.eval_runner import evaluate_retrieval
from rag_release.manifest import canonical_hash
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_retriever import resource_source as resource_source


async def inline(function, *args):
    return function(*args)


def case():
    return {'qa_id': canonical_hash('case'), 'question': 'HPG', 'qrels': {'doc-a': 1}}


async def test_runner_matches_direct_serving_order_and_keeps_report_content_free(adapter):
    direct = await adapter.value.retrieve('HPG', ['HPG'], run_sync=inline)
    report = await evaluate_retrieval(adapter.value, [case()], run_sync=inline, max_cases=1)
    assert report['release_id'] == adapter.manifest.release_id
    assert report['variant'] == 'single_query'
    assert report['cases'][0]['chunk_ids'] == [s.chunk_id for s in direct.sources]
    assert report['cases'][0]['doc_ids'] == [s.doc_id for s in direct.sources]
    assert report['cases'][0]['status'] == 'ok'
    assert report['complete'] and report['gate_eligible']
    assert report['metrics'] is not None
    serialized = json.dumps(report)
    assert 'question' not in serialized and 'text' not in serialized


async def test_degradation_remains_visible_and_is_not_gate_eligible(adapter):
    adapter.client.fail = True
    report = await evaluate_retrieval(adapter.value, [case()], run_sync=inline, max_cases=1)
    assert report['cases'][0]['status'] == 'degraded'
    assert report['cases'][0]['degraded']
    assert report['complete'] and not report['gate_eligible']


async def test_error_is_explicit_redacted_and_prevents_partial_mean(adapter, monkeypatch):
    retrieve = type(adapter.value).retrieve

    async def fail(*args, **kwargs):
        if args[1] == 'HPG':
            return await retrieve(*args, **kwargs)
        raise RuntimeError('private credential and question')

    monkeypatch.setattr(type(adapter.value), 'retrieve', fail)
    rows = [case(), {**case(), 'qa_id': canonical_hash('second'), 'question': 'VNM'}]
    report = await evaluate_retrieval(adapter.value, rows, run_sync=inline, max_cases=2)
    assert report['cases'][0]['status'] == 'ok'
    assert report['cases'][1]['status'] == 'evaluation_error'
    assert report['cases'][1]['error_code'] == 'RETRIEVAL_FAILED'
    assert report['metrics'] is None
    assert not report['complete'] and not report['gate_eligible']
    assert 'private credential' not in json.dumps(report)


async def test_cancellation_propagates(adapter, monkeypatch):
    async def cancel(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(type(adapter.value), 'retrieve', cancel)
    with pytest.raises(asyncio.CancelledError):
        await evaluate_retrieval(adapter.value, [case()], run_sync=inline, max_cases=1)


async def test_wrong_source_release_is_an_explicit_evaluation_error(adapter, monkeypatch):
    from rag_release.serving_retrieval import RetrievalResult

    result = await adapter.value.retrieve('HPG', ['HPG'], run_sync=inline)
    assert result.sources
    wrong = RetrievalResult(tuple(s.model_copy(update={'release_id': '0' * 64})
                                  for s in result.sources), ())

    async def retrieve(*args, **kwargs):
        return wrong

    monkeypatch.setattr(type(adapter.value), 'retrieve', retrieve)
    report = await evaluate_retrieval(adapter.value, [case()], run_sync=inline, max_cases=1)
    assert report['cases'][0]['status'] == 'evaluation_error'
    assert report['metrics'] is None and not report['gate_eligible']


@pytest.mark.parametrize('rows,budget', [([], 1), ([case(), case()], 2), ([case()], 0),
                                      ([case(), {**case(), 'qa_id': canonical_hash('second')}], 1),
                                      ([{**case(), 'qrels': {}}], 1),
                                      ([case(), {**case(), 'qa_id': canonical_hash('bad'), 'qrels': {}}], 2)])
async def test_invalid_input_or_budget_is_rejected_before_retrieval(adapter, rows, budget):
    with pytest.raises(ValueError):
        await evaluate_retrieval(adapter.value, rows, run_sync=inline, max_cases=budget)
    assert not adapter.calls
