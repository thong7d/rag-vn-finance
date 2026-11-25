"""Trusted external digest and run bindings are required before report reuse."""
import json
import hashlib

import pytest

from rag_release.eval_artifact import evaluate_to_directory, read_evaluation_artifact
from rag_release.manifest import canonical_bytes, file_sha256
from tests.integration.test_retrieval_eval_runner import case, inline
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_release_retriever import resource_source as resource_source


async def artifact(adapter, tmp_path):
    output = tmp_path / 'report'
    report = await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                         max_cases=1, output=output)
    pins = {'report_sha256': file_sha256(output / 'report.json'),
            'release_id': report['release_id'], 'input_sha256': report['input_sha256'],
            'implementation_sha256': report['implementation_sha256']}
    return output, report, pins


async def test_reads_exact_pinned_snapshot_without_retrieval(adapter, tmp_path):
    output, report, pins = await artifact(adapter, tmp_path)
    calls = len(adapter.calls)
    assert read_evaluation_artifact(output, **pins) == report
    assert len(adapter.calls) == calls


@pytest.mark.parametrize('change', ['report', 'receipt', 'release_id', 'input_sha256',
                                  'implementation_sha256', 'rebound-checksum'])
async def test_corruption_or_wrong_run_binding_is_refused(adapter, tmp_path, change):
    output, report, pins = await artifact(adapter, tmp_path)
    if change in {'release_id', 'input_sha256', 'implementation_sha256'}:
        pins[change] = '0' * 64
    elif change == 'receipt':
        receipt = json.loads((output / 'receipt.json').read_bytes())
        receipt['case_count'] += 1
        (output / 'receipt.json').write_bytes(canonical_bytes(receipt))
    else:
        report['gate_eligible'] = False
        (output / 'report.json').write_bytes(canonical_bytes(report))
        if change == 'rebound-checksum':
            receipt = json.loads((output / 'receipt.json').read_bytes())
            receipt['report_sha256'] = file_sha256(output / 'report.json')
            (output / 'receipt.json').write_bytes(canonical_bytes(receipt))
    with pytest.raises(ValueError):
        read_evaluation_artifact(output, **pins)


@pytest.mark.parametrize('limit', ['MAX_REPORT_BYTES', 'MAX_RECEIPT_BYTES'])
async def test_reader_rejects_oversized_snapshot(adapter, tmp_path, monkeypatch, limit):
    import rag_release.eval_artifact as artifact_module

    output, _, pins = await artifact(adapter, tmp_path)
    monkeypatch.setattr(artifact_module, limit, 4)
    with pytest.raises(ValueError, match='read bounds'):
        read_evaluation_artifact(output, **pins)


async def test_writer_never_publishes_report_reader_cannot_accept(adapter, tmp_path, monkeypatch):
    import rag_release.eval_artifact as artifact_module

    monkeypatch.setattr(artifact_module, 'MAX_REPORT_BYTES', 4)
    output = tmp_path / 'oversized'
    with pytest.raises(ValueError, match='read bounds'):
        await evaluate_to_directory(adapter.value, [case()], run_sync=inline,
                                     max_cases=1, output=output)
    assert not output.exists()
    assert not list(tmp_path.glob('.retrieval-eval-*'))


@pytest.mark.parametrize('name', ['report.json', 'receipt.json'])
async def test_noncanonical_json_is_refused_even_when_digest_matches(adapter, tmp_path, name):
    output, _, pins = await artifact(adapter, tmp_path)
    path = output / name
    raw = path.read_bytes() + b'\n'
    path.write_bytes(raw)
    if name == 'report.json':
        pins['report_sha256'] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match='canonical'):
        read_evaluation_artifact(output, **pins)


@pytest.mark.parametrize('status', ['degraded', 'evaluation_error'])
async def test_incomplete_or_degraded_report_is_read_without_upgrading_status(
        adapter, tmp_path, monkeypatch, status):
    if status == 'degraded':
        adapter.client.fail = True
    else:
        async def fail(*args, **kwargs):
            raise RuntimeError('private')
        monkeypatch.setattr(type(adapter.value), 'retrieve', fail)
    output, report, pins = await artifact(adapter, tmp_path)
    assert read_evaluation_artifact(output, **pins) == report
    assert not report['gate_eligible']
    receipt = json.loads((output / 'receipt.json').read_bytes())
    field = 'degraded_cases' if status == 'degraded' else 'evaluation_errors'
    assert receipt[field] == 1
    receipt[field] = 0
    (output / 'receipt.json').write_bytes(canonical_bytes(receipt))
    with pytest.raises(ValueError, match='receipt mismatch'):
        read_evaluation_artifact(output, **pins)


@pytest.mark.parametrize('mutation', ['missing-file', 'extra-field', 'invalid-publisher'])
async def test_malformed_receipt_or_missing_file_is_refused(adapter, tmp_path, mutation):
    output, _, pins = await artifact(adapter, tmp_path)
    if mutation == 'missing-file':
        (output / 'receipt.json').unlink()
    else:
        receipt = json.loads((output / 'receipt.json').read_bytes())
        if mutation == 'extra-field':
            receipt['untrusted'] = 'extra'
        else:
            receipt['publication_implementation_sha256'] = 'not-a-hash'
        (output / 'receipt.json').write_bytes(canonical_bytes(receipt))
    with pytest.raises(ValueError):
        read_evaluation_artifact(output, **pins)
