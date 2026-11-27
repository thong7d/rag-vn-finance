"""Publish retrieval evaluation and its checksum as one immutable local directory."""
import os
import hashlib
import json
from pathlib import Path
import tempfile

from rag_release.eval_runner import evaluate_retrieval
from rag_release.io import publish_directory
from rag_release.manifest import canonical_bytes, file_sha256
from rag_release.manifest import Sha256
from pydantic import TypeAdapter

MAX_REPORT_BYTES = 64 * 1024 * 1024
MAX_RECEIPT_BYTES = 8192


def read_evaluation_artifact(directory, *, report_sha256, release_id, input_sha256,
                             implementation_sha256):
    """Read a bounded snapshot pinned by an independently trusted report digest.

    The adjacent receipt alone is not an authenticity source. Caller owns the namespace
    and must retain the expected digest outside this artifact directory.
    """
    pins = [report_sha256, release_id, input_sha256, implementation_sha256]
    for pin in pins:
        TypeAdapter(Sha256).validate_python(pin)
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Invalid evaluation artifact directory')

    def read(name, limit):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Invalid evaluation artifact file')
        with path.open('rb') as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError('Evaluation artifact exceeds read bounds')
        return raw

    raw = read('report.json', MAX_REPORT_BYTES)
    if hashlib.sha256(raw).hexdigest() != report_sha256:
        raise ValueError('Evaluation report digest mismatch')
    try:
        report = json.loads(raw)
        receipt_raw = read('receipt.json', MAX_RECEIPT_BYTES)
        receipt = json.loads(receipt_raw)
        if canonical_bytes(report) != raw or canonical_bytes(receipt) != receipt_raw:
            raise ValueError('Evaluation artifact is not canonical')
        if (report['release_id'] != release_id or report['input_sha256'] != input_sha256
                or report['implementation_sha256'] != implementation_sha256):
            raise ValueError('Evaluation run binding mismatch')
        TypeAdapter(Sha256).validate_python(receipt['publication_implementation_sha256'])
        expected = {
            'schema_version': 1, 'operation': 'retrieval-evaluation-publication',
            'report_sha256': report_sha256,
            'publication_implementation_sha256': receipt['publication_implementation_sha256'],
            'release_id': release_id, 'input_sha256': input_sha256,
            'case_count': len(report['cases']), 'complete': report['complete'],
            'gate_eligible': report['gate_eligible'],
            'evaluation_errors': sum(row['status'] == 'evaluation_error' for row in report['cases']),
            'degraded_cases': sum(row['status'] == 'degraded' for row in report['cases']),
        }
        if canonical_bytes(receipt) != canonical_bytes(expected):
            raise ValueError('Evaluation receipt mismatch')
        return report
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeError):
        raise ValueError('Invalid evaluation artifact structure') from None


def _fresh_output(output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Evaluation output already exists; choose a new directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _publish_report(report, output, staging):
    # Hold a private sibling directory for this run; publish only after all files fsync.
    # A concurrent writer is resolved by publish_directory's immutable comparison.
    report_bytes = canonical_bytes(report)
    if len(report_bytes) > MAX_REPORT_BYTES:
        raise ValueError('Evaluation artifact exceeds read bounds')
    with (staging / 'report.json').open('wb') as stream:
        stream.write(report_bytes)
        stream.flush()
        os.fsync(stream.fileno())
    receipt = {
        'schema_version': 1, 'operation': 'retrieval-evaluation-publication',
        'report_sha256': file_sha256(staging / 'report.json'),
        'publication_implementation_sha256': file_sha256(__file__),
        'release_id': report['release_id'], 'input_sha256': report['input_sha256'],
        'case_count': len(report['cases']), 'complete': report['complete'],
        'gate_eligible': report['gate_eligible'],
        'evaluation_errors': sum(row['status'] == 'evaluation_error' for row in report['cases']),
        'degraded_cases': sum(row['status'] == 'degraded' for row in report['cases']),
    }
    with (staging / 'receipt.json').open('wb') as stream:
        stream.write(canonical_bytes(receipt))
        stream.flush()
        os.fsync(stream.fileno())
    publish_directory(staging, output)
    return report


async def evaluate_to_directory(retriever, cases, *, run_sync, max_cases, output):
    """Refuse existing output before retrieval; this is publication, not resumable execution."""
    output = _fresh_output(output)
    with tempfile.TemporaryDirectory(prefix='.retrieval-eval-', dir=output.parent) as temporary:
        report = await evaluate_retrieval(retriever, cases, run_sync=run_sync, max_cases=max_cases)
        return _publish_report(report, output, Path(temporary))


async def resume_to_directory(retriever, cases, *, run_sync, checkpoint, max_attempts,
                              deadline_seconds, output):
    """Publish checkpoint results; retrying publication never resets retrieval reservations."""
    from rag_release.eval_resume import resume_retrieval

    output = Path(output).absolute()
    checkpoint = Path(checkpoint).absolute()
    target, state = output.resolve(), checkpoint.resolve()
    lock = checkpoint.with_name(checkpoint.name + '.lock').resolve()
    if (target == state or target in state.parents or state in target.parents
            or target == lock or lock in target.parents or target in lock.parents):
        raise ValueError('Evaluation checkpoint and output overlap')
    output = _fresh_output(output)
    with tempfile.TemporaryDirectory(prefix='.retrieval-eval-', dir=output.parent) as temporary:
        report = await resume_retrieval(retriever, cases, run_sync=run_sync, checkpoint=checkpoint,
                                        max_attempts=max_attempts, deadline_seconds=deadline_seconds)
        return _publish_report(report, output, Path(temporary))
