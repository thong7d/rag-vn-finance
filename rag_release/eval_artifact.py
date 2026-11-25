"""Publish retrieval evaluation and its checksum as one immutable local directory."""
import os
from pathlib import Path
import tempfile

from rag_release.eval_runner import evaluate_retrieval
from rag_release.io import publish_directory
from rag_release.manifest import canonical_bytes, file_sha256


async def evaluate_to_directory(retriever, cases, *, run_sync, max_cases, output):
    """Refuse existing output before retrieval; this is publication, not resumable execution."""
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Evaluation output already exists; choose a new directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Hold a private sibling directory for this run; publish only after all files fsync.
    # A concurrent writer is resolved by publish_directory's immutable comparison.
    with tempfile.TemporaryDirectory(prefix='.retrieval-eval-', dir=output.parent) as temporary:
        staging = Path(temporary)
        report = await evaluate_retrieval(retriever, cases, run_sync=run_sync, max_cases=max_cases)
        with (staging / 'report.json').open('wb') as stream:
            stream.write(canonical_bytes(report))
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
