"""Single-writer local checkpoints with durable pre-call attempt reservations."""
import asyncio
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import tempfile

from rag_release.eval_runner import (
    evaluate_retrieval, prepare_retrieval_cases, retrieval_implementation_hash, retrieval_report,
)
from rag_release.manifest import canonical_bytes, canonical_hash, file_sha256

MAX_CHECKPOINT_BYTES = 64 * 1024 * 1024


@contextmanager
def _writer_lock(path):
    """Kernel-owned lock; retain the inode so later writers lock the same object."""
    if path.is_symlink():
        raise ValueError('Invalid checkpoint lock')
    with path.open('a+b') as stream:
        try:
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError('Evaluation checkpoint is busy') from None
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _save(path, state):
    raw = canonical_bytes({'payload': state, 'sha256': canonical_hash(state)})
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError('Evaluation checkpoint exceeds size bound')
    handle, temporary = tempfile.mkstemp(prefix='.eval-state-', dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _load(path, binding, prepared):
    if path.is_symlink():
        raise ValueError('Invalid checkpoint file')
    if not path.exists():
        return {'binding': binding, 'attempts': []}
    with path.open('rb') as stream:
        raw = stream.read(MAX_CHECKPOINT_BYTES + 1)
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError('Evaluation checkpoint exceeds size bound')
    try:
        envelope = json.loads(raw)
        state = envelope['payload']
        if (canonical_bytes(envelope) != raw or set(envelope) != {'payload', 'sha256'}
                or canonical_hash(state) != envelope['sha256'] or set(state) != {'binding', 'attempts'}
                or canonical_bytes(state['binding']) != canonical_bytes(binding)
                or not isinstance(state['attempts'], list)
                or len(state['attempts']) > binding['max_attempts']):
            raise ValueError('Evaluation checkpoint binding or checksum mismatch')
        rows = {row['qa_id']: row for row in prepared}
        completed = set()
        for attempt in state['attempts']:
            if (set(attempt) != {'qa_id', 'report'} or attempt['qa_id'] not in rows
                    or attempt['qa_id'] in completed):
                raise ValueError('Invalid evaluation attempt sequence')
            report = attempt['report']
            if report is not None:
                identifier = attempt['qa_id']
                if (report['release_id'] != binding['release_id']
                        or report['input_sha256'] != canonical_hash([rows[identifier]])
                        or report['implementation_sha256'] != binding['implementation_sha256']
                        or len(report['cases']) != 1 or report['cases'][0]['qa_id'] != identifier
                        or report['cases'][0]['status'] not in {'ok', 'degraded', 'evaluation_error'}):
                    raise ValueError('Invalid checkpoint case report')
                completed.add(identifier)
        return state
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeError):
        raise ValueError('Invalid evaluation checkpoint') from None


async def resume_retrieval(retriever, cases, *, run_sync, checkpoint, max_attempts, deadline_seconds):
    """Resume completed cases; interrupted attempts stay charged and errors are not retried.

    Limits count retriever invocations, not provider tokens/attempts/dollars. Deadline is
    cooperative; the caller owns run_sync draining and all provider resources.
    """
    prepared = prepare_retrieval_cases(retriever, cases, max_cases=10000)
    if type(max_attempts) is not int or not len(prepared) <= max_attempts <= 10000:
        raise ValueError('Attempt budget must cover cases and be at most 10000')
    if (isinstance(deadline_seconds, bool) or not isinstance(deadline_seconds, (int, float))
            or not math.isfinite(deadline_seconds) or not 0 < deadline_seconds <= 3600):
        raise ValueError('Deadline must be positive and at most 3600 seconds')
    binding = {'schema_version': 1, 'variant': 'single_query',
               'release_id': retriever.manifest.release_id, 'input_sha256': canonical_hash(prepared),
               'implementation_sha256': retrieval_implementation_hash(),
               'checkpoint_implementation_sha256': file_sha256(__file__), 'max_attempts': max_attempts}
    path = Path(checkpoint).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _writer_lock(path.with_name(path.name + '.lock')):
        state = _load(path, binding, prepared)
        completed = {item['qa_id']: item['report'] for item in state['attempts'] if item['report'] is not None}
        async with asyncio.timeout(deadline_seconds):
            for row in prepared:
                if row['qa_id'] in completed:
                    continue
                if len(state['attempts']) >= max_attempts:
                    raise ValueError('Evaluation attempt budget exhausted')
                attempt = {'qa_id': row['qa_id'], 'report': None}
                state['attempts'].append(attempt)
                _save(path, state)  # Must complete before any provider invocation.
                report = await evaluate_retrieval(retriever, [row], run_sync=run_sync, max_cases=1)
                if report['implementation_sha256'] != binding['implementation_sha256']:
                    raise ValueError('Evaluation implementation changed during execution')
                attempt['report'] = report
                _save(path, state)
                completed[row['qa_id']] = report
        outcomes = [completed[row['qa_id']]['cases'][0] for row in prepared]
        report = retrieval_report(retriever, prepared, outcomes, max_cases=len(prepared))
        if report['implementation_sha256'] != binding['implementation_sha256']:
            raise ValueError('Evaluation implementation changed during execution')
        return {**report, 'attempts_reserved': len(state['attempts']), 'max_attempts': max_attempts,
                'checkpoint_implementation_sha256': binding['checkpoint_implementation_sha256']}
