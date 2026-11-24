"""Standalone retention command; defaults to a bounded dry run with dedicated credentials."""
import argparse
import asyncio
import json
import os
import ssl
import sys

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.retention_job import run_retention


async def execute(args):
    raw = os.environ.get('RETENTION_DATABASE_URL', '')
    url = make_url(raw)
    if (url.drivername not in ('postgresql', 'postgresql+asyncpg') or not url.host
            or not url.username or not url.database or set(url.query) - {'sslmode'}
            or url.query.get('sslmode', 'verify-full') not in ('require', 'verify-full')):
        raise ValueError('Invalid cleanup database configuration')
    local_plaintext = os.environ.get('RETENTION_ALLOW_LOCAL_PLAINTEXT') == '1'
    if local_plaintext and url.host not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Plaintext cleanup database must be local')
    url = url.set(drivername='postgresql+asyncpg').difference_update_query(['sslmode'])
    engine = create_async_engine(url, echo=False, hide_parameters=True, pool_size=1,
        max_overflow=0, pool_pre_ping=True,
        connect_args={'ssl':False if local_plaintext else ssl.create_default_context()})
    try:
        factory = async_sessionmaker(engine, expire_on_commit=False)
        return await run_retention(factory, apply=args.apply, batch_size=args.batch_size,
                                   max_batches=args.max_batches, timeout_seconds=args.timeout_seconds)
    finally:
        await engine.dispose()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Commit cleanup; default is dry-run')
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--max-batches', type=int, default=10)
    parser.add_argument('--timeout-seconds', type=float, default=30)
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(execute(args))
    except Exception as exc:
        print(json.dumps({'code':'RETENTION_FAILED', 'error_type':type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
