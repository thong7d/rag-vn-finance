"""Cleanup CLI never borrows runtime credentials or leaks connection details."""
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from retention_cli import main


def test_missing_cleanup_url_does_not_fall_back_to_runtime(monkeypatch, capsys):
    monkeypatch.delenv('RETENTION_DATABASE_URL', raising=False)
    monkeypatch.setenv('DATABASE_URL', 'postgresql://private:secret@production.invalid/db')
    assert main([]) == 1
    output = capsys.readouterr()
    assert 'RETENTION_FAILED' in output.err
    assert 'secret' not in output.err and 'production.invalid' not in output.err


@pytest.mark.parametrize('dsn', ['sqlite:///private.sqlite', 'not-a-url',
                               'postgresql://user:password@host/db?sslmode=disable'])
def test_invalid_or_insecure_cleanup_url_is_redacted(monkeypatch, capsys, dsn):
    monkeypatch.setenv('RETENTION_DATABASE_URL', dsn)
    assert main([]) == 1
    assert dsn not in capsys.readouterr().err


@pytest.mark.parametrize('apply,fail', [(False,False), (True,False), (True,True)])
def test_cli_tls_apply_and_engine_disposal(monkeypatch, capsys, apply, fail):
    import retention_cli as cli
    monkeypatch.setenv('RETENTION_DATABASE_URL', 'postgresql://cleanup:private-password@db.invalid/history?sslmode=require')
    monkeypatch.delenv('RETENTION_ALLOW_LOCAL_PLAINTEXT', raising=False)
    engine = SimpleNamespace(dispose=AsyncMock())
    captured = {}
    def create(url, **kwargs):
        captured.update(kwargs)
        assert url.drivername == 'postgresql+asyncpg' and not url.query
        return engine
    monkeypatch.setattr(cli, 'create_async_engine', create)
    monkeypatch.setattr(cli, 'async_sessionmaker', lambda *_, **__: 'fixture-factory')
    run = AsyncMock(side_effect=RuntimeError('private-password') if fail else None,
                    return_value={'dry_run':not apply})
    monkeypatch.setattr(cli, 'run_retention', run)
    assert cli.main(['--apply'] if apply else []) == int(fail)
    engine.dispose.assert_awaited_once()
    assert captured['connect_args']['ssl'].check_hostname
    assert captured['hide_parameters'] and captured['max_overflow'] == 0 and captured['pool_size'] == 1
    assert run.await_args.kwargs['apply'] is apply
    output = capsys.readouterr()
    assert 'private-password' not in output.out + output.err


def test_plaintext_remote_is_rejected_before_engine_creation(monkeypatch):
    import retention_cli as cli
    monkeypatch.setenv('RETENTION_DATABASE_URL', 'postgresql://cleanup:password@remote.invalid/db')
    monkeypatch.setenv('RETENTION_ALLOW_LOCAL_PLAINTEXT', '1')
    monkeypatch.setattr(cli, 'create_async_engine', lambda *_, **__: pytest.fail('Engine must not be created'))
    assert cli.main([]) == 1


@pytest.mark.parametrize('host', ['localhost', '127.0.0.1', '[::1]'])
def test_plaintext_explicit_opt_in_is_limited_to_loopback(monkeypatch, host):
    import retention_cli as cli
    monkeypatch.setenv('RETENTION_DATABASE_URL', f'postgresql://cleanup:password@{host}/db')
    monkeypatch.setenv('RETENTION_ALLOW_LOCAL_PLAINTEXT', '1')
    engine = SimpleNamespace(dispose=AsyncMock())
    def create(_url, **kwargs):
        assert kwargs['connect_args']['ssl'] is False
        assert kwargs['pool_size'] == 1 and kwargs['max_overflow'] == 0
        return engine
    monkeypatch.setattr(cli, 'create_async_engine', create)
    monkeypatch.setattr(cli, 'async_sessionmaker', lambda *_, **__: 'fixture-factory')
    monkeypatch.setattr(cli, 'run_retention', AsyncMock(return_value={'dry_run':True}))
    assert cli.main([]) == 0
    engine.dispose.assert_awaited_once()
