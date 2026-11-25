"""Scheduled cleanup cannot run from PRs, mutable images or default-enabled apply."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/retention.yml'


def workflow():
    return yaml.load(WORKFLOW.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def test_retention_workflow_is_opt_in_main_only_and_has_no_token_permissions():
    config = workflow()
    assert set(config['on']) == {'schedule', 'workflow_dispatch'}
    assert config['permissions'] == {}
    gate = config['jobs']['retention']['if']
    assert "github.ref == 'refs/heads/main'" in gate
    assert "vars.RETENTION_JOB_ENABLED == 'true'" in gate
    assert config['on']['workflow_dispatch']['inputs']['apply']['default'] == 'false'


def test_retention_workflow_uses_approved_digest_and_dedicated_secret():
    job = workflow()['jobs']['retention']
    assert job['environment'] == 'retention'
    assert job['timeout-minutes'] == '5'
    assert job['concurrency']['cancel-in-progress'] == 'false'
    step = job['steps'][0]
    assert 'secrets.RETENTION_DATABASE_URL' in step['env']['RETENTION_DATABASE_URL']
    assert '@sha256:' in step['run'] and '[a-f0-9]{64}' in step['run']
    assert '--cap-drop=ALL' in step['run'] and '--read-only' in step['run']
    assert '--env RETENTION_DATABASE_URL' in step['run']
    assert 'secrets.' not in step['run']
    assert not any('uses' in item for item in job['steps'])


def run_script(**overrides):
    """Execute the actual YAML shell, replacing all external operations."""
    bash = shutil.which('bash')
    git_bash = Path('C:/Program Files/Git/bin/bash.exe')
    if os.name == 'nt' and git_bash.exists():
        bash = str(git_bash)
    assert bash, 'Bash is required to verify the deployed shell contract'
    env = dict(os.environ, RETENTION_IMAGE='ghcr.io/example/cleanup@sha256:' + 'a' * 64,
               RETENTION_DATABASE_URL='synthetic-private-credential', APPLY_ENABLED='false',
               MANUAL_APPLY='false', EVENT_NAME='workflow_dispatch',
               GITHUB_RUN_ID='123', GITHUB_RUN_ATTEMPT='2', FAKE_RUN_EXIT='0',
               FAKE_PULL_EXIT='0', FAKE_TIMEOUT_EXIT='0', FAKE_CLEANUP_EXIT='0')
    env.update(overrides)
    fake = r'''
docker() {
  printf 'DOCKER'; printf ' <%s>' "$@"; printf '\n'
  (IFS=$'\t'; printf '%s\n' "$*") >> "$FAKE_TRACE"
  if [[ "$1" == run ]]; then return "$FAKE_RUN_EXIT"; fi
  if [[ "$1" == pull ]]; then return "$FAKE_PULL_EXIT"; fi
  if [[ "$1" == rm ]]; then return "$FAKE_CLEANUP_EXIT"; fi
}
timeout() {
  printf 'TIMEOUT'; printf ' <%s>' "$1" "$2" "$3"; printf '\n'
  shift 3
  "$@"
  if [[ "$FAKE_TIMEOUT_EXIT" != 0 ]]; then return "$FAKE_TIMEOUT_EXIT"; fi
}
'''
    script = workflow()['jobs']['retention']['steps'][0]['run']
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / 'docker-operations.txt'
        env['FAKE_TRACE'] = trace.as_posix()
        result = subprocess.run([bash, '--noprofile', '--norc', '-c', fake + script],
                                env=env, capture_output=True, text=True, timeout=10)
        result.calls = [line.split('\t') for line in trace.read_text().splitlines()] if trace.exists() else []
        result.operations = [call[0] for call in result.calls]
        return result


@pytest.mark.parametrize('overrides', [
    {'RETENTION_IMAGE': 'ghcr.io/example/cleanup:latest'},
    {'RETENTION_DATABASE_URL': ''},
    {'MANUAL_APPLY': 'true'},
    {'APPLY_ENABLED': 'TRUE'},
    {'MANUAL_APPLY': 'yes'},
])
def test_invalid_configuration_exits_before_any_docker_operation(overrides):
    result = run_script(**overrides)
    assert result.returncode == 2, result.stderr
    assert 'DOCKER' not in result.stdout
    assert result.operations == []


@pytest.mark.parametrize('event,enabled,manual,apply', [
    ('workflow_dispatch', 'false', 'false', False),
    ('workflow_dispatch', 'true', 'false', False),
    ('workflow_dispatch', 'true', 'true', True),
    ('schedule', 'false', 'false', False),
    ('schedule', 'true', 'false', True),
])
def test_preview_and_apply_execute_expected_cli_without_credential_in_argv(
        event, enabled, manual, apply):
    result = run_script(EVENT_NAME=event, APPLY_ENABLED=enabled, MANUAL_APPLY=manual)
    assert result.returncode == 0, result.stderr
    assert 'DOCKER <pull>' in result.stdout
    assert 'DOCKER <run>' in result.stdout
    assert ('<--apply>' in result.stdout) is apply
    assert '<--env> <RETENTION_DATABASE_URL>' in result.stdout
    assert 'synthetic-private-credential' not in result.stdout + result.stderr
    assert 'TIMEOUT <--signal=TERM> <--kill-after=10s> <90s>' in result.stdout
    assert result.operations == ['pull', 'run', 'rm']
    run = result.calls[1]
    assert run[run.index('--name') + 1] == 'finance-retention-123-2'
    assert result.calls[-1] == ['rm', '--force', 'finance-retention-123-2']


def test_container_failure_is_reported_and_cleanup_runs():
    result = run_script(FAKE_RUN_EXIT='17')
    assert result.returncode == 17, result.stderr
    assert result.operations == ['pull', 'run', 'rm']


@pytest.mark.parametrize('overrides,code,operations', [
    ({'FAKE_PULL_EXIT': '19'}, 19, ['pull', 'rm']),
    ({'FAKE_TIMEOUT_EXIT': '124'}, 124, ['pull', 'run', 'rm']),
    ({'FAKE_RUN_EXIT': '17', 'FAKE_CLEANUP_EXIT': '23'}, 17, ['pull', 'run', 'rm']),
])
def test_pull_or_outer_timeout_failure_preserves_exit_and_cleans_up(
        overrides, code, operations):
    result = run_script(**overrides)
    assert result.returncode == code, result.stderr
    assert result.operations == operations
    assert result.calls[-1] == ['rm', '--force', 'finance-retention-123-2']
