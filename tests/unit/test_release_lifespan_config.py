"""Deployment selection keeps image identity independent of release artifacts."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.config import Settings
from rag_release.manifest import file_sha256
from services import release_lifespan
from tests.unit.test_release_deployment import (
    deployment_case as deployment_case, startup_case as startup_case,
    adapter as adapter, resource_source as resource_source,
)


def settings_for(case):
    case.load()  # Materialize the local deployment JSON fixture.
    return SimpleNamespace(
        release_deployment_path=case.path, release_deployment_sha256=file_sha256(case.path),
        release_cache_dir=case.root / 'cache', startup_timeout_seconds=120,
        **{name.lower(): case.credentials.get(name, '') for name in (
            'GEMINI_API_KEY', 'GEMINI_API_KEY_2', 'MISTRAL_API_KEY', 'OPENROUTER_API_KEY',
            'HF_TOKEN', 'QDRANT_URL', 'QDRANT_API_KEY', 'COHERE_API_KEY')},
    )


def test_initializer_uses_image_owned_paths_and_captured_settings(deployment_case, monkeypatch):
    case = deployment_case
    settings = settings_for(case)
    calls = []
    def read(path, *, lock_path):
        calls.append((path, lock_path))
        return case.source.manifest.build
    monkeypatch.setattr(release_lifespan, 'read_image_build', read)
    owner = release_lifespan.create_runtime_initializer(settings)
    assert calls == [(release_lifespan.IMAGE_ROOT / 'build-info.json', release_lifespan.IMAGE_ROOT / 'uv.lock')]
    assert release_lifespan.IMAGE_ROOT != case.root
    assert owner.config.models.manifest == case.source.manifest
    assert owner.config.deployed_build == case.source.manifest.build
    assert owner.config.models.generation.providers[0].api_key.get_secret_value() == settings.gemini_api_key
    assert owner.cache == settings.release_cache_dir and owner._task is None


def test_image_manifest_build_mismatch_precedes_initializer(deployment_case, monkeypatch):
    case = deployment_case
    settings = settings_for(case)
    build = case.source.manifest.build.model_copy(update={'git_commit': 'f' * 40})
    monkeypatch.setattr(release_lifespan, 'read_image_build', lambda *_, **__: build)
    monkeypatch.setattr(release_lifespan, 'RuntimeInitializer',
                        lambda *_, **__: pytest.fail('Initializer must not be created'))
    with pytest.raises(ValueError, match='Invalid release deployment configuration'):
        release_lifespan.create_runtime_initializer(settings)


@pytest.mark.parametrize('change', [
    {'release_deployment_path': Path('deployment.json')},
    {'release_deployment_sha256': '1' * 64},
    {'release_deployment_path': Path('deployment.json'), 'release_deployment_sha256': 'mutable-tag'},
])
def test_release_selection_requires_complete_pins(change):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **change)
