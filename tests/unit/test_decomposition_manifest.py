"""Every decomposition decision must be explicit and bound to a release identity."""
import copy

import pytest
from pydantic import ValidationError

from rag_release.manifest import ReleaseManifest
from tests.unit.test_release_manifest import payload


def complete_payload():
    data = payload()
    data["schema_version"] = 2
    data["decomposition"] = {
        "provider": {"name": "decompose", "provider": "google", "model": "gemma-4-31b-it",
                     "key_env": "GEMINI_API_KEY", "timeout_seconds": 8.0},
        "temperature": 0.4, "max_output_tokens": 1024,
    }
    return data


def test_incomplete_v1_cannot_be_inferred_into_a_serving_release():
    data = complete_payload()
    data["schema_version"] = 1
    data.pop("decomposition")
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)


def test_v2_requires_explicit_decomposition_and_preserves_it_on_roundtrip():
    data = complete_payload()
    release = ReleaseManifest.create(**data)
    assert release.schema_version == 2
    assert release.decomposition.provider.model == "gemma-4-31b-it"
    assert ReleaseManifest.model_validate_json(release.model_dump_json()) == release
    del data["decomposition"]
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)
    with pytest.raises(ValidationError):
        release.decomposition.temperature = 0.8


@pytest.mark.parametrize("field,value", [
    ("temperature", 0.7), ("max_output_tokens", 512),
    ("model", "other-version"), ("key_env", "GEMINI_API_KEY_2"),
    ("timeout_seconds", 4.0),
])
def test_each_decomposition_setting_changes_release_identity(field, value):
    original = complete_payload()
    changed = copy.deepcopy(original)
    target = changed["decomposition"] if field in {"temperature", "max_output_tokens"} else changed["decomposition"]["provider"]
    target[field] = value
    assert ReleaseManifest.create(**original).release_id != ReleaseManifest.create(**changed).release_id


@pytest.mark.parametrize("field,value", [
    ("temperature", float("nan")), ("temperature", 3.0),
    ("max_output_tokens", 0), ("max_output_tokens", 1025),
    ("key_env", "MISTRAL_API_KEY"), ("timeout_seconds", 16.0), ("api_key", "fake-secret"),
])
def test_invalid_or_secret_decomposition_settings_are_refused(field, value):
    data = complete_payload()
    target = data["decomposition"] if field in {"temperature", "max_output_tokens"} else data["decomposition"]["provider"]
    target[field] = value
    with pytest.raises(ValidationError):
        ReleaseManifest.create(**data)
