"""Deployment pins local artifacts independently of image identity and credentials."""
import pytest
from rag_release.manifest import canonical_bytes, file_sha256
from services.release_deployment import load_runtime_config
from tests.integration.test_release_startup import (
    adapter as adapter, resource_source as resource_source, startup_case as startup_case,
)


@pytest.fixture
def deployment_case(startup_case,tmp_path):
    case=startup_case
    root=tmp_path/"deployment"
    root.mkdir()
    manifest=root/"manifest.json"
    manifest.write_bytes(canonical_bytes(case.manifest.model_dump(mode="json")))
    reference=root/"canaries.json"
    reference.write_bytes(case.path.read_bytes())
    data={"schema_version":1,
          "manifest":{"filename":manifest.name,"sha256":file_sha256(manifest)},
          "reference":{"filename":reference.name,"sha256":file_sha256(reference)},
          "encoder":case.config.encoder.model_dump(mode="json")}
    path=root/"deployment.json"
    credentials={
        "GEMINI_API_KEY":"fixture-provider","HF_TOKEN":"fixture-hub",
        "QDRANT_URL":"https://fixture.qdrant.invalid","QDRANT_API_KEY":"fixture-qdrant",
        "COHERE_API_KEY":"fixture-cohere","DATABASE_URL":"must-not-be-captured",
    }
    def load(*,raw=None,sha=None,build=None,keys=None):
        if raw is not None:
            path.write_bytes(canonical_bytes(raw))
        elif not path.exists():
            path.write_bytes(canonical_bytes(data))
        return load_runtime_config(path,sha256=sha or file_sha256(path),
                                   image_build=build or case.manifest.build,
                                   credentials=credentials if keys is None else keys)
    return type("Case",(),{"source":case,"root":root,"path":path,"data":data,
                           "credentials":credentials,"load":staticmethod(load)})()


def test_captures_verified_manifest_canary_and_separate_image_identity(deployment_case):
    case=deployment_case
    config=case.load()
    assert config.models.manifest==case.source.manifest
    assert config.deployed_build==case.source.manifest.build
    assert config.reference.path==case.root/"canaries.json"
    assert config.reference.sha256==case.data["reference"]["sha256"]
    assert "fixture-hub" not in repr(config) and "fixture-cohere" not in repr(config)
    assert "must-not-be-captured" not in repr(config)
    assert config.models.generation.providers[0].api_key.get_secret_value()=="fixture-provider"


@pytest.mark.parametrize("artifact",["deployment","manifest","reference"])
def test_every_artifact_is_checksum_pinned_before_runtime_start(deployment_case,artifact):
    case=deployment_case
    case.load()
    pin=file_sha256(case.path)
    path=case.path if artifact=="deployment" else case.root/case.data[artifact]["filename"]
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError):
        case.load(sha=pin)


@pytest.mark.parametrize("filename",["../outside.json","sub/manifest.json","C:/outside.json",
                                     "sub\\manifest.json","..","/outside.json"])
def test_paths_cannot_escape_the_deployment_directory(deployment_case,filename):
    case=deployment_case
    case.data["manifest"]["filename"]=filename
    with pytest.raises(ValueError):
        case.load(raw=case.data)


def test_wrong_build_is_refused_instead_of_copying_build_fields_from_manifest(deployment_case):
    case=deployment_case
    build=case.source.manifest.build.model_copy(update={"git_commit":"0"*40})
    with pytest.raises(ValueError):
        case.load(build=build)


@pytest.mark.parametrize("key",["GEMINI_API_KEY","HF_TOKEN","QDRANT_URL","QDRANT_API_KEY","COHERE_API_KEY"])
def test_missing_credentials_fail_before_any_network(deployment_case,key):
    case=deployment_case
    keys=dict(case.credentials)
    keys.pop(key)
    with pytest.raises(ValueError) as exc:
        case.load(keys=keys)
    assert "fixture-provider" not in str(exc.value)


def test_bundle_cannot_embed_credentials_or_mutable_provider_overrides(deployment_case):
    case=deployment_case
    case.data["hf_token"]="forbidden-inline-token"
    with pytest.raises(ValueError) as exc:
        case.load(raw=case.data)
    assert "forbidden-inline-token" not in str(exc.value)


def test_oversized_reference_refused_before_constructor(deployment_case):
    case=deployment_case
    path=case.root/"canaries.json"
    path.write_bytes(b" "*(1024*1024+1))
    case.data["reference"]["sha256"]=file_sha256(path)
    with pytest.raises(ValueError):
        case.load(raw=case.data)


def test_schema_version_is_strict_and_unknown_version_is_refused(deployment_case):
    case=deployment_case
    for version in (True,1.0,2):
        case.data["schema_version"]=version
        with pytest.raises(ValueError):
            case.load(raw=case.data)
