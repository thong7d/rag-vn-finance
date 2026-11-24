"""Load a checksum-pinned local bundle without inferring the running image identity."""
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, TypeAdapter, field_validator, model_validator

from rag_release.manifest import BuildSpec, FrozenModel, ReleaseManifest, Sha256
from rag_release.model_plan import ReleaseModelPlan
from services.release_startup import (
    EncoderDeployment, ReferenceArtifact, RuntimeStartupConfig,
)


class PinnedFile(FrozenModel):
    # Basenames only. Bundle artifacts live beside the reviewed deployment file.
    filename: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.json$")
    sha256: Sha256


class RuntimeDeployment(FrozenModel):
    schema_version: Literal[1]
    manifest: PinnedFile
    reference: PinnedFile
    encoder: EncoderDeployment

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_schema(cls, value):
        if type(value) is not int:
            raise ValueError("Deployment version must be an integer")
        return value

    @model_validator(mode="after")
    def distinct_artifacts(self):
        if self.manifest.filename == self.reference.filename:
            raise ValueError("Deployment artifacts must be distinct")
        return self


def _read(path: Path, *, sha256: str, maximum: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Deployment artifact must be a regular local file")
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Deployment artifact size or checksum differs")
    return raw


def load_runtime_config(
    deployment_path: Path, *, sha256: str, image_build: BuildSpec,
    credentials: Mapping[str, str],
) -> RuntimeStartupConfig:
    """The caller supplies image_build from image-owned metadata, never the bundle.

    Only deployment/artifact pins and public encoder identity come from local JSON.
    Model, Hub, Qdrant and Cohere credentials are captured from an external mapping.
    No network, persistent storage, or application-state publication occurs here.
    The initializer subsequently verifies reference semantics and remote resources.
    """
    try:
        expected = TypeAdapter(Sha256).validate_python(sha256)
        path = Path(deployment_path).absolute()
        deployment = RuntimeDeployment.model_validate_json(_read(
            path, sha256=expected, maximum=262144,
        ))
        root = path.parent.resolve()
        manifest = ReleaseManifest.model_validate_json(_read(
            root / deployment.manifest.filename, sha256=deployment.manifest.sha256,
            maximum=262144,
        ))
        reference_path = root / deployment.reference.filename
        _read(reference_path, sha256=deployment.reference.sha256, maximum=1024 * 1024)
        def credential(key, *, required=True):
            value = credentials.get(key, "")
            if not isinstance(value, str) or (required and not value.strip()):
                raise ValueError("A declared deployment credential is missing")
            return value
        return RuntimeStartupConfig(
            models=ReleaseModelPlan.from_manifest(manifest, credentials=credentials),
            deployed_build=BuildSpec.model_validate(image_build), encoder=deployment.encoder,
            reference=ReferenceArtifact(path=reference_path, sha256=deployment.reference.sha256),
            hf_token=SecretStr(credential("HF_TOKEN")),
            qdrant_url=credential("QDRANT_URL"),
            qdrant_api_key=SecretStr(credential("QDRANT_API_KEY", required=False)),
            cohere_api_key=SecretStr(credential("COHERE_API_KEY")),
        )
    except (ValueError, OSError, TypeError, RecursionError):
        # Pydantic errors can include invalid input, including a forbidden secret field.
        raise ValueError("Invalid release deployment configuration") from None
