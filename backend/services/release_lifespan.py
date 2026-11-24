"""Bind image-owned build metadata and external settings to one startup owner."""
from pathlib import Path

from rag_release.build_identity import read_image_build
from services.release_deployment import load_runtime_config
from services.release_startup import RuntimeInitializer

IMAGE_ROOT = Path(__file__).resolve().parents[2]


def create_runtime_initializer(settings) -> RuntimeInitializer:
    if settings.release_deployment_path is None or settings.release_deployment_sha256 is None:
        raise ValueError("A pinned release deployment is required")
    # Code-owned locations, independent of the mounted release bundle. The reader
    # verifies the packaged lock; this declaration is not registry attestation.
    build = read_image_build(IMAGE_ROOT / "build-info.json", lock_path=IMAGE_ROOT / "uv.lock")
    credentials = {
        name.upper(): getattr(settings, name) or ""
        for name in ("gemini_api_key", "gemini_api_key_2", "mistral_api_key", "openrouter_api_key",
                     "hf_token", "qdrant_url", "qdrant_api_key", "cohere_api_key")
    }
    config = load_runtime_config(
        settings.release_deployment_path, sha256=settings.release_deployment_sha256,
        image_build=build, credentials=credentials,
    )
    return RuntimeInitializer(config, cache=settings.release_cache_dir,
                              max_seconds=settings.startup_timeout_seconds)
