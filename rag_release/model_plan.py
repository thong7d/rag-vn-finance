"""Immutable model configuration and credentials captured from one release."""
from collections.abc import Mapping
from typing import Self

from pydantic import Field, SecretStr, field_validator, model_validator

from rag_release.manifest import (
    DecompositionSpec, FrozenModel, PromptSpec, ProviderSpec, ReleaseManifest,
)
from rag_release.prompts import prompt_fingerprints


class BoundProvider(FrozenModel):
    spec: ProviderSpec
    api_key: SecretStr = Field(repr=False)

    @field_validator("api_key")
    @classmethod
    def nonempty_key(cls, value):
        if not value.get_secret_value().strip():
            raise ValueError("A declared model credential is missing")
        return value

    @property
    def base_url(self) -> str:
        # Provider endpoints are code-owned; credentials cannot redirect requests.
        # https://ai.google.dev/gemini-api/docs/openai
        # https://docs.mistral.ai/api/endpoint/chat
        return {
            "google": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "mistral": "https://api.mistral.ai/v1",
            "openrouter": "https://openrouter.ai/api/v1",
        }[self.spec.provider]


class GenerationPlan(FrozenModel):
    # Empty only for the temporary legacy adapter's unavailable-provider response.
    providers: tuple[BoundProvider, ...] = Field(max_length=5)
    prompts: PromptSpec


class DecompositionPlan(FrozenModel):
    provider: BoundProvider
    spec: DecompositionSpec
    max_input_bytes: int = Field(ge=20000, le=48000)
    max_subqueries: int = Field(ge=1, le=3)

    @model_validator(mode="after")
    def matching_provider(self) -> Self:
        if self.provider.spec != self.spec.provider:
            raise ValueError("Decomposition provider differs from its configuration")
        return self


class ReleaseModelPlan(FrozenModel):
    manifest: ReleaseManifest
    generation: GenerationPlan
    decomposition: DecompositionPlan

    @classmethod
    def from_manifest(cls, manifest: ReleaseManifest, *, credentials: Mapping[str, str]):
        def bind(spec):
            value = credentials.get(spec.key_env)
            if not isinstance(value, str) or not value.strip():
                raise ValueError("A declared model credential is missing")
            return BoundProvider(spec=spec, api_key=SecretStr(value))
        return cls(
            manifest=manifest,
            generation=GenerationPlan(
                providers=tuple(bind(spec) for spec in manifest.providers),
                prompts=manifest.prompts,
            ),
            decomposition=DecompositionPlan(
                provider=bind(manifest.decomposition.provider), spec=manifest.decomposition,
                max_input_bytes=manifest.prompts.max_input_bytes,
                max_subqueries=manifest.retrieval.max_subqueries,
            ),
        )

    @model_validator(mode="after")
    def matches_release(self) -> Self:
        generation, decomposition, manifest = self.generation, self.decomposition, self.manifest
        if (tuple(binding.spec for binding in generation.providers) != manifest.providers
                or generation.prompts != manifest.prompts
                or decomposition.spec != manifest.decomposition
                or decomposition.max_input_bytes != manifest.prompts.max_input_bytes
                or decomposition.max_subqueries != manifest.retrieval.max_subqueries):
            raise ValueError("Model plan differs from the selected release")
        if any(getattr(manifest.prompts, name) != fingerprint
               for name, fingerprint in prompt_fingerprints().items()):
            raise ValueError("Loaded prompt definitions differ from the selected release")
        captured = {}
        for binding in (*generation.providers, decomposition.provider):
            key = binding.spec.key_env
            value = binding.api_key.get_secret_value()
            if key in captured and captured[key] != value:
                raise ValueError("Model credentials must be captured consistently")
            captured[key] = value
        return self

    def token_reservation(self, *, decompose: bool) -> int:
        prompts = self.generation.prompts
        # Input bytes pessimistically bound text tokens. Add fixed protocol overhead
        # and maximum output for every attempt, including failed/partial attempts.
        total = len(self.generation.providers) * (
            prompts.max_input_bytes + 1024 + prompts.max_output_tokens
        )
        if decompose:
            total += self.decomposition.max_input_bytes + 1024 + self.decomposition.spec.max_output_tokens
        return total
