"""Attempt-aware SSE generation using an immutable provider/prompt plan."""

import asyncio
import json
import uuid
import time
import httpx
from pydantic import SecretStr
from rag_release.manifest import PromptSpec, ProviderSpec
from rag_release.model_plan import BoundProvider, GenerationPlan
from collections.abc import AsyncGenerator
from typing import Any

from openai import AsyncOpenAI

from core.config import get_settings
from core.logging import setup_logger
from core.metrics import rag_generation_latency_seconds, rag_fallback_total

from rag_release.prompts import (
    RAG_SYSTEM_PROMPT, build_user_prompt as _build_user_prompt, prompt_fingerprints,
)

logger = setup_logger("GenerationService")


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _legacy_generation_plan() -> GenerationPlan:
    """Temporary adapter until FastAPI selects a verified release runtime."""
    settings = get_settings()
    definitions = (
        ("Gemini", "google", "gemini-3.5-flash-lite", "GEMINI_API_KEY", settings.gemini_api_key),
        ("Gemini-Key2", "google", "gemini-3.5-flash-lite", "GEMINI_API_KEY_2", settings.gemini_api_key_2),
        ("Gemini-Flash", "google", "gemini-3.8-flash", "GEMINI_API_KEY", settings.gemini_api_key),
        ("Gemma", "google", "gemma-4-31b-it", "GEMINI_API_KEY", settings.gemini_api_key),
        ("Mistral", "mistral", "mistral-small-2506", "MISTRAL_API_KEY", settings.mistral_api_key),
    )
    providers = tuple(BoundProvider(
        spec=ProviderSpec(name=name, provider=provider, model=model, key_env=key_env,
                          timeout_seconds=settings.provider_timeout_seconds),
        api_key=SecretStr(key),
    ) for name, provider, model, key_env, key in definitions if key)
    return GenerationPlan(
        providers=providers,
        prompts=PromptSpec(
            **prompt_fingerprints(), max_input_bytes=settings.max_input_bytes,
            max_output_tokens=settings.generation_max_tokens, temperature=settings.generation_temperature,
        ),
    )


async def stream_answer(
    question: str,
    sources: list[dict],
    message_id: str | None = None,
    *, plan: GenerationPlan | None = None,
) -> AsyncGenerator[str, None]:
    """
    SSE generator that:
      1. Yields 'sources' event immediately with retrieved passages.
      2. Tries captured providers in order, streaming 'token' events.
      3. Yields 'done' event with the full concatenated answer and message_id.
      4. On total failure, yields 'error' event.

    Args:
        question:   Original user question (used for prompting)
        sources:    Retrieved passages from hybrid retrieval pipeline
        message_id: Pre-generated UUID for this Q&A pair (for feedback tracking)

    Each event follows the format:
        event: <type>
        data: <json>
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError("Generation needs a bounded nonempty question")
    plan = plan if plan is not None else _legacy_generation_plan()
    contexts = [s["text"] for s in sources if s.get("text")]
    user_prompt = _build_user_prompt(
        question, contexts, max_bytes=plan.prompts.max_input_bytes - len(RAG_SYSTEM_PROMPT.encode('utf-8')),
    )

    # ── Send sources first ────────────────────────────────────────────────────
    yield _sse("sources", {"sources": sources})

    # ── Layer definitions ─────────────────────────────────────────────────────
    layers = plan.providers

    previous_layer = None

    for layer in layers:
        if previous_layer:
            rag_fallback_total.labels(from_model=previous_layer, to_model=layer.spec.name).inc()
        previous_layer = layer.spec.name
        attempt_id = str(uuid.uuid4())
        yield _sse("generation_start", {"attempt_id": attempt_id, "model": layer.spec.name})
        client = None
        stream = None
        try:
            logger.info("Trying provider model=%s", layer.spec.name)
            client = AsyncOpenAI(
                base_url=layer.base_url, api_key=layer.api_key.get_secret_value(), max_retries=0,
                timeout=httpx.Timeout(layer.spec.timeout_seconds, connect=min(3, layer.spec.timeout_seconds)),
            )
            t0 = time.perf_counter()
            stream = await client.chat.completions.create(
                model=layer.spec.model,
                messages=[
                    {"role": "system", "content": RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=plan.prompts.temperature,
                max_tokens=plan.prompts.max_output_tokens,
                stream=True,
            )
            full_answer = ""
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full_answer += delta
                    yield _sse("token", {
                        "token": delta, "model": layer.spec.name, "attempt_id": attempt_id,
                    })
            if full_answer.strip():
                rag_generation_latency_seconds.labels(model=layer.spec.name).observe(time.perf_counter() - t0)
                yield _sse("done", {
                    "full_answer": full_answer,
                    "model": layer.spec.name,
                    "message_id": message_id,
                    "attempt_id": attempt_id,
                })
                return
            logger.warning("Provider returned an empty answer model=%s", layer.spec.name)
        except Exception as exc:
            # Cancellation/GeneratorExit propagate; neither may trigger fallback.
            logger.warning("Provider failed model=%s error_type=%s", layer.spec.name, type(exc).__name__)
            await asyncio.sleep(1.5)
        finally:
            # The generator owns both resources, including on consumer disconnect.
            try:
                if stream is not None:
                    await stream.close()
            finally:
                if client is not None:
                    await client.close()

    yield _sse("error", {
        "code": "GENERATION_UNAVAILABLE",
        "message": "All answer providers are unavailable. Please try again later.",
    })
