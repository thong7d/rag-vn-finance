"""Bounded query decomposition using the captured provider configuration."""

import json
import re

from openai import OpenAI
from pydantic import SecretStr
from rag_release.manifest import DecompositionSpec, ProviderSpec
from rag_release.model_plan import BoundProvider, DecompositionPlan

from core.config import get_settings
from core.logging import setup_logger

from rag_release.prompts import build_decomposition_prompt

logger = setup_logger("Decomposer")


def _extract_json_array(raw: str) -> str:
    """
    Robustly extract a JSON array string from a model response that may contain:
    - <think>...</think> reasoning blocks (Qwen / some Gemma variants)
    - <thought>...</thought> reasoning blocks (Gemma 4 variant, may be truncated)
    - ```json ... ``` or `[...]` markdown/backtick fences
    - Surrounding explanation text

    Strategy: search the FULL raw text for a valid JSON array first,
    so that even an array embedded inside a reasoning block is captured.
    """
    # Step 1: Find a complete [...] array anywhere in the full raw text
    for m in re.finditer(r"\[.*?\]", raw, re.DOTALL):
        try:
            json.loads(m.group(0))   # validate
            return m.group(0)
        except json.JSONDecodeError:
            continue  # skip partial/bad matches, try next

    # Step 2: Strip reasoning tags and try again
    cleaned = raw
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    if "</thought>" in cleaned:
        cleaned = cleaned.split("</thought>")[-1].strip()

    # Step 3: Strip markdown/backtick fences
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    sbt = re.match(r"^`([^`].+[^`])`$", cleaned.strip(), re.DOTALL)
    if sbt:
        cleaned = sbt.group(1).strip()

    # Step 4: Last attempt on cleaned text
    m2 = re.search(r"\[.*?\]", cleaned, re.DOTALL)
    if m2:
        return m2.group(0)

    # Step 5: Return as-is (will raise JSONDecodeError if invalid)
    return cleaned.strip()


def _legacy_decomposition_plan() -> DecompositionPlan:
    """Temporary adapter; release-bound calls pass an explicit captured plan."""
    settings = get_settings()
    secondary = bool(settings.gemini_api_key_2)
    provider = ProviderSpec(
        name="Decomposition", provider="google", model="gemma-4-31b-it",
        key_env="GEMINI_API_KEY_2" if secondary else "GEMINI_API_KEY",
        timeout_seconds=settings.provider_timeout_seconds,
    )
    return DecompositionPlan(
        provider=BoundProvider(
            spec=provider, api_key=SecretStr(
                settings.gemini_api_key_2 if secondary else settings.gemini_api_key or "",
            ),
        ),
        spec=DecompositionSpec(provider=provider, temperature=0.4, max_output_tokens=1024),
        max_input_bytes=settings.max_input_bytes, max_subqueries=settings.decompose_max_subqueries,
    )


def decompose_query(question: str, *, plan: DecompositionPlan | None = None) -> list[str]:
    """One bounded provider call; invalid output degrades to the original query."""
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError("Decomposition needs a bounded nonempty question")
    client = None
    try:
        plan = plan if plan is not None else _legacy_decomposition_plan()
        prompt = build_decomposition_prompt(question)
        if len(prompt.encode("utf-8")) > plan.max_input_bytes:
            raise ValueError("Decomposition prompt exceeds the release envelope")
        client = OpenAI(
            base_url=plan.provider.base_url,
            api_key=plan.provider.api_key.get_secret_value(),
            timeout=plan.provider.spec.timeout_seconds, max_retries=0,
        )
        response = client.chat.completions.create(
            model=plan.provider.spec.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=plan.spec.temperature, max_tokens=plan.spec.max_output_tokens,
        )
        raw = response.choices[0].message.content
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > 65536:
            raise ValueError("Invalid decomposition output size")
        queries = json.loads(_extract_json_array(raw))
        if not isinstance(queries, list):
            return [question]
        queries = [item.strip()[:1000] for item in queries[:plan.max_subqueries]
                   if isinstance(item, str) and item.strip()]
        logger.info("Decomposition complete sub_query_count=%s", len(queries))
        return queries or [question]
    except Exception as exc:
        logger.warning("Decomposition failed error_type=%s", type(exc).__name__)
        return [question]
    finally:
        if client is not None:
            client.close()
