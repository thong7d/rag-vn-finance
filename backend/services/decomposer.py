"""
decomposer.py — Query decomposition service using Gemini Flash Lite.

Decomposes complex multi-hop questions into 2-3 independent sub-queries
for parallel retrieval. Falls back to the original question if decomposition
fails or the question is already simple.
"""

import json
import re

from openai import OpenAI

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


def decompose_query(question: str) -> list[str]:
    """One bounded provider call; invalid output degrades to the original query."""
    settings = get_settings()
    client = None
    try:
        client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=settings.gemini_api_key_2 or settings.gemini_api_key,
            timeout=settings.provider_timeout_seconds, max_retries=0,
        )
        response = client.chat.completions.create(
            model="gemma-4-31b-it",
            messages=[{"role": "user", "content": build_decomposition_prompt(question)}],
            temperature=0.4, max_tokens=1024,
        )
        raw = response.choices[0].message.content
        queries = json.loads(_extract_json_array(raw or ""))
        if not isinstance(queries, list):
            return [question]
        queries = [item.strip()[:1000] for item in queries[:settings.decompose_max_subqueries]
                   if isinstance(item, str) and item.strip()]
        logger.info("Decomposition complete sub_query_count=%s", len(queries))
        return queries or [question]
    except Exception as exc:
        logger.warning("Decomposition failed error_type=%s", type(exc).__name__)
        return [question]
    finally:
        if client is not None:
            client.close()
