"""
generation.py — Multi-layer LLM generation with SSE streaming for the FastAPI backend.

Fallback order:
  1. Gemini (gemini-3.5-flash-lite)
  2. Gemini-Key2 (gemini-3.5-flash-lite via secondary API key if set)
  3. Gemini-Flash (gemini-3.8-flash)
  4. Gemma (gemma-4-31b-it via Google AI Studio)
  5. Mistral (mistral-small-2506 via Mistral API)

Each layer streams tokens as SSE events to the client.
"""

import asyncio
import json
import uuid
import time
import httpx
from core.budgets import MAX_GENERATION_ATTEMPTS
from collections.abc import AsyncGenerator
from typing import Any

from openai import AsyncOpenAI

from core.config import get_settings
from core.logging import setup_logger
from core.metrics import rag_generation_latency_seconds, rag_fallback_total

logger = setup_logger("GenerationService")

# ── System Prompt (mirrors pipeline/src/generation.py) ──────────────────
RAG_SYSTEM_PROMPT = """Bạn là một chuyên viên phân tích tài chính chuyên nghiệp.
Nhiệm vụ của bạn là trả lời câu hỏi của người dùng **dựa hoàn toàn** vào các đoạn ngữ cảnh báo chí tài chính được cung cấp bên dưới.

Quy tắc bắt buộc:
1. Chỉ sử dụng thông tin từ ngữ cảnh được cung cấp. Không bịa đặt số liệu hoặc sự kiện.
2. Nếu ngữ cảnh không đủ để trả lời, hãy nói rõ: "Thông tin trong ngữ cảnh không đủ để trả lời câu hỏi này."
3. Trả lời ngắn gọn, chính xác bằng tiếng Việt (2–4 câu là đủ cho hầu hết câu hỏi).
4. Nếu câu hỏi liên quan đến mã chứng khoán hoặc tổ chức (ví dụ: VIC, HPG, Vietcombank), hãy trích dẫn chính xác mã/tên đó trong câu trả lời.
5. Khi trích dẫn số liệu tài chính (lãi suất, doanh thu, lợi nhuận,...), luôn đi kèm thời điểm nếu có trong ngữ cảnh."""


def _build_user_prompt(question: str, contexts: list[str], *, max_bytes: int = 24_000) -> str:
    prefix = "Dưới đây là các đoạn thông tin được truy xuất từ kho dữ liệu báo chí tài chính Việt Nam:\n\n"
    suffix = (
        f"\n\n---\n\nCâu hỏi: {question}\n\n"
        "Hãy trả lời câu hỏi dựa vào các đoạn ngữ cảnh trên."
    )
    available = max_bytes - len((prefix + suffix).encode("utf-8"))
    if available < 0:
        raise ValueError("Question exceeds the prompt envelope")
    context = "\n\n---\n\n".join(
        f"[Đoạn {i+1}]:\n{text.strip()}" for i, text in enumerate(contexts) if text.strip()
    ) or "[Không có ngữ cảnh nào được truy xuất.]"
    context = context.encode("utf-8")[:available].decode("utf-8", errors="ignore")
    return prefix + context + suffix


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_answer(
    question: str,
    sources: list[dict],
    message_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """
    SSE generator that:
      1. Yields 'sources' event immediately with retrieved passages.
      2. Tries Gemini → Mistral → Gemma in order, streaming 'token' events.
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
    settings = get_settings()
    contexts = [s["text"] for s in sources if s.get("text")]
    user_prompt = _build_user_prompt(
        question, contexts, max_bytes=settings.max_input_bytes - len(RAG_SYSTEM_PROMPT.encode('utf-8')),
    )

    # ── Send sources first ────────────────────────────────────────────────────
    yield _sse("sources", {"sources": sources})

    # ── Layer definitions ─────────────────────────────────────────────────────
    candidate_layers = [
        {
            "name": "Gemini",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": settings.gemini_api_key,
            "model": "gemini-3.5-flash-lite",
        },
    ]

    if settings.gemini_api_key_2:
        candidate_layers.append({
            "name": "Gemini-Key2",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": settings.gemini_api_key_2,
            "model": "gemini-3.5-flash-lite",
        })

    candidate_layers.extend([
        {
            "name": "Gemini-Flash",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": settings.gemini_api_key,
            "model": "gemini-3.8-flash",
        },
        {
            "name": "Gemma",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": settings.gemini_api_key,
            "model": "gemma-4-31b-it",
        },
        {
            "name": "Mistral",
            "base_url": "https://api.mistral.ai/v1",
            "api_key": settings.mistral_api_key,
            "model": "mistral-small-2506",
        },
    ])

    # Filter out layers with empty API keys
    layers = [layer for layer in candidate_layers if layer.get("api_key")][:MAX_GENERATION_ATTEMPTS]

    previous_layer = None

    for layer in layers:
        if previous_layer:
            rag_fallback_total.labels(from_model=previous_layer, to_model=layer["name"]).inc()
        previous_layer = layer["name"]
        attempt_id = str(uuid.uuid4())
        yield _sse("generation_start", {"attempt_id": attempt_id, "model": layer["name"]})
        client = None
        stream = None
        try:
            logger.info("Trying provider model=%s", layer["name"])
            client = AsyncOpenAI(
                base_url=layer["base_url"], api_key=layer["api_key"], max_retries=0,
                timeout=httpx.Timeout(settings.provider_timeout_seconds, connect=3),
            )
            t0 = time.perf_counter()
            stream = await client.chat.completions.create(
                model=layer["model"],
                messages=[
                    {"role": "system", "content": RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=settings.generation_temperature,
                max_tokens=settings.generation_max_tokens,
                stream=True,
            )
            full_answer = ""
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full_answer += delta
                    yield _sse("token", {
                        "token": delta, "model": layer["name"], "attempt_id": attempt_id,
                    })
            if full_answer.strip():
                rag_generation_latency_seconds.labels(model=layer["name"]).observe(time.perf_counter() - t0)
                yield _sse("done", {
                    "full_answer": full_answer,
                    "model": layer["name"],
                    "message_id": message_id,
                    "attempt_id": attempt_id,
                })
                return
            logger.warning("Provider returned an empty answer model=%s", layer["name"])
        except Exception as exc:
            # Cancellation/GeneratorExit propagate; neither may trigger fallback.
            logger.warning("Provider failed model=%s error_type=%s", layer["name"], type(exc).__name__)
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
