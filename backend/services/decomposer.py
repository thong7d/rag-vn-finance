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

logger = setup_logger("Decomposer")

DECOMPOSE_SYSTEM_PROMPT = """You are a query decomposition expert for a Vietnamese financial news RAG system.

Your job: decide whether a question needs to be broken into 2-3 independent sub-questions for parallel retrieval.

DECOMPOSE when the question involves ANY of:
- Comparing 2+ entities (companies, banks, products, indices)
- Asking about 2+ time periods (year-over-year, quarterly trends)
- Asking about both cause AND effect of an event
- Multiple metrics about the same entity (e.g., both revenue AND profit)

DO NOT DECOMPOSE when:
- The question asks for exactly ONE fact about ONE entity at ONE time
- It is already a simple lookup question

Return ONLY a JSON array of strings. No markdown, no explanation.

Examples:

Input: "So sánh lợi nhuận của Vietcombank và BIDV năm 2023, ngân hàng nào tăng trưởng mạnh hơn?"
Output: ["Lợi nhuận sau thuế của Vietcombank (VCB) năm 2023 là bao nhiêu?", "Lợi nhuận sau thuế của BIDV năm 2023 là bao nhiêu?", "Tăng trưởng lợi nhuận ngân hàng thương mại Việt Nam năm 2023"]

Input: "Doanh thu và lợi nhuận của Tập đoàn Hòa Phát thay đổi như thế nào giữa năm 2022 và 2023?"
Output: ["Doanh thu và lợi nhuận Hòa Phát năm 2022 là bao nhiêu?", "Doanh thu và lợi nhuận Hòa Phát năm 2023 là bao nhiêu?"]

Input: "Sự cố xử lý sai phạm tại Vạn Thịnh Phát ảnh hưởng thế nào đến thị trường trái phiếu và Ngân hàng SCB?"
Output: ["Vụ sai phạm của Tập đoàn Vạn Thịnh Phát là gì?", "Tác động của vụ Vạn Thịnh Phát đến thị trường trái phiếu doanh nghiệp", "Tình trạng Ngân hàng SCB sau vụ Vạn Thịnh Phát"]

Input: "Tỷ lệ nợ xấu và bao phủ nợ xấu của VPBank và Techcombank năm 2023 là bao nhiêu?"
Output: ["Tỷ lệ nợ xấu và bao phủ nợ xấu của VPBank năm 2023", "Tỷ lệ nợ xấu và bao phủ nợ xấu của Techcombank năm 2023"]

Input: "Lợi nhuận Vietcombank quý 1/2023 là bao nhiêu?"
Output: ["Lợi nhuận Vietcombank quý 1/2023 là bao nhiêu?"]"""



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
            messages=[{"role": "user", "content": f'{DECOMPOSE_SYSTEM_PROMPT}\n\nInput: "{question}"\nOutput:'}],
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
