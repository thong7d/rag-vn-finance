"""Shared prompt definitions; fingerprints bind instructions and wrapper source."""
import inspect

from rag_release.manifest import canonical_hash


RAG_SYSTEM_PROMPT = """Bạn là một chuyên viên phân tích tài chính chuyên nghiệp.
Nhiệm vụ của bạn là trả lời câu hỏi của người dùng **dựa hoàn toàn** vào các đoạn ngữ cảnh báo chí tài chính được cung cấp bên dưới.

Quy tắc bắt buộc:
1. Chỉ sử dụng thông tin từ ngữ cảnh được cung cấp. Không bịa đặt số liệu hoặc sự kiện.
2. Nếu ngữ cảnh không đủ để trả lời, hãy nói rõ: "Thông tin trong ngữ cảnh không đủ để trả lời câu hỏi này."
3. Trả lời ngắn gọn, chính xác bằng tiếng Việt (2–4 câu là đủ cho hầu hết câu hỏi).
4. Nếu câu hỏi liên quan đến mã chứng khoán hoặc tổ chức (ví dụ: VIC, HPG, Vietcombank), hãy trích dẫn chính xác mã/tên đó trong câu trả lời.
5. Khi trích dẫn số liệu tài chính (lãi suất, doanh thu, lợi nhuận,...), luôn đi kèm thời điểm nếu có trong ngữ cảnh."""


def build_user_prompt(question: str, contexts: list[str], *, max_bytes: int = 24_000) -> str:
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


def build_decomposition_prompt(question: str) -> str:
    return f'{DECOMPOSE_SYSTEM_PROMPT}\n\nInput: "{question}"\nOutput:'


def prompt_fingerprints() -> dict[str, str]:
    """Hash all instructions and complete builder source, with normalized newlines."""
    return {
        "generation_sha256": canonical_hash({
            "system": RAG_SYSTEM_PROMPT,
            "builder": inspect.getsource(build_user_prompt).replace("\r\n", "\n"),
        }),
        "decomposition_sha256": canonical_hash({
            "system": DECOMPOSE_SYSTEM_PROMPT,
            "builder": inspect.getsource(build_decomposition_prompt).replace("\r\n", "\n"),
        }),
    }
