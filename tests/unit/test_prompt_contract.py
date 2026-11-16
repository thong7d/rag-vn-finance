"""Shared prompt text and wrappers must be covered by reproducible fingerprints."""
import pytest

from rag_release import prompts


def test_generation_template_preserves_original_unicode_layout():
    expected = (
        "Dưới đây là các đoạn thông tin được truy xuất từ kho dữ liệu báo chí tài chính Việt Nam:\n\n"
        "[Đoạn 1]:\nLợi nhuận HPG."
        "\n\n---\n\nCâu hỏi: Năm nào?\n\n"
        "Hãy trả lời câu hỏi dựa vào các đoạn ngữ cảnh trên."
    )
    assert prompts.build_user_prompt("Năm nào?", [" Lợi nhuận HPG. "]) == expected


def test_decomposition_template_preserves_original_wrapper():
    assert prompts.build_decomposition_prompt('HPG và VNM?') == (
        prompts.DECOMPOSE_SYSTEM_PROMPT + '\n\nInput: "HPG và VNM?"\nOutput:'
    )


def test_prompt_envelope_preserves_utf8_and_never_drops_the_question():
    result = prompts.build_user_prompt("Năm nào?", ["Tăng 📈 " * 200], max_bytes=512)
    assert len(result.encode("utf-8")) <= 512
    assert "\ufffd" not in result
    assert "Câu hỏi: Năm nào?" in result
    with pytest.raises(ValueError):
        prompts.build_user_prompt("Năm nào?", [], max_bytes=1)


@pytest.mark.parametrize("name,section", [
    ("RAG_SYSTEM_PROMPT", "generation_sha256"),
    ("DECOMPOSE_SYSTEM_PROMPT", "decomposition_sha256"),
    ("build_user_prompt", "generation_sha256"),
    ("build_decomposition_prompt", "decomposition_sha256"),
])
def test_each_prompt_or_wrapper_change_invalidates_only_its_fingerprint(monkeypatch, name, section):
    original = prompts.prompt_fingerprints()
    assert original == prompts.prompt_fingerprints()
    if name.isupper():
        monkeypatch.setattr(prompts, name, getattr(prompts, name) + "\nChanged instructions.")
    else:
        def changed_wrapper(*_args, **_kwargs):
            return "Changed prompt wrapper"
        monkeypatch.setattr(prompts, name, changed_wrapper)
    changed = prompts.prompt_fingerprints()
    assert changed[section] != original[section]
    other = ({"generation_sha256", "decomposition_sha256"} - {section}).pop()
    assert changed[other] == original[other]
