import sys, os
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
if _EDGE_NODE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_NODE_DIR)
nlp_engine_path = os.path.join(_EDGE_NODE_DIR, "nlp_engine")
if nlp_engine_path not in sys.path:
    sys.path.insert(0, nlp_engine_path)
fl_basic_path = os.path.dirname(_EDGE_NODE_DIR)
if fl_basic_path not in sys.path:
    sys.path.insert(0, fl_basic_path)

"""
Test độc lập cho claim_extractor.py — không cần Ollama/API thật, chỉ test
RuleBasedClaimExtractor (chạy được ngay, không phụ thuộc mạng) + test
LLMClaimExtractor với một backend giả lập (FakeLLMBackend) để kiểm tra logic
parse/fallback — đúng tinh thần "test decide() bằng dữ liệu giả lập" đã làm
ở những vòng test trước của dự án (xem README-v2-build.md).

Chạy: python test_claim_extractor.py
"""

from claim_extractor import (
    Claim,
    RuleBasedClaimExtractor,
    LLMClaimExtractor,
    get_claim_extractor,
    validate_claims_against_source,
)


def _print_case(name: str, claims):
    print(f"\n--- {name} ---")
    for c in claims:
        flag = "FACTUAL " if c.is_factual else "chủ quan"
        standalone = "standalone" if c.standalone else "PHỤ THUỘC câu trước"
        print(f"  [{flag}][{standalone}] {c.text}")
        for w in c.warnings:
            print(f"      ⚠ {w}")


def test_rule_based_basic_split():
    extractor = RuleBasedClaimExtractor()
    text = (
        "Định lý Pytago áp dụng cho tam giác vuông. "
        "Tôi nghĩ đây là kiến thức rất quan trọng. "
        "Việt Nam có 63 tỉnh thành."
    )
    claims = extractor.extract(text)
    _print_case("test_rule_based_basic_split", claims)

    assert len(claims) == 3, f"expected 3 sentences, got {len(claims)}"
    assert claims[0].is_factual is True
    assert claims[1].is_factual is False, "câu 'Tôi nghĩ...' phải bị loại vì chủ quan"
    assert claims[2].is_factual is True


def test_rule_based_leading_reference_merges_with_previous():
    extractor = RuleBasedClaimExtractor()
    text = "Tháp Eiffel được xây dựng năm 1889. Nó cao 324 mét."
    claims = extractor.extract(text)
    _print_case("test_rule_based_leading_reference_merges_with_previous", claims)

    assert len(claims) == 2
    second = claims[1]
    assert second.standalone is False, "câu bắt đầu bằng 'Nó' phải được đánh dấu không tự đứng được"
    assert "Tháp Eiffel" in second.text, "phải gộp với câu trước để giữ ngữ cảnh, không được tự đoán sai"


def test_rule_based_question_filtered():
    extractor = RuleBasedClaimExtractor()
    claims = extractor.extract("Định lý Pytago có đúng không?")
    _print_case("test_rule_based_question_filtered", claims)
    assert claims[0].is_factual is False


class FakeLLMBackend:
    """Backend giả lập để test logic parse JSON + fallback, không gọi mạng thật."""

    def __init__(self, response: str):
        self.response = response

    def generate(self, prompt: str) -> str:
        return self.response


def test_llm_extractor_parses_valid_json():
    fake = FakeLLMBackend(
        response='[{"text": "Tháp Eiffel cao 324 mét.", "is_factual": true}]'
    )
    extractor = LLMClaimExtractor(backend=fake)
    claims = extractor.extract("Tháp Eiffel rất đẹp. Nó cao 324 mét.")
    _print_case("test_llm_extractor_parses_valid_json", claims)

    assert len(claims) == 1
    assert claims[0].extraction_method == "llm"
    assert claims[0].text == "Tháp Eiffel cao 324 mét."


def test_llm_extractor_falls_back_on_invalid_json():
    fake = FakeLLMBackend(response="xin lỗi, tôi không hiểu yêu cầu")
    extractor = LLMClaimExtractor(backend=fake)
    claims = extractor.extract("Tháp Eiffel được xây năm 1889. Nó cao 324 mét.")
    _print_case("test_llm_extractor_falls_back_on_invalid_json", claims)

    # JSON không hợp lệ -> phải fallback về rule-based, không được crash / trả về rỗng
    assert len(claims) > 0
    assert all(c.extraction_method == "rule_based" for c in claims)


def test_llm_extractor_falls_back_on_backend_error():
    class BrokenBackend:
        def generate(self, prompt: str) -> str:
            raise RuntimeError("simulated network error")

    extractor = LLMClaimExtractor(backend=BrokenBackend())
    claims = extractor.extract("Việt Nam có 63 tỉnh thành.")
    _print_case("test_llm_extractor_falls_back_on_backend_error", claims)
    assert len(claims) > 0
    assert all(c.extraction_method == "rule_based" for c in claims)


def test_validate_claims_against_source_rejects_contradiction():
    def fake_nli(premise: str, hypothesis: str):
        # giả lập: bất kỳ claim nào chứa "sai" sẽ bị coi là CONTRADICTION
        if "sai" in hypothesis:
            return ("CONTRADICTION", 0.93)
        return ("ENTAILMENT", 0.88)

    claims = [
        Claim(text="Việt Nam có 63 tỉnh thành.", is_factual=True, standalone=True,
              source_sentence_idx=0, original_sentence="...", extraction_method="llm"),
        Claim(text="Việt Nam có 63 tỉnh thành (thông tin sai do LLM bịa).", is_factual=True,
              standalone=True, source_sentence_idx=1, original_sentence="...", extraction_method="llm"),
    ]
    validated = validate_claims_against_source(claims, source_text="...", nli_predict_fn=fake_nli)
    _print_case("test_validate_claims_against_source_rejects_contradiction", validated)

    assert validated[0].is_factual is True
    assert validated[1].is_factual is False, "claim mâu thuẫn với nguồn phải bị loại"


def test_factory_defaults_to_rule_based():
    extractor = get_claim_extractor(mode="llm", llm_backend=None)
    assert isinstance(extractor, RuleBasedClaimExtractor), (
        "mode='llm' mà không có llm_backend phải tự rơi về rule_based, không được lỗi"
    )


if __name__ == "__main__":
    tests = [
        test_rule_based_basic_split,
        test_rule_based_leading_reference_merges_with_previous,
        test_rule_based_question_filtered,
        test_llm_extractor_parses_valid_json,
        test_llm_extractor_falls_back_on_invalid_json,
        test_llm_extractor_falls_back_on_backend_error,
        test_validate_claims_against_source_rejects_contradiction,
        test_factory_defaults_to_rule_based,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"\n❌ FAILED: {t.__name__} — {e}")
    print(f"\n{'='*50}\n{passed}/{len(tests)} test PASSED\n{'='*50}")
