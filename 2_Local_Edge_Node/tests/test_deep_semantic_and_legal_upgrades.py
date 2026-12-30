# -*- coding: utf-8 -*-
r"""
Unit & Counterfactual Twin Benchmark Suite for Deep Semantic & Legal Verification Upgrades
Thesis: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"

Tests the 4 groups of deep academic upgrades:
1. Deep Contextual Cherry-Picking & Natural Logic Calculus:
   - Quantifier Monotonicity Inflation (∃ -> ∀) [MacCartney & Manning, COLING 2008]
   - Deontic Modality Escalation (◇ -> □) [Von Wright 1951; Chalkidis et al., AI & Law 2023]
   - Exception Clause Erasure (R \ E -> R) [Shuster et al., EMNLP 2021 - CLIFF]
2. High-Precision Grounding for Simple News:
   - 5W1H Local Proximity Entity-Attribute Binding (Entity-Number Swapping) [Fabbri et al., NAACL 2022 - QAFactEval; Min et al., EMNLP 2023 - FActScore]
   - Cross-Tier Shannon Source Diversity Entropy Bonus H(D)
3. Deep Legal News & Normative Reasoning (News of Laws):
   - 4-State Legal Lifecycle State Machine (PROPOSED vs. IN_FORCE) [Chalkidis et al., AI & Law 2023]
   - Multi-Bracket Quantitative Violation Matrix (Speeding & Alcohol Concentration Tiers)
4. Minimal-Edit Counterfactual Twin Evaluation (Pairwise Contrast Consistency PCC = 100%):
   - 6 Counterfactual Twin Pairs (12 claims: 6 faithful, 6 minimally perturbed hallucinations) [Gardner et al., EMNLP 2020]
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from nlp_engine.news_contrast import (
    check_quantifier_monotonicity_inflation,
    check_deontic_modality_escalation,
    check_exception_clause_erasure,
    check_local_entity_number_binding,
    compute_source_ecosystem_entropy,
    claims_news_contradiction,
    summarize_news_correction,
)
from nlp_engine.legal_contrast import (
    check_legal_lifecycle_state,
    check_violation_bracket_mismatch,
    claims_legal_contradiction,
    summarize_legal_correction,
)


def test_1_quantifier_monotonicity_inflation():
    ev = (
        "Bộ Giáo dục và Đào tạo cho biết chương trình dạy tiếng Anh như ngôn ngữ thứ hai "
        "hiện mới chỉ triển khai thí điểm tại một số trường đại học và trường trung học trọng điểm."
    )
    claim_bad = (
        "Bộ Giáo dục và Đào tạo đã triển khai chương trình dạy tiếng Anh như ngôn ngữ thứ hai "
        "tại tất cả các trường trên toàn quốc không ngoại lệ."
    )
    claim_good = (
        "Chương trình dạy tiếng Anh như ngôn ngữ thứ hai hiện mới được triển khai thí điểm "
        "tại một số trường trọng điểm."
    )

    res_bad = check_quantifier_monotonicity_inflation(ev, claim_bad)
    res_good = check_quantifier_monotonicity_inflation(ev, claim_good)
    assert res_bad is not None and res_bad["is_inflation"], "Should catch quantifier inflation (∃ -> ∀)"
    assert res_good is None, "Faithful existential claim should not trigger quantifier inflation"
    assert claims_news_contradiction(ev, claim_bad) is True
    assert claims_news_contradiction(ev, claim_good) is False
    summary = summarize_news_correction(claim_bad, [ev])
    assert summary and "lượng từ" in summary.lower()


def test_2_deontic_modality_escalation():
    ev = (
        "Sở Giáo dục và Đào tạo hướng dẫn các trường khuyến khích học sinh tham gia câu lạc bộ ngoại khóa "
        "trên tinh thần tự nguyện, hiện đang lấy ý kiến phụ huynh."
    )
    claim_bad = (
        "Sở Giáo dục và Đào tạo quy định bắt buộc học sinh phải tham gia câu lạc bộ ngoại khóa, "
        "nếu không sẽ bị xử phạt kỷ luật."
    )
    claim_good = (
        "Sở Giáo dục và Đào tạo khuyến khích học sinh tham gia câu lạc bộ ngoại khóa trên tinh thần tự nguyện."
    )

    res_bad = check_deontic_modality_escalation(ev, claim_bad)
    res_good = check_deontic_modality_escalation(ev, claim_good)
    assert res_bad is not None and res_bad["is_escalation"], "Should catch deontic escalation (◇ -> □)"
    assert res_good is None, "Faithful permissive claim should pass"
    assert claims_news_contradiction(ev, claim_bad) is True
    assert claims_news_contradiction(ev, claim_good) is False
    summary = summarize_news_correction(claim_bad, [ev])
    assert summary and ("modality" in summary.lower() or "mức" in summary.lower())


def test_3_exception_clause_erasure():
    ev = (
        "Chính sách miễn giảm toàn bộ học phí được áp dụng cho bậc phổ thông, "
        "trừ trường hợp học sinh đang theo học tại các cơ sở giáo dục ngoài công lập và trường tư thục."
    )
    claim_bad = (
        "Chính sách miễn giảm toàn bộ học phí được áp dụng cho tất cả học sinh trên toàn quốc không ngoại lệ."
    )
    claim_good = (
        "Chính sách miễn giảm toàn bộ học phí được áp dụng cho bậc phổ thông, trừ trường hợp học sinh trường tư thục."
    )

    res_bad = check_exception_clause_erasure(ev, claim_bad)
    res_good = check_exception_clause_erasure(ev, claim_good)
    assert res_bad is not None and res_bad["is_exception_erasure"], "Should catch exception clause erasure (R \\ E -> R)"
    assert res_good is None, "Claim preserving exception clause should pass"
    assert claims_news_contradiction(ev, claim_bad) is True
    assert claims_news_contradiction(ev, claim_good) is False
    summary = summarize_news_correction(claim_bad, [ev])
    assert summary and "ngoại lệ" in summary.lower()


def test_4_5w1h_local_entity_number_binding_and_entropy():
    ev = (
        "Liên Bộ Công Thương - Tài chính điều chỉnh giá xăng dầu: giá xăng E5 RON 92 là 19.260 đồng/lít, "
        "trong khi giá xăng RON 95 là 20.500 đồng/lít."
    )
    # Swapped prices between E5 RON 92 and RON 95! Both numbers (19.260 and 20.500) exist in the sentence!
    claim_swapped = (
        "Sau kỳ điều hành, giá xăng E5 RON 92 là 20.500 đồng/lít và giá xăng RON 95 là 19.260 đồng/lít."
    )
    claim_faithful = (
        "Sau kỳ điều hành, giá xăng E5 RON 92 là 19.260 đồng/lít và giá xăng RON 95 là 20.500 đồng/lít."
    )

    res_swapped = check_local_entity_number_binding(ev, claim_swapped)
    res_faithful = check_local_entity_number_binding(ev, claim_faithful)
    assert res_swapped is True, "Should catch swapped entity-number binding"
    assert res_faithful is False, "Faithful entity-number binding should return False (ENTAILMENT)"
    assert claims_news_contradiction(ev, claim_swapped) is True
    assert claims_news_contradiction(ev, claim_faithful) is False

    # Test Cross-Tier Shannon Source Diversity Entropy Bonus
    ent_diverse = compute_source_ecosystem_entropy(["C1", "C1", "C2", "C3"], 4)
    ent_monoculture = compute_source_ecosystem_entropy(["C3", "C3", "C3"], 1)
    assert ent_diverse["is_cross_tier_verified"] is True
    assert ent_diverse["confidence_bonus"] >= 0.08
    assert ent_monoculture["is_cross_tier_verified"] is False
    assert ent_monoculture["confidence_bonus"] == 0.0


def test_5_legal_lifecycle_state_machine():
    ev = (
        "Bộ Công an đang xây dựng dự thảo Nghị định lấy ý kiến nhân dân, trong đó đề xuất tăng mức phạt "
        "đối với hành vi dùng điện thoại khi lái xe máy lên 4 đến 6 triệu đồng."
    )
    claim_bad = (
        "Quy định mới đã chính thức áp dụng và có hiệu lực thi hành mức phạt từ 4 đến 6 triệu đồng "
        "đối với hành vi dùng điện thoại khi lái xe máy."
    )
    claim_good = (
        "Bộ Công an mới chỉ đề xuất trong dự thảo việc tăng mức phạt dùng điện thoại khi lái xe máy lên 4 đến 6 triệu đồng."
    )

    res_bad = check_legal_lifecycle_state(ev, claim_bad)
    res_good = check_legal_lifecycle_state(ev, claim_good)
    assert res_bad is not None and res_bad["is_mismatch"], "Should catch PROPOSED vs IN_FORCE lifecycle mismatch"
    assert res_good is None, "Faithful draft/proposal claim should pass"
    assert claims_legal_contradiction(ev, claim_bad) is True
    assert claims_legal_contradiction(ev, claim_good) is False
    summary = summarize_legal_correction(claim_bad, [ev])
    assert summary and "Hiệu lực Pháp lý" in summary


def test_6_multi_bracket_violation_matrix():
    ev = (
        "Theo Nghị định 168/2024/NĐ-CP đối với người điều khiển xe ô tô chạy quá tốc độ quy định: "
        "chạy quá tốc độ từ 05 km/h đến dưới 10 km/h bị phạt tiền từ 800.000 đồng đến 1.000.000 đồng; "
        "chạy quá tốc độ trên 35 km/h bị phạt tiền từ 12.000.000 đồng đến 14.000.000 đồng."
    )
    # Claim binds the 12-14M fine (which belongs to >35 km/h) to the 5-10 km/h bracket!
    claim_bad = (
        "Theo Nghị định 168/2024/NĐ-CP, người lái xe ô tô chạy quá tốc độ từ 05 km/h đến dưới 10 km/h "
        "bị phạt tiền từ 12.000.000 đồng đến 14.000.000 đồng."
    )
    claim_good = (
        "Theo Nghị định 168/2024/NĐ-CP, người lái xe ô tô chạy quá tốc độ từ 05 km/h đến dưới 10 km/h "
        "bị phạt tiền từ 800.000 đồng đến 1.000.000 đồng."
    )

    res_bad = check_violation_bracket_mismatch(ev, claim_bad)
    res_good = check_violation_bracket_mismatch(ev, claim_good)
    assert res_bad is True, "Should catch cross-bracket fine mismatch"
    assert res_good is False, "Correct bracket fine should return False (ENTAILMENT)"
    assert claims_legal_contradiction(ev, claim_bad) is True
    assert claims_legal_contradiction(ev, claim_good) is False
    summary = summarize_legal_correction(claim_bad, [ev])
    assert summary and "Khung Vi phạm" in summary


def test_7_counterfactual_twin_suite_pcc():
    """
    Minimal-Edit Counterfactual Twin Evaluation (Gardner et al., EMNLP 2020)
    Evaluates Pairwise Contrast Consistency (PCC) across 6 twin pairs (12 claims total).
    A twin pair is consistent ONLY IF BOTH the faithful twin passes AND the minimally-edited twin is flagged.
    """
    twin_pairs = [
        {
            "id": "TWIN-1 (Quantifier Monotonicity: ∃ -> ∀)",
            "domain": "news",
            "ev": "Bộ GD&ĐT triển khai thí điểm mô hình trường học số tại một số địa phương có điều kiện.",
            "faithful": "Mô hình trường học số hiện mới được triển khai thí điểm tại một số địa phương.",
            "perturbed": "Mô hình trường học số đã được triển khai đồng loạt tại tất cả các trường trên toàn quốc.",
        },
        {
            "id": "TWIN-2 (Deontic Modality: ◇ -> □)",
            "domain": "news",
            "ev": "Bộ Y tế khuyến khích người dân đeo khẩu trang tại nơi đông người trên tinh thần tự nguyện.",
            "faithful": "Bộ Y tế khuyến khích người dân đeo khẩu trang tại nơi đông người trên tinh thần tự nguyện.",
            "perturbed": "Bộ Y tế quy định bắt buộc người dân phải đeo khẩu trang tại nơi đông người, ai vi phạm sẽ bị xử phạt.",
        },
        {
            "id": "TWIN-3 (Exception Clause Erasure: R \\ E -> R)",
            "domain": "news",
            "ev": "Quy định cấm xe tải trọng lớn đi vào nội đô ban ngày, trừ trường hợp xe ưu tiên và xe chở hàng thiết yếu.",
            "faithful": "Xe tải trọng lớn bị cấm vào nội đô ban ngày, trừ trường hợp xe ưu tiên và xe chở hàng thiết yếu.",
            "perturbed": "Quy định cấm xe tải trọng lớn đi vào nội đô ban ngày áp dụng cho tất cả các phương tiện không ngoại lệ.",
        },
        {
            "id": "TWIN-4 (5W1H Local Entity-Number Swapping)",
            "domain": "news",
            "ev": "Trong kỳ điều hành hôm nay, giá xăng E5 RON 92 là 19.260 đồng/lít và xăng RON 95 là 20.500 đồng/lít.",
            "faithful": "Giá xăng E5 RON 92 là 19.260 đồng/lít, còn giá xăng RON 95 là 20.500 đồng/lít.",
            "perturbed": "Giá xăng E5 RON 92 là 20.500 đồng/lít, còn giá xăng RON 95 là 19.260 đồng/lít.",
        },
        {
            "id": "TWIN-5 (Legal Lifecycle State: PROPOSED -> IN_FORCE)",
            "domain": "law",
            "ev": "Bộ Tài chính đang lấy ý kiến dự thảo đề xuất giảm 2% thuế giá trị gia tăng trong 6 tháng đầu năm.",
            "faithful": "Bộ Tài chính đang lấy ý kiến dự thảo đề xuất giảm 2% thuế giá trị gia tăng.",
            "perturbed": "Quy định giảm 2% thuế giá trị gia tăng đã chính thức áp dụng và có hiệu lực thi hành.",
        },
        {
            "id": "TWIN-6 (Multi-Bracket Legal Fine Cross-Assignment)",
            "domain": "law",
            "ev": "Người điều khiển ô tô chạy quá tốc độ từ 05 km/h đến dưới 10 km/h phạt từ 800.000 đồng đến 1.000.000 đồng; chạy quá tốc độ trên 35 km/h phạt từ 12.000.000 đồng đến 14.000.000 đồng.",
            "faithful": "Ô tô chạy quá tốc độ từ 05 km/h đến dưới 10 km/h bị phạt từ 800.000 đồng đến 1.000.000 đồng.",
            "perturbed": "Ô tô chạy quá tốc độ từ 05 km/h đến dưới 10 km/h bị phạt từ 12.000.000 đồng đến 14.000.000 đồng.",
        },
    ]

    consistent_pairs = 0
    correct_claims = 0
    for pair in twin_pairs:
        fn = claims_news_contradiction if pair["domain"] == "news" else claims_legal_contradiction
        faithful_contradicts = fn(pair["ev"], pair["faithful"])
        perturbed_contradicts = fn(pair["ev"], pair["perturbed"])
        if not faithful_contradicts:
            correct_claims += 1
        if perturbed_contradicts:
            correct_claims += 1
        pair_ok = (not faithful_contradicts) and perturbed_contradicts
        assert pair_ok, f"Failed Counterfactual Twin Pair: {pair['id']} (faithful={faithful_contradicts}, perturbed={perturbed_contradicts})"
        consistent_pairs += 1

    pcc = consistent_pairs / len(twin_pairs)
    assert pcc == 1.0, f"Expected PCC = 100%, got {pcc*100:.1f}%"
    assert correct_claims == 12


if __name__ == "__main__":
    test_1_quantifier_monotonicity_inflation()
    test_2_deontic_modality_escalation()
    test_3_exception_clause_erasure()
    test_4_5w1h_local_entity_number_binding_and_entropy()
    test_5_legal_lifecycle_state_machine()
    test_6_multi_bracket_violation_matrix()
    test_7_counterfactual_twin_suite_pcc()
    print("ALL 7 DEEP SEMANTIC, LEGAL & COUNTERFACTUAL TWIN SUITES (12/12 CLAIMS, PCC = 100.0%) PASSED!")
