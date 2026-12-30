# -*- coding: utf-8 -*-
"""
Unit Test Suite for Vietnamese 4-Level Hierarchical & 10-Slot Linguistic Micro-Decomposer
Thesis: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from nlp_engine.vn_hierarchical_decomposer import (
    parse_vietnamese_sentence_structure,
    split_into_atomic_propositions,
    classify_vn_subdomain,
    verify_vietnamese_micro_slots,
    decompose_and_pinpoint_vietnamese_claim,
    check_circumstantial_context_shift,
)


def test_level_0_vietnamese_syntax_parser():
    s = "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy vượt đèn đỏ đã chính thức bị phạt từ 4 đến 6 triệu đồng."
    parsed = parse_vietnamese_sentence_structure(s)
    assert parsed["adjunct"] == "Theo Nghị định 168/2024/NĐ-CP"
    assert parsed["subject"] == "người điều khiển xe máy vượt đèn đỏ"
    assert parsed["pre_verbal_adverb"] == "đã chính thức"
    assert parsed["predicate"].startswith("đã chính thức bị phạt")


def test_level_1_compound_proposition_splitting():
    ev = (
        "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy vượt đèn đỏ bị phạt tiền "
        "từ 4.000.000 đồng đến 6.000.000 đồng và bị trừ 04 điểm giấy phép lái xe."
    )
    compound_claim = (
        "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy vượt đèn đỏ bị phạt từ 4 đến 6 triệu đồng, "
        "đồng thời bị tịch thu phương tiện ngay lập tức."
    )
    res = decompose_and_pinpoint_vietnamese_claim(ev, compound_claim)
    assert res["num_propositions"] == 2
    assert res["overall_hallucinated"] is True
    # Proposition 1 is VALID (0 failed slots out of 10)
    p1 = res["propositions"][0]
    assert p1["micro_slot_verification"]["is_hallucinated"] is False
    assert p1["micro_slot_verification"]["passed_slots_count"] == 10
    # Proposition 2 is HALLUCINATED specifically at SLOT_1_HAN_VIET_TERMINOLOGY ('tịch thu phương tiện')
    p2 = res["propositions"][1]
    assert p2["micro_slot_verification"]["is_hallucinated"] is True
    assert "SLOT_1_HAN_VIET_TERMINOLOGY" in p2["micro_slot_verification"]["failed_slots"]
    assert p2["micro_slot_verification"]["slots_detail"]["SLOT_1_HAN_VIET_TERMINOLOGY"]["hallucinated_span"] == "tịch thu phương tiện"


def test_level_2_3_vn_party_state_subdomain_routing():
    c_party = "Bộ Chính trị ban hành Nghị quyết về tinh gọn bộ máy và sáp nhập đơn vị hành chính cấp xã."
    sub_party = classify_vn_subdomain(c_party)
    assert sub_party["subdomain_id"] == "VN_News.Party_State_Resolution"
    assert "nhandan.vn" in sub_party["official_party_state_sources"]
    assert "tapchicongsan.org.vn" in sub_party["official_party_state_sources"]
    assert "chinhphu.vn" in sub_party["official_party_state_sources"]

    c_vneid = "Công dân tích hợp thẻ căn cước và giấy phép lái xe trên ứng dụng định danh điện tử VNeID theo Đề án 06."
    sub_vneid = classify_vn_subdomain(c_vneid)
    assert sub_vneid["subdomain_id"] == "VN_News.Citizen_VNeID_PublicService"
    assert "mps.gov.vn" in sub_vneid["official_party_state_sources"]
    assert "dichvucong.gov.vn" in sub_vneid["official_party_state_sources"]


def test_level_4_all_10_vietnamese_linguistic_micro_slots():
    # Slot 1: Sino-Vietnamese Minimal Pair: 'giảm / gia hạn' vs 'miễn toàn bộ'
    ev1 = "Chính phủ ban hành Nghị định gia hạn nộp thuế và giảm học phí cho một số nhóm đối tượng khó khăn."
    cl1 = "Chính phủ quyết định miễn toàn bộ thuế và học phí."
    r1 = verify_vietnamese_micro_slots(ev1, cl1)
    assert r1["is_hallucinated"] is True
    assert "SLOT_1_HAN_VIET_TERMINOLOGY" in r1["failed_slots"]

    # Slot 2: Vietnamese Modal & Presuppositional Particle: 'mới chỉ / thí điểm' vs 'đã đồng loạt'
    ev2 = "Bộ Giáo dục mới chỉ triển khai thí điểm mô hình trường học số tại một số địa phương."
    cl2 = "Bộ Giáo dục đã đồng loạt triển khai mô hình trường học số tại tất cả các trường trên toàn quốc."
    r2 = verify_vietnamese_micro_slots(ev2, cl2)
    assert r2["is_hallucinated"] is True
    assert "SLOT_2_MODAL_ASPECT_PARTICLE" in r2["failed_slots"]

    # Slot 3: Vietnamese Idiomatic Numerical Bound: 'kịch khung' (= max of range, not min or wrong number)
    ev3 = "Người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng."
    cl3_good = "Người đi xe máy vượt đèn đỏ bị phạt kịch khung là 6 triệu đồng."
    cl3_bad = "Người đi xe máy vượt đèn đỏ bị phạt kịch khung là 4 triệu đồng."
    r3_good = verify_vietnamese_micro_slots(ev3, cl3_good)
    r3_bad = verify_vietnamese_micro_slots(ev3, cl3_bad)
    assert r3_good["is_hallucinated"] is False, "6M is indeed the 'kịch khung' (maximum) of [4M, 6M]"
    assert r3_bad["is_hallucinated"] is True
    assert "SLOT_3_IDIOMATIC_NUM_BOUND" in r3_bad["failed_slots"]

    # Slot 7: Confusable Vietnamese Domain Compounds ('điểm sàn' vs 'điểm chuẩn', 'lương cơ sở' vs 'lương tối thiểu vùng')
    ev7 = "Bộ Giáo dục và Đào tạo công bố điểm sàn xét tuyển khối ngành sức khỏe là 22,5 điểm."
    cl7 = "Bộ Giáo dục và Đào tạo công bố điểm chuẩn trúng tuyển chính thức khối ngành sức khỏe là 22,5 điểm."
    r7 = verify_vietnamese_micro_slots(ev7, cl7)
    assert r7["is_hallucinated"] is True
    assert "SLOT_7_CONFUSABLE_VN_COMPOUND" in r7["failed_slots"]
    assert r7["slots_detail"]["SLOT_7_CONFUSABLE_VN_COMPOUND"]["hallucinated_span"] == "điểm chuẩn"

    # Slot 8: Pragmatic Voice Polarity ('được' [+] vs 'bị / phải' [-])
    ev8 = "Trẻ em dưới 6 tuổi được cấp thẻ căn cước miễn phí khi làm thủ tục khai sinh."
    cl8 = "Trẻ em dưới 6 tuổi không được cấp thẻ căn cước khi làm thủ tục khai sinh."
    r8 = verify_vietnamese_micro_slots(ev8, cl8)
    assert r8["is_hallucinated"] is True
    assert "SLOT_8_PRAGMATIC_VOICE_DUOC_BI" in r8["failed_slots"]

    # Slot 9: Conjunctive ('và đồng thời') vs Alternative ('thay vì')
    ev9 = "Người vi phạm bị phạt tiền từ 4 đến 6 triệu đồng và đồng thời bị trừ 4 điểm giấy phép lái xe."
    cl9 = "Người vi phạm chỉ bị trừ 4 điểm giấy phép lái xe thay vì bị phạt tiền từ 4 đến 6 triệu đồng."
    r9 = verify_vietnamese_micro_slots(ev9, cl9)
    assert r9["is_hallucinated"] is True
    assert "SLOT_9_BOOLEAN_CONJUNCT_VS_REPLACE" in r9["failed_slots"]

    # Slot 10: Correlative Implication Direction ('Nếu đạt cực trị thì f'(x0)=0' -> 'Nếu f'(x0)=0 thì chắc chắn đạt cực trị')
    ev10 = "Định lý Fermat: Nếu hàm số y=f(x) đạt cực trị tại điểm x0 và có đạo hàm tại x0 thì f'(x0) = 0."
    cl10 = "Theo định lý giải tích, nếu f'(x0) = 0 thì hàm số chắc chắn đạt cực trị tại điểm x0."
    r10 = verify_vietnamese_micro_slots(ev10, cl10)
    assert r10["is_hallucinated"] is True
    assert "SLOT_10_CORRELATIVE_IMPLICATION_DIRECTION" in r10["failed_slots"]


def test_5d_circumstantial_context_shift():
    # 1. Lệch hoàn cảnh tình huống đặc biệt (gây tai nạn giao thông -> bình thường)
    ev_sit = "Người điều khiển xe máy đi không đúng làn đường nếu gây tai nạn giao thông sẽ bị phạt từ 10 đến 14 triệu đồng."
    cl_sit = "Người điều khiển xe máy đi không đúng làn đường bị phạt từ 10 đến 14 triệu đồng."
    res_sit = check_circumstantial_context_shift(ev_sit, cl_sit)
    assert res_sit is not None and res_sit["is_context_shift"] is True
    assert res_sit["shift_type"] == "SITUATIONAL_CIRCUMSTANCE_SHIFT"

    # 2. Lệch hoàn cảnh thẩm quyền phát ngôn (ý kiến cá nhân đại biểu -> quyết định chính thức của Chính phủ)
    ev_sp = "Tại phiên thảo luận tổ, một đại biểu đề xuất nghiên cứu rút ngắn thời gian học tiểu học xuống 4 năm."
    cl_sp = "Chính phủ chính thức quyết định rút ngắn thời gian học tiểu học xuống 4 năm."
    res_sp = check_circumstantial_context_shift(ev_sp, cl_sp)
    assert res_sp is not None and res_sp["is_context_shift"] is True
    assert res_sp["shift_type"] == "SPEAKER_AUTHORITY_SHIFT"


def test_dot_8_demonstrative_anaphora_resolution():
    """Kiểm tra giải quyết đồng tham chiếu chỉ định ('cơ quan này', 'mặt hàng này', 'các đối tượng trên')."""
    text = (
        "Bộ Giáo dục và Đào tạo vừa công bố phương án thi tốt nghiệp THPT năm 2026. "
        "Theo đó, cơ quan này quyết định giữ nguyên 4 môn thi bắt buộc và tự chọn."
    )
    props = split_into_atomic_propositions(text)
    assert len(props) == 2
    assert "Bộ Giáo dục và Đào tạo" in props[1], f"Expected anchor subject in prop 2, got: {props[1]}"
    assert "cơ quan này" not in props[1].lower()
    p2_syntax = parse_vietnamese_sentence_structure(props[1])
    assert p2_syntax["subject"] == "Bộ Giáo dục và Đào tạo"


def test_dot_8_canonical_unit_and_multiplier_equivalence():
    """Kiểm tra quy đổi đơn vị tương đương ('0,8 triệu' == '800 nghìn' == '800.000 đồng'; '1 năm' == '12 tháng') và bội số."""
    from nlp_engine.vn_hierarchical_decomposer import check_canonical_unit_equivalence

    ev = "Phạt tiền từ 800.000 đồng đến 1.000.000 đồng và tước giấy phép lái xe 12 tháng."
    cl_equiv = "Phạt tiền từ 0,8 triệu đồng đến 1 triệu đồng và tước giấy phép lái xe 1 năm."
    res_eq = check_canonical_unit_equivalence(ev, cl_equiv)
    assert res_eq["vnd_equivalent"] is True
    assert res_eq["months_equivalent"] is True
    assert res_eq["is_multiplier_mismatch"] is False

    # Kiểm tra bắt lỗi sai bội số từ vựng ('tăng gấp đôi' nhưng thực tế tăng gấp 4 lần từ 1 triệu lên 4 triệu)
    ev_mult = "Mức phạt tăng từ 1.000.000 đồng lên 4.000.000 đồng."
    cl_mult_bad = "Mức phạt tăng gấp đôi từ 1 triệu đồng lên 4 triệu đồng."
    res_mult = check_canonical_unit_equivalence(ev_mult, cl_mult_bad)
    assert res_mult["is_multiplier_mismatch"] is True


def test_dot_8_vietnamese_double_negation_and_modal_scope():
    """Kiểm tra giải tích phủ định kép (¬¬P ≡ +P) và bất đối xứng tầm phủ định tình thái (¬□P ≠ □¬P)."""
    from nlp_engine.vn_hierarchical_decomposer import resolve_vietnamese_double_negation

    # 1. Phủ định kép: 'không nằm ngoài diện được miễn học phí' ≡ 'được miễn học phí' (PASS Slot 8)
    ev_ben = "Học sinh tiểu học trường công lập được miễn học phí theo quy định hiện hành."
    cl_litotes = "Học sinh tiểu học trường công lập không nằm ngoài diện được miễn học phí theo quy định hiện hành."
    dn = resolve_vietnamese_double_negation(cl_litotes)
    assert dn["has_double_negation"] is True
    slot_res = verify_vietnamese_micro_slots(ev_ben, cl_litotes)
    assert slot_res["is_hallucinated"] is False, "Double negation meaning 'được miễn' must PASS Slot 8!"

    # 2. Đảo tầm phủ định tình thái: 'không bắt buộc' (¬□P) bị biến thành 'bắt buộc không được / nghiêm cấm' (□¬P)
    ev_opt = "Bộ Giáo dục khẳng định việc học phụ đạo buổi chiều là không bắt buộc đối với học sinh."
    cl_prohib = "Bộ Giáo dục khẳng định việc học phụ đạo buổi chiều là nghiêm cấm tuyệt đối không được tham gia đối với học sinh."
    slot_scope = verify_vietnamese_micro_slots(ev_opt, cl_prohib)
    assert slot_scope["is_hallucinated"] is True
    assert "SLOT_2_MODAL_ASPECT_PARTICLE" in slot_scope["failed_slots"]


def test_dot_8_end_to_end_news_and_law_verifier_integration():
    """Kiểm tra tích hợp End-to-End: NewsVerifier và LawVerifier bắt trực tiếp các Khe 7, 8, 9 và Khung Hoàn cảnh 5 Chiều."""
    from nlp_engine.news_contrast import claims_news_contradiction, summarize_news_correction
    from nlp_engine.legal_contrast import claims_legal_contradiction, summarize_legal_correction

    # NewsVerifier bắt trực tiếp Slot 7 ('điểm sàn' vs 'điểm chuẩn') và Khung hoàn cảnh 5 chiều
    ev_news = "Bộ Giáo dục và Đào tạo công bố điểm sàn xét tuyển khối ngành sức khỏe năm 2026 là 22,5 điểm."
    cl_news = "Bộ Giáo dục và Đào tạo công bố điểm chuẩn trúng tuyển chính thức khối ngành sức khỏe năm 2026 là 22,5 điểm."
    assert claims_news_contradiction(ev_news, cl_news) is True
    corr_news = summarize_news_correction(cl_news, [ev_news])
    assert "SLOT_7_CONFUSABLE_VN_COMPOUND" in corr_news

    # LawVerifier bắt trực tiếp Slot 9 ('và đồng thời' vs 'thay vì') và quy đổi đúng '800 nghìn - 1 triệu' == '800.000 - 1.000.000 đồng'
    ev_law = "Người điều khiển xe máy vi phạm bị phạt tiền từ 800.000 đồng đến 1.000.000 đồng và đồng thời bị trừ 2 điểm giấy phép lái xe."
    cl_law_bad = "Người điều khiển xe máy vi phạm chỉ bị trừ 2 điểm giấy phép lái xe thay vì bị phạt tiền từ 800.000 đồng đến 1.000.000 đồng."
    cl_law_good = "Người điều khiển xe máy vi phạm bị phạt tiền từ 0,8 triệu đến 1 triệu đồng."
    assert claims_legal_contradiction(ev_law, cl_law_bad) is True
    assert claims_legal_contradiction(ev_law, cl_law_good) is False
    corr_law = summarize_legal_correction(cl_law_bad, [ev_law])
    assert "SLOT_9_BOOLEAN_CONJUNCT_VS_REPLACE" in corr_law


if __name__ == "__main__":
    test_level_0_vietnamese_syntax_parser()
    test_level_1_compound_proposition_splitting()
    test_level_2_3_vn_party_state_subdomain_routing()
    test_level_4_all_10_vietnamese_linguistic_micro_slots()
    test_5d_circumstantial_context_shift()
    test_dot_8_demonstrative_anaphora_resolution()
    test_dot_8_canonical_unit_and_multiplier_equivalence()
    test_dot_8_vietnamese_double_negation_and_modal_scope()
    test_dot_8_end_to_end_news_and_law_verifier_integration()
    print("ALL 10 VIETNAMESE LINGUISTIC & LOGICAL MICRO-SLOT + 5D CONTEXT SHIFT + DOT 8 TESTS PASSED 100%!")
