"""
Unit test kiểm chứng TỔNG HỢP NÂNG CẤP 1 & 2:
- Nâng cấp 1: Dependency & POS Chunking Condition Extractor (bắt điều kiện ngữ pháp linh hoạt).
- Nâng cấp 2: Cross-Source Debunking Triangulation (Đồng thuận tam giác đạc đa nguồn toà soạn Tier 1/2).
"""
import sys
import os
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), '..')))

from nlp_engine.news_contrast import extract_scope_conditions, check_scope_condition_omission
from nlp_engine.base_verifier import Evidence, MatchResult
from nlp_engine.news_verifier import NewsVerifier

def test_combined_upgrade_1_and_2():
    print("=" * 65)
    print("KIỂM THỬ KẾT HỢP NÂNG CẤP 1 & 2 (CÚ PHÁP TIẾNG VIỆT + TAM GIÁC ĐẠC)")
    print("=" * 65)

    # 1. Test Nâng cấp 1: Trích xuất điều kiện bằng cú pháp ngữ pháp tự nhiên
    complex_text = "Học viên nhận học bổng ngân sách theo Nghị định 179 sẽ không được làm việc toàn thời gian."
    conditions = extract_scope_conditions(complex_text)
    print("\n[NÂNG CẤP 1] Trích xuất điều kiện cú pháp (POS & Patterns):")
    print("   - Text:", complex_text)
    print("   - Trích xuất được:", conditions)
    assert len(conditions) > 0, "Phải trích xuất được điều kiện qua cú pháp tiếng Việt"

    # 2. Test Nâng cấp 2: Tam giác đạc đa nguồn bác bỏ (Cross-Source Debunking Triangulation)
    claim = "Bộ GD&ĐT đề xuất học thạc sĩ chính quy thì không được đi làm toàn thời gian."
    
    # Giả lập 2 bằng chứng đính chính độc lập từ 2 toà soạn Tier 1/2 (VTV24 + Báo Chính Phủ)
    ev1 = Evidence(
        text="Theo VTV24 và Bộ GD&ĐT: Quy định cấm đi làm chỉ áp dụng đối với học viên nhận học bổng theo Nghị định 179, không phải tất cả học viên thạc sĩ.",
        source_url="https://vtv.vn/giao-duc/thac-si-chinh-quy.htm",
        tier=1,
        origin="news_search",
        domain_name="vtv.vn"
    )
    ev2 = Evidence(
        text="Cổng TTĐT Chính phủ làm rõ: Nội dung này chỉ áp dụng cho nhóm đối tượng được hưởng học bổng ngân sách theo quy định tại Nghị định 179.",
        source_url="https://baochinhphu.vn/thac-si-hoc-bong.htm",
        tier=1,
        origin="news_search",
        domain_name="baochinhphu.vn"
    )

    nv = NewsVerifier("2_Local_Edge_Node/local_database.db")
    # Thực hiện đối soát (Match - Nâng cấp 1)
    matches = nv.match(claim, [ev1, ev2])
    print("\n[MATCH RESULTS]:")
    for m in matches:
        print(f"   - {m.evidence.domain_name}: Label={m.nli_label}, Score={m.nli_score}")
        assert m.nli_label == "CONTRADICTION", "Cả 2 nguồn độc lập phải xác định là mâu thuẫn/cắt xén điều kiện"

    # Ra phán quyết đồng thuận (Decide - Nâng cấp 2)
    decision = nv.decide(claim, matches)
    print("\n[NÂNG CẤP 2] Phán quyết Tam giác đạc (Triangulation Consensus):")
    print(f"   - Verdict: {decision.verdict}")
    print(f"   - Confidence Percent: {decision.confidence_percent}%")
    print(f"   - Explanation Callout: {decision.explanation}")

    assert decision.verdict == "CONFIRMED_FALSE", "Phải kết luận dứt khoát là tin sai sự thật"
    assert decision.confidence_percent >= 98.0, f"Độ tin cậy tam giác đạc đa nguồn phải >= 98% (thực tế: {decision.confidence_percent}%)"
    print("\n✅ TẤT CẢ CÁC TEST ĐỀU ĐẠT CHUẨN XUẤT SẮC!")

if __name__ == "__main__":
    test_combined_upgrade_1_and_2()

