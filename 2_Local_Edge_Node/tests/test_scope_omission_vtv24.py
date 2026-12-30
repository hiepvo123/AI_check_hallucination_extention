"""
Unit test kiem chung Thuat toan Cat xen Dieu kien (Scope-Omission Algorithm)
Theo paper: CLIFF (Shuster et al., EMNLP 2021)
Case study thuc te: VTV24 - Hoc thac si chinh quy co bi cam di lam toan thoi gian?
"""
import sys
import os
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), '..')))

from nlp_engine.news_contrast import check_scope_condition_omission, summarize_news_correction

def test_vtv24_cherry_picking_case():
    evidence_text = (
        "Quy định trong dự thảo chỉ áp dụng đối với nhóm học viên thuộc diện "
        "hưởng học bổng của Chính phủ theo Nghị định 179, không phải tất cả học viên thạc sĩ chính quy."
    )
    cherry_picked_claim = "Bộ Giáo dục và Đào tạo đề xuất học thạc sĩ chính quy thì không được đi làm toàn thời gian."
    
    res = check_scope_condition_omission(evidence_text, cherry_picked_claim)
    assert res is not None, "Phải phát hiện được việc cắt xén điều kiện"
    assert res["is_omission"] is True
    assert res["condition_loss"] >= 0.80, f"Condition loss phải cao (thực tế: {res['condition_loss']})"
    assert res["verdict"] == "CHERRY_PICKING_OUT_OF_CONTEXT"
    
    callout = summarize_news_correction(cherry_picked_claim, [evidence_text])
    assert "CLIFF Out-of-Context" in callout or "Thất thoát điều kiện" in callout
    print("✅ TEST PASSED: Bắt chính xác lỗi cắt ghép ngữ cảnh VTV24!")
    print("   - Condition Loss Ratio:", f"{res['condition_loss'] * 100:.1f}%")
    print("   - Evidence Conditions:", res["evidence_conditions"])
    print("   - Claim Conditions:", res["claim_conditions"])
    print("   - Generated Callout:", callout)

if __name__ == "__main__":
    test_vtv24_cherry_picking_case()
