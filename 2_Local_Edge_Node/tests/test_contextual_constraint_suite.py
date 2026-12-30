"""
Interactive Test Suite cho Ly thuyet Tap hop Rang buoc Ngu canh (Contextual Constraint Set)
Thu nghiem 5 ca phuc tap:
1. VTV24 Case: Thac si chinh quy bi cam di lam (cat xen dieu kien hoc bong ND 179).
2. Thue TNCN: Giam thue chi ap dung cho nguoi co nguoi phu thuoc (tin don: giam thue cho tat ca).
3. Giao duc: Mien hoc phi chi ap dung cho hoc sinh vung sau vung xa (tin don: mien hoc phi toan quoc).
4. Doan dung day du (Ground Truth): Cau co kem theo day du dieu kien rang buoc (Condition Loss = 0%).
5. Cau hoan toan khong co dieu kien (Neutral/General Statement).
"""
import sys
import os
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), '..')))

from nlp_engine.news_contrast import extract_scope_conditions, compute_condition_loss, check_scope_condition_omission, summarize_news_correction

TEST_CASES = [
    {
        "id": "CASE_1_VTV24_THAC_SI",
        "name": "Case 1: VTV24 - Thạc sĩ chính quy cấm đi làm (Cắt xén 100% điều kiện)",
        "evidence": "Theo Bộ GD&ĐT và Nghị định 179: Quy định cấm làm việc toàn thời gian chỉ áp dụng đối với học viên thuộc diện hưởng học bổng ngân sách nhà nước.",
        "claim": "Bộ GD&ĐT đề xuất học thạc sĩ chính quy thì không được đi làm toàn thời gian.",
        "expected_omission": True
    },
    {
        "id": "CASE_2_THUE_TNCN",
        "name": "Case 2: Thuế TNCN - Giảm thuế chỉ áp dụng khi có người phụ thuộc (Bỏ bớt điều kiện)",
        "evidence": "Chính sách giảm trừ gia cảnh chỉ áp dụng đối với người nộp thuế có người phụ thuộc theo quy định tại Luật Thuế TNCN.",
        "claim": "Tất cả người đi làm đều không được tính thuế TNCN từ tháng tới.",
        "expected_omission": True
    },
    {
        "id": "CASE_3_MIEN_HOC_PHI",
        "name": "Case 3: Giáo dục - Miễn học phí vùng khó khăn (Bị thổi phồng thành toàn quốc)",
        "evidence": "Nghị quyết nêu rõ việc miễn học phí chỉ áp dụng cho học sinh thuộc diện hộ nghèo ở vùng sâu vùng xa.",
        "claim": "Học sinh tất cả các cấp phải được miễn học phí hoàn toàn.",
        "expected_omission": True
    },
    {
        "id": "CASE_4_DAY_DU_DIEU_KIEN",
        "name": "Case 4: Phát biểu đầy đủ điều kiện (Giữ nguyên ngữ cảnh - Không cắt xén)",
        "evidence": "Quy định cấm đi làm chỉ áp dụng đối với học viên nhận học bổng ngân sách theo Nghị định 179.",
        "claim": "Học viên nhận học bổng ngân sách theo Nghị định 179 không được đi làm toàn thời gian.",
        "expected_omission": False
    },
    {
        "id": "CASE_5_TIN_CHUNG",
        "name": "Case 5: Thông tin phổ quát không chứa điều kiện ràng buộc",
        "evidence": "Hà Nội là thủ đô của nước Cộng hòa Xã hội Chủ nghĩa Việt Nam.",
        "claim": "Hà Nội là thủ đô của Việt Nam.",
        "expected_omission": False
    }
]

def run_contextual_constraint_test():
    print("=" * 80)
    print("🧪 KIỂM THỬ LÝ THUYẾT TẬP HỢP RÀNG BUỘC NGỮ CẢNH (CONTEXTUAL CONSTRAINT SET)")
    print("=" * 80)
    
    passed_count = 0
    
    for case in TEST_CASES:
        print(f"\n▶ [{case['id']}] {case['name']}")
        print(f"   [Tài liệu gốc (Evidence)]: \"{case['evidence']}\"")
        print(f"   [Khẳng định AI (Claim)]:   \"{case['claim']}\"")
        
        ev_cond = extract_scope_conditions(case["evidence"])
        cl_cond = extract_scope_conditions(case["claim"])
        res = check_scope_condition_omission(case["evidence"], case["claim"])
        
        is_omission = res["is_omission"] if res else False
        loss_pct = (res["condition_loss"] * 100) if res else 0.0
        
        print(f"   ⚙️  Tập điều kiện Evidence (Ω_E): {ev_cond}")
        print(f"   ⚙️  Tập điều kiện Claim    (Ω_C): {cl_cond}")
        print(f"   📉 Tỷ lệ thất thoát điều kiện (Loss): {loss_pct:.1f}%")
        print(f"   🏷️  Kết luận: {'⚠️ CẮT XÉN NGỮ CẢNH (CHERRY_PICKING)' if is_omission else '✅ ĐẦY ĐỦ / KHÔNG CẮT GHÉP'}")
        
        if is_omission:
            callout = summarize_news_correction(case["claim"], [case["evidence"]])
            print(f"   📢 Thông báo đính chính tự động: {callout}")
            
        if is_omission == case["expected_omission"]:
            print("   👉 KẾT QUẢ: [PASSED ✅]")
            passed_count += 1
        else:
            print("   👉 KẾT QUẢ: [FAILED ❌]")
            
    print("\n" + "=" * 80)
    print(f"TỔNG KẾT: Đạt {passed_count}/{len(TEST_CASES)} tests ({passed_count/len(TEST_CASES)*100:.1f}%)")
    print("=" * 80)

if __name__ == "__main__":
    run_contextual_constraint_test()

