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
Unit test cho luật ENTAILMENT trong TextbookVerifier.decide() — LỊCH SỬ ĐẦY ĐỦ
(2026-10-02, v1 -> v2). Xem CẬP NHẬT tương ứng trong configs/config.py (cạnh
TEXTBOOK_ENTAILMENT_MIN_SCORE) và trong textbook_verifier.py::decide().

BỐI CẢNH LỖI THẬT (phát hiện qua evaluate_domain.py --domain textbook, 50 claim
trong textbook_eval.json): luật GỐC chỉ cần NLI gán nhãn ENTAILMENT (bất kể
điểm tin cậy bao nhiêu, kể cả 51%) là đủ để CONFIRMED_TRUE ngay, trong khi
CONTRADICTION phải đạt FACT_CONTRADICTION_THRESHOLD (85%) mới được
CONFIRMED_FALSE. Kết quả thật trên máy: 20/20 claim SAI (đổi 1 dấu/1 từ trong
công thức đúng, vd "tổng" -> "hiệu", "-4ac" -> "+4ac") đều bị chấm
CONFIRMED_TRUE.

v1 (ĐÃ GỠ): thêm ngưỡng tin cậy tối thiểu cho ENTAILMENT (= 0.85). Khi ĐO LẠI
THẬT bằng đúng bộ 50 claim: coverage sụp 96% -> 30%, nhưng recall trên claim
SAI VẪN 0% (confusion matrix [[5,0],[10,0]]) -- chứng minh đây KHÔNG phải vấn
đề hiệu chỉnh ngưỡng (NLI tổng quát có thể sai với độ tin cậy CAO trên câu gần
giống hệt nhau — xem Glockner et al. 2018 ACL, Naik et al. 2018 COLING, trích
đầy đủ trong textbook_verifier.py). Do đó v1 đã bị GỠ.

v2 (HIỆN TẠI, test này xác nhận): luật ENTAILMENT quay lại NGUYÊN BẢN (không
đòi điểm tối thiểu) -- vì ngưỡng không giúp gì. Việc BẮT các claim đổi dấu
công thức giờ do formula_equivalence.claims_formula_contradiction() đảm nhiệm,
MỘT TÍN HIỆU KHÁC, ƯU TIÊN CAO HƠN cả ENTAILMENT -- xem
test_textbook_symbolic_override.py để kiểm tra riêng tín hiệu đó.

Test này CHỈ xác nhận lại ĐÚNG hành vi NLI-only (không có tín hiệu symbolic)
bằng MatchResult giả lập trực tiếp -- KHÔNG cần model NLI thật, không cần
formula_equivalence (symbolic_contradiction=None mặc định).
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

import tempfile

from nlp_engine.base_verifier import Evidence, MatchResult
from nlp_engine.textbook_verifier import TextbookVerifier
import configs.config as config


def _ev(tier=1):
    return Evidence(text="...", source_url=None, tier=tier, origin="textbook_corpus",
                     extra={"textbook_name": "Toán 10"})


tv = TextbookVerifier(tempfile.NamedTemporaryFile(suffix=".db", delete=False).name)

# v2: TextbookVerifier KHÔNG còn có thuộc tính entailment_min_score nữa (đã gỡ
# khỏi __init__ cùng với việc gỡ import TEXTBOOK_ENTAILMENT_MIN_SCORE) -- hằng
# số vẫn còn trong config.py để lưu lịch sử nhưng không được dùng ở đây nữa.
assert not hasattr(tv, "entailment_min_score"), (
    "v2 da go nguong nay khoi TextbookVerifier -- neu thuoc tinh con ton tai "
    "tuc la revert chua hoan tat"
)
assert hasattr(config, "TEXTBOOK_ENTAILMENT_MIN_SCORE"), (
    "hang so van phai con trong config.py de luu lich su thu nghiem, khong duoc xoa"
)

print("0. entailment_min_score da duoc go khoi TextbookVerifier (config giu lich su): OK")

# ============================================================
# 1. ENTAILMENT điểm THẤP, KHÔNG có tín hiệu symbolic nào -> quay lại luật GỐC:
#    CONFIRMED_TRUE bất kể điểm bao nhiêu (v1 từng chặn case này, giờ đã bỏ).
# ============================================================
m_low = MatchResult(evidence=_ev(), nli_label="ENTAILMENT", nli_score=0.6, relevance_score=0.9)
r1 = tv.decide("claim giả định", [m_low])
assert r1.verdict == "CONFIRMED_TRUE", (
    f"v2: ENTAILMENT diem thap (0.6) phai du de CONFIRMED_TRUE nhu luat GOC "
    f"(nguong v1 da bi go vi khong hieu qua) -- duoc {r1.verdict}"
)

print("1. ENTAILMENT điểm thấp (0.6), không symbolic -> CONFIRMED_TRUE (luật gốc, v1 đã gỡ): OK")

# ============================================================
# 2. ENTAILMENT điểm CAO -> vẫn CONFIRMED_TRUE như cũ (không đổi gì)
# ============================================================
m_high = MatchResult(evidence=_ev(), nli_label="ENTAILMENT", nli_score=0.9, relevance_score=0.9)
r2 = tv.decide("claim giả định", [m_high])
assert r2.verdict == "CONFIRMED_TRUE", f"ENTAILMENT diem cao (0.9) van phai CONFIRMED_TRUE, duoc {r2.verdict}"

print("2. ENTAILMENT điểm cao (0.9) vẫn CONFIRMED_TRUE: OK")

# ============================================================
# 3. CONTRADICTION mạnh -> vẫn CONFIRMED_FALSE như cũ (nhánh này không đổi qua
#    cả v1 lẫn v2)
# ============================================================
m_contra = MatchResult(evidence=_ev(), nli_label="CONTRADICTION", nli_score=0.9, relevance_score=0.9)
r3 = tv.decide("claim giả định", [m_contra])
assert r3.verdict == "CONFIRMED_FALSE", f"CONTRADICTION manh (0.9) van phai CONFIRMED_FALSE, duoc {r3.verdict}"

print("3. CONTRADICTION mạnh (0.9) vẫn CONFIRMED_FALSE (nhánh không đổi): OK")

print("\n" + "=" * 70)
print("TAT CA UNIT TEST (v2) PASSED")
print("LUU Y: day moi xac nhan luat ENTAILMENT thuan NLI (khong co tin hieu")
print("symbolic) da quay lai dung luat GOC. Tin hieu symbolic moi (uu tien cao")
print("hon) duoc test rieng trong test_textbook_symbolic_override.py. VAN BAT")
print("BUOC phai chay lai that:")
print("  python evaluate_domain.py --domain textbook")
print("(dung bo 50 claim da co trong textbook_eval.json) de co bang chung thuc")
print("nghiem accuracy/recall thuc te sau khi gop ca 2 thay doi, khong chi doc")
print("code la du.")
print("=" * 70)
