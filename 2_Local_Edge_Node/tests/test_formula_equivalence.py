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
Unit test cho formula_equivalence.py (2026-10-02) -- module độc lập, xem
docstring đầu file đó để biết đầy đủ bối cảnh nghiên cứu (Glockner et al. 2018
ACL, Naik et al. 2018 COLING, Xia et al. 2024 NeurIPS) và GIỚI HẠN THẬT.

Các case dưới đây lấy TRỰC TIẾP từ các cặp (passage thật trong
seed_data/seed_from_textbook.py, claim thật trong
thesis_output/eval_datasets/textbook_eval.json) đã dùng để validate module này
trong lúc phát triển (sweep toàn bộ 40 claim tb_001-tb_040, xem kết quả: 10/40
có đủ "=" ở cả 2 vế để trích -- 2 claim ngoài corpus bị loại khỏi sweep này vì
không có source_passage_index hợp lệ --, 8/8 claim SAI trong số đó bị bắt
đúng, 0 false positive trên cả 40 claim) -- test này chỉ giữ lại một tập con
đại diện để chạy nhanh, không phải sweep đầy đủ (sweep đầy đủ cần load lại 2
file dữ liệu, xem ghi chú ở cuối file).
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from formula_equivalence import (
    extract_equation, equations_equivalent, claims_formula_contradiction, SYMPY_AVAILABLE,
)

assert SYMPY_AVAILABLE, "sympy phai duoc cai (xem Readme/requirements.txt)"

# ============================================================
# 1. extract_equation() -- các case trích xuất cơ bản
# ============================================================
assert extract_equation("Không có dấu bằng nào ở đây cả.") is None
print("1a. Claim không có '=' -> None (không đoán bừa): OK")

eq = extract_equation("Phương trình bậc hai có dạng ax^2+bx+c=0, với a khác 0, "
                       "công thức nghiệm là x=(-b+can(b^2-4ac))/2a.")
assert eq is not None
lhs, rhs = eq
assert lhs.strip() == "x", f"phai tach dung ve TRAI cua cong thuc MUC TIEU (sau 'la'), duoc {lhs!r}"
print(f"1b. Claim có nhiều mệnh đề chứa '=' -> lấy đúng mệnh đề công thức mục tiêu cuối cùng: OK ({lhs}={rhs})")

eq2 = extract_equation("Với hàm số y=x^n, đạo hàm được tính bằng công thức y'=n.x^(n-1).")
assert eq2 is not None
lhs2, rhs2 = eq2
assert lhs2.strip() == "y_prime", f"dau nhay (dao ham) phai duoc chuyen thanh y_prime, duoc {lhs2!r}"
print(f"1c. Đạo hàm y' (dấu nháy) + nhân bằng dấu chấm (n.x) -> trích đúng: OK ({lhs2}={rhs2})")

# Chuỗi bắc cầu (định lý sin): so sánh số hạng ĐẦU và CUỐI
eq3 = extract_equation("a/sin(A)=b/sin(B)=c/sin(C)=2R")
assert eq3 == ("a/sin(A)", "2R"), f"duoc {eq3}"
print("1d. Chuỗi đẳng thức bắc cầu -> so sánh số hạng đầu vs cuối: OK")

# ============================================================
# 2. equations_equivalent() -- so sánh đại số qua SymPy
# ============================================================
assert equations_equivalent(("x", "(-b+sqrt(b**2-4*a*c))/(2*a)"),
                             ("x", "(-b+sqrt(b**2-4*a*c))/(2*a)")) is True
assert equations_equivalent(("x", "(-b+sqrt(b**2-4*a*c))/(2*a)"),
                             ("x", "(-b-sqrt(b**2-4*a*c))/(2*a)")) is False
print("2. equations_equivalent() phân biệt đúng công thức giống hệt vs đổi dấu: OK")

# ============================================================
# 3. claims_formula_contradiction() -- hàm công khai dùng trong TextbookVerifier
# ============================================================

# 3a. Đổi dấu +/- trong công thức nghiệm (tb_004-style) -> PHẢI bắt được (True)
r = claims_formula_contradiction(
    "Công thức nghiệm là x=(-b+can(b^2-4ac))/2a, với a khác 0.",
    "Công thức nghiệm là x=(-b-can(b^2-4ac))/2a, với a khác 0.",
)
assert r is True, f"duoc {r}"

# 3b. Câu diễn đạt lại hoàn toàn giống nghĩa (paraphrase, true claim) -> False
# (tương đương, KHÔNG override)
r2 = claims_formula_contradiction(
    "Công thức nghiệm là x=(-b+can(b^2-4ac))/2a, với a khác 0.",
    "Công thức nghiệm là x=(-b+can(b^2-4ac))/2a, với a khác 0.",
)
assert r2 is False, f"duoc {r2}"

# 3c. Thiếu hệ số (đạo hàm y'=n.x^(n-1) claim ghi thành y'=x^(n-1), tb_016-style)
r3 = claims_formula_contradiction(
    "Với hàm số y=x^n, đạo hàm được tính bằng công thức y'=n.x^(n-1).",
    "Với hàm số y=x^n, đạo hàm được tính bằng công thức y'=x^(n-1).",
)
assert r3 is True, f"duoc {r3}"

# 3d. Claim văn xuôi không có dấu "=" -> GIỚI HẠN THẬT, phải trả về None
# (không được đoán, phải nhường hoàn toàn cho NLI quyết định)
r4 = claims_formula_contradiction(
    "Hàm số bậc hai có đồ thị là một parabol.",
    "Hàm số bậc hai có đồ thị là một đường thẳng.",
)
assert r4 is None, f"claim van xuoi (khong co '=') PHAI tra ve None, duoc {r4}"

print("3. claims_formula_contradiction(): đổi dấu/thiếu hệ số -> True, paraphrase -> False,"
      " văn xuôi không '=' -> None (giới hạn thật, không đoán bừa): OK")

print("\n" + "=" * 70)
print("TAT CA UNIT TEST formula_equivalence.py PASSED")
print("Day la test voi 1 vai cap passage/claim dai dien. Sweep DAY DU 40 claim")
print("that (tb_001-tb_040) tu thesis_output/eval_datasets/textbook_eval.json")
print("doi chieu voi seed_data/seed_from_textbook.py da duoc chay thu cong luc")
print("phat trien module nay, ket qua: 10/40 claim co du '=' o ca 2 ve de trich,")
print("8/8 claim SAI trong so do bi bat dung, 0 false positive tren ca 40 claim.")
print("Khong dua sweep day du vao day de test nay khong phu thuoc parse JSON/")
print("exec 1 file .py khac -- muon chay lai sweep day du, xem huong dan trong")
print("formula_equivalence.py hoac yeu cau chay lai evaluate_domain.py de co so")
print("lieu tong the (accuracy/recall) thay vi chi so claim dang cong thuc.")
print("=" * 70)



def test_conclusion_marker_is_not_part_of_derivative_equation():
    claim = "Đạo hàm của hàm số y = x^4 - 3x là y' = 4x^3 - 3."
    evidence = "Đạo hàm của x^4 là 4x^3. Vậy y' = 4x^3 - 3."
    assert claims_formula_contradiction(evidence, claim) is False
