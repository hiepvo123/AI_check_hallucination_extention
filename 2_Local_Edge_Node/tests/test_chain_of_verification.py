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
Unit test cho chain_of_verification.py (2026-10-04) -- CHỈ xác nhận ĐÚNG cấu
trúc gọi/parse JSON/xử lý lỗi bằng backend GIẢ LẬP (không gọi LLM thật, không
có Ollama/API key trong sandbox này). KHÔNG xác nhận chất lượng câu hỏi hay độ
chính xác câu trả lời thật -- xem GIỚI HẠN THẬT đầu chain_of_verification.py.
TUYỆT ĐỐI không dùng kết quả test này để báo cáo "Lớp 4 đã cải thiện accuracy".
"""
import sys, os, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from chain_of_verification import (
    chain_of_verification, generate_verification_questions,
    answer_verification_question, _parse_json,
)


class _FakeBackend:
    """Backend giả lập -- trả về chuỗi JSON đã lập trình sẵn, không gọi mạng."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise RuntimeError("Fake backend hết response đã lập trình")
        return self._responses.pop(0)


class _ErrorBackend:
    def generate(self, prompt: str) -> str:
        raise RuntimeError("giả lập lỗi backend (timeout/network/...)")


# ============================================================
# 1. generate_verification_questions() -- parse JSON array hợp lệ
# ============================================================
backend = _FakeBackend([json.dumps(["Hệ số trước x^2 có đúng là 1 không?", "Dấu trước căn có đúng là dấu + không?"])])
questions = generate_verification_questions("claim giả", backend, max_questions=3)
assert questions == ["Hệ số trước x^2 có đúng là 1 không?", "Dấu trước căn có đúng là dấu + không?"]
print("1. generate_verification_questions() parse JSON array hợp lệ: OK")

# ============================================================
# 2. generate_verification_questions() -- backend lỗi -> trả [] an toàn
# ============================================================
questions_err = generate_verification_questions("claim giả", _ErrorBackend())
assert questions_err == [], f"backend loi phai tra [] an toan, duoc {questions_err}"
print("2. generate_verification_questions() backend lỗi -> [] an toàn (không crash): OK")

# ============================================================
# 3. generate_verification_questions() -- JSON không hợp lệ (markdown fence +
#    JSON hỏng) -> trả [] an toàn, không crash
# ============================================================
backend_bad_json = _FakeBackend(["```json\nkhông phải JSON hợp lệ```"])
questions_bad = generate_verification_questions("claim giả", backend_bad_json)
assert questions_bad == [], f"JSON hong phai tra [] an toan, duoc {questions_bad}"
print("3. generate_verification_questions() JSON hỏng -> [] an toàn: OK")

# ============================================================
# 4. answer_verification_question() -- parse JSON object hợp lệ, có markdown fence
# ============================================================
backend_ans = _FakeBackend(['```json\n{"answer": "REFUTED", "reason": "hệ số sai"}\n```'])
answer, reason = answer_verification_question("câu hỏi giả", "evidence giả", backend_ans)
assert answer == "REFUTED" and reason == "hệ số sai"
print("4. answer_verification_question() parse JSON object (có markdown fence) hợp lệ: OK")

# ============================================================
# 5. answer_verification_question() -- backend trả answer ngoài 3 giá trị hợp lệ
#    -> PHẢI ép về UNCERTAIN (không bao giờ trả giá trị khác)
# ============================================================
backend_weird = _FakeBackend([json.dumps({"answer": "MAYBE_SORT_OF", "reason": "..."})])
answer_weird, _ = answer_verification_question("q", "e", backend_weird)
assert answer_weird == "UNCERTAIN", f"gia tri la phai ep ve UNCERTAIN, duoc {answer_weird}"
print("5. answer_verification_question() giá trị answer lạ -> ép về UNCERTAIN: OK")

# ============================================================
# 6. answer_verification_question() -- backend lỗi -> UNCERTAIN (không đoán bừa)
# ============================================================
answer_err, reason_err = answer_verification_question("q", "e", _ErrorBackend())
assert answer_err == "UNCERTAIN"
print("6. answer_verification_question() backend lỗi -> UNCERTAIN, không crash: OK")

# ============================================================
# 7. chain_of_verification() -- 1 câu hỏi REFUTED là đủ -> cả claim REFUTED
#    ngay, không cần hỏi tiếp các câu còn lại (short-circuit).
# ============================================================
backend_refute = _FakeBackend([
    json.dumps(["câu hỏi 1", "câu hỏi 2"]),
    json.dumps({"answer": "REFUTED", "reason": "sai hệ số"}),
])
result = chain_of_verification("claim giả", "evidence giả", backend_refute)
assert result.verdict == "REFUTED", f"duoc {result.verdict}"
assert len(backend_refute.calls) == 2, (
    f"PHAI short-circuit sau cau REFUTED dau tien, khong hoi tiep cau 2 -- "
    f"so lan goi backend: {len(backend_refute.calls)}"
)
print("7. chain_of_verification() 1 câu REFUTED -> short-circuit REFUTED ngay: OK")

# ============================================================
# 8. chain_of_verification() -- TẤT CẢ câu hỏi SUPPORTED -> SUPPORTED
# ============================================================
backend_support = _FakeBackend([
    json.dumps(["câu hỏi 1", "câu hỏi 2"]),
    json.dumps({"answer": "SUPPORTED", "reason": "khớp"}),
    json.dumps({"answer": "SUPPORTED", "reason": "khớp"}),
])
result2 = chain_of_verification("claim giả", "evidence giả", backend_support)
assert result2.verdict == "SUPPORTED", f"duoc {result2.verdict}"
print("8. chain_of_verification() tất cả câu hỏi SUPPORTED -> SUPPORTED: OK")

# ============================================================
# 9. chain_of_verification() -- có UNCERTAIN, không có REFUTED -> UNCERTAIN
#    (không đủ căn cứ để SUPPORTED hay REFUTED)
# ============================================================
backend_uncertain = _FakeBackend([
    json.dumps(["câu hỏi 1", "câu hỏi 2"]),
    json.dumps({"answer": "SUPPORTED", "reason": "khớp"}),
    json.dumps({"answer": "UNCERTAIN", "reason": "không đủ thông tin"}),
])
result3 = chain_of_verification("claim giả", "evidence giả", backend_uncertain)
assert result3.verdict == "UNCERTAIN", f"duoc {result3.verdict}"
print("9. chain_of_verification() có câu UNCERTAIN, không REFUTED -> UNCERTAIN: OK")

# ============================================================
# 10. chain_of_verification() -- không sinh được câu hỏi nào (backend lỗi ở
#     bước sinh câu hỏi) -> UNCERTAIN, không crash toàn pipeline
# ============================================================
result4 = chain_of_verification("claim giả", "evidence giả", _ErrorBackend())
assert result4.verdict == "UNCERTAIN"
print("10. chain_of_verification() không sinh được câu hỏi -> UNCERTAIN an toàn: OK")

# ============================================================
# 11. secondary_backend CHỈ được hạ confidence khi bất đồng, KHÔNG được nâng
#     confidence hay đổi verdict (xem lý do McCoy et al. 2019 HANS trong
#     docstring đầu file) -- test cả 2 chiều: bất đồng (hạ) và đồng thuận
#     (giữ nguyên, KHÔNG nâng thêm).
# ============================================================
backend_support_a = _FakeBackend([
    json.dumps(["câu hỏi 1"]),
    json.dumps({"answer": "SUPPORTED", "reason": "khớp"}),
])
secondary_disagree = _FakeBackend([json.dumps({"answer": "REFUTED", "reason": "model phụ không đồng ý"})])
result5 = chain_of_verification("claim giả", "evidence giả", backend_support_a, secondary_backend=secondary_disagree)
assert result5.verdict == "SUPPORTED", "secondary_backend KHONG duoc phep doi verdict"
assert result5.confidence_percent == 30.0, (
    f"secondary_backend bat dong PHAI ha confidence xuong 30.0, duoc {result5.confidence_percent}"
)
print("11a. secondary_backend bất đồng -> hạ confidence về 30.0, KHÔNG đổi verdict: OK")

backend_support_b = _FakeBackend([
    json.dumps(["câu hỏi 1"]),
    json.dumps({"answer": "SUPPORTED", "reason": "khớp"}),
])
secondary_agree = _FakeBackend([json.dumps({"answer": "SUPPORTED", "reason": "model phụ đồng ý"})])
result6 = chain_of_verification("claim giả", "evidence giả", backend_support_b, secondary_backend=secondary_agree)
assert result6.confidence_percent == 60.0, (
    f"secondary_backend dong thuan KHONG duoc nang confidence len cao hon muc goc "
    f"(60.0), duoc {result6.confidence_percent}"
)
print("11b. secondary_backend đồng thuận -> giữ confidence gốc (60.0), KHÔNG nâng thêm: OK")

print("\n" + "=" * 70)
print("TẤT CẢ UNIT TEST chain_of_verification.py (backend giả lập) PASSED")
print("NHẮC LẠI GIỚI HẠN THẬT: test này CHỈ xác nhận đúng cấu trúc gọi/parse/xử lý")
print("lỗi. CHƯA validate chất lượng câu hỏi/câu trả lời với bất kỳ LLM thật nào.")
print("TUYỆT ĐỐI không báo cáo Lớp 4 'đã cải thiện accuracy' trước khi tự chạy với")
print("1 LLM thật (Ollama hoặc API) rồi đo lại bằng evaluate_domain.py.")
print("=" * 70)
