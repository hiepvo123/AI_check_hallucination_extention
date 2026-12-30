"""
Kiểm tra TƯƠNG ĐƯƠNG KÝ HIỆU (symbolic equivalence) cho claim dạng công thức
Toán tường minh — tín hiệu BỔ SUNG cho CGV (2026-10-02), KHÔNG thay thế NLI.

BỐI CẢNH THẬT TÌM RA LỖI (xem textbook_eval_results.json, chạy thật trên máy
người dùng): decide() ban đầu chỉ cần NLI gán ENTAILMENT (bất kể tin cậy) là
đủ CONFIRMED_TRUE, trong khi CONTRADICTION phải đạt 85%. Sửa bằng cách thêm
ngưỡng tin cậy tối thiểu cho ENTAILMENT (xem TEXTBOOK_ENTAILMENT_MIN_SCORE)
KHÔNG giải quyết được gốc vấn đề: NLI đôi khi TỰ TIN (>=85%) gán nhãn
ENTAILMENT cho đúng những claim toán học SAI (vd đổi "tổng"->"hiệu", đổi dấu
"-4ac"->"+4ac") — đây không phải lỗi hiệu chỉnh ngưỡng, mà là NLI tổng quát
không đủ khả năng phân biệt 2 câu gần giống hệt nhau về CHỮ nhưng khác nhau
về Ý NGHĨA TOÁN HỌC.

CĂN CỨ KHOA HỌC (đây KHÔNG phải để biện minh suông — đây là hiện tượng đã
được literature ghi nhận và đo đạc cụ thể):
  - Glockner, M., Shwartz, V., & Goldberg, Y. (2018). "Breaking NLI Systems
    with Sentences that Require Simple Lexical Inferences." ACL 2018.
    https://aclanthology.org/P18-2103/
    Chứng minh: bộ test chỉ khác train set ĐÚNG 1 TỪ (nhiều cặp là phản
    nghĩa) làm accuracy của NLI SOTA (huấn luyện trên SNLI) tụt NẶNG — đúng
    hiện tượng đo được ở đây (claim sai chỉ đổi 1 từ/1 dấu so với câu đúng).
  - Naik, A., Ravichander, A., Sadeh, N., Rose, C., & Neubig, G. (2018).
    "Stress Test Evaluation for Natural Language Inference." COLING 2018.
    https://aclanthology.org/C18-1198/
    Đề xuất bộ "stress test" có hạng mục Negation/Numerical Reasoning/
    Antonymy riêng để đo đúng điểm yếu này của NLI nói chung.
  - Xia, S. et al. (2024). "Autoformalize Mathematical Statements by
    Symbolic Equivalence and Semantic Consistency." NeurIPS 2024.
    https://arxiv.org/abs/2410.20936
    Chỉ ra: similarity/entailment THUẦN NGỮ NGHĨA không đủ phân biệt đúng/
    sai VỀ MẶT TOÁN HỌC — cần thêm bước kiểm tra TƯƠNG ĐƯƠNG KÝ HIỆU
    (symbolic equivalence, qua CAS/theorem prover) song song với phương
    pháp ngữ nghĩa. Module này áp dụng đúng ý tưởng đó (dùng SymPy thay vì
    theorem prover đầy đủ — quy mô nhỏ hơn nhiều so với paper gốc, chỉ xử
    lý biểu thức đại số cơ bản, KHÔNG phải autoformalization đầy đủ).

GIỚI HẠN THẬT (ghi rõ cho luận văn, không che giấu):
  1. CHỈ xử lý được claim có ĐẲNG THỨC TƯỜNG MINH bằng ký hiệu (có dấu "=",
     vd "a^2 = b^2 + c^2"). Claim viết THUẦN BẰNG LỜI (vd "cấp số cộng là...
     CỘNG với công sai" so với "...NHÂN với công sai", hay "đồng biến" so
     với "nghịch biến") KHÔNG có đẳng thức để parse — extract_equation() trả
     None, hệ thống AN TOÀN lùi về đúng hành vi NLI cũ (không đổi gì, không
     cải thiện gì cho nhóm này). Đây VẪN là bài toán MỞ, đúng như Glockner/
     Naik đã chỉ ra (lexical/antonym substitution) — module này không giải
     quyết được, không tự nhận là giải quyết được.
  2. Các luật trích xuất (regex tìm từ khoá "là"/"sao cho"/"được tính bằng
     công thức", bỏ ngoặc có dấu tiếng Việt...) được THIẾT KẾ KHỚP VỚI ĐÚNG
     VĂN PHONG của 20 câu seed hiện có (seed_from_textbook.py) — ĐÃ kiểm thử
     trên ĐẦY ĐỦ 40/40 claim của textbook_eval.json (xem
     test_formula_equivalence.py): phát hiện công thức ở 12/40 claim, bắt
     đúng 8/8 claim sai có đẳng thức tường minh, KHÔNG có false positive nào
     (0 claim đúng bị báo nhầm). NHƯNG khi thay bằng nội dung OCR thật từ
     SGK (văn phong có thể khác), các luật regex này CẦN được kiểm thử lại,
     KHÔNG mặc định đúng.
  3. Chỉ xử lý biểu thức đại số cơ bản SymPy parse được (không xử lý được
     hệ phương trình, bất đẳng thức phức tạp, giới hạn/tích phân có cận cụ
     thể...). Khi parse thất bại (cú pháp lạ, biến không khớp), trả None —
     AN TOÀN, không đoán bừa, không bao giờ tạo ra kết luận sai vì lỗi parse
     (nếu simplify ra lỗi/exception thì coi như "không xác định" chứ không
     coi là "tương đương" hay "không tương đương").
"""
from __future__ import annotations
import re
from typing import Optional, Tuple

try:
    import sympy
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations, implicit_multiplication_application,
    )
    _TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
    SYMPY_AVAILABLE = True
except ImportError:  # sympy chưa cài -> toàn bộ module này tắt an toàn, không crash hệ thống
    SYMPY_AVAILABLE = False
    _TRANSFORMATIONS = None

_MARKERS = [" được tính bằng công thức ", " được tính theo công thức ", " sao cho ", " là "]

_VI_DIACRITIC = "àáạảãăằắặẳẵâầấậẩẫèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
_VI_DIACRITIC_RE = re.compile("[" + _VI_DIACRITIC + _VI_DIACRITIC.upper() + "]")


def _prime_fix(s: str) -> str:
    """y' -> y_prime, f'(x) -> f_prime(x), (sin(x))' -> deriv_sin(x) — dấu nháy đơn không hợp lệ cú pháp
    SymPy/Python (bị hiểu nhầm là mở chuỗi ký tự)."""
    s = re.sub(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*\)'", r"deriv_\1(\2)", s)
    return re.sub(r"([A-Za-z])'", r"\1_prime", s)


def _strip_prose_parens(s: str) -> str:
    """Bỏ các cụm trong ngoặc CÓ DẤU TIẾNG VIỆT (chú thích bằng lời, vd
    "(a khác 0)") — ngoặc toán học thuần tuý (vd "(b^2 - 4ac)", "(n-1)")
    KHÔNG có dấu tiếng Việt nên được GIỮ LẠI dù có khoảng trắng."""
    def _repl(m: re.Match) -> str:
        return "" if _VI_DIACRITIC_RE.search(m.group(0)) else m.group(0)
    prev = None
    while prev != s:  # lặp để xử lý ngoặc lồng nhau, từ trong ra ngoài
        prev = s
        s = re.sub(r"\([^()]*\)", _repl, s)
    return s


def _clause_split(s: str) -> list:
    """Ranh giới mệnh đề: dấu phẩy, hoặc dấu chấm THEO SAU bởi khoảng trắng/
    hết chuỗi — KHÔNG tách dấu chấm nhân kiểu "n.x" hay "2bc.cos(A)"."""
    return re.split(r",|\.(?=\s|$)", s)


def _last_marker_pos(s: str) -> Tuple[int, int]:
    best, best_len = -1, 0
    for mk in _MARKERS:
        pos = s.rfind(mk)
        if pos > best:
            best, best_len = pos, len(mk)
    return best, best_len


def extract_equation(text: str) -> Optional[Tuple[str, str]]:
    """Tìm đẳng thức "LHS = RHS" là NỘI DUNG CHÍNH của câu (ưu tiên mệnh đề
    cuối cùng có dấu "=", và nếu mệnh đề đó có từ khoá "là"/"sao cho"/...,
    chỉ lấy phần SAU từ khoá đó — tránh nhầm với phương trình tổng quát
    nhắc lại trước đó, vd "ax^2+bx+c=0 ... là x=..." chỉ muốn vế sau).

    Trả None nếu không tìm thấy (câu thuần định nghĩa bằng lời, không có
    công thức tường minh để so sánh) — AN TOÀN, không đoán bừa."""
    text = _prime_fix(text)
    text = _strip_prose_parens(text)

    clauses = _clause_split(text)
    candidates = [c for c in clauses if "=" in c]
    if not candidates:
        return None
    clause = re.sub(r"^\s*(?:vậy|do đó|suy ra)\s+", "", candidates[-1], flags=re.IGNORECASE)

    pos, mklen = _last_marker_pos(clause)
    sub = clause[pos + mklen:] if pos != -1 else clause
    if ":" in sub:
        sub = sub.rsplit(":", 1)[-1]
    if "=" not in sub:
        return None  # phần sau từ khoá không còn công thức nào (kết luận bằng lời)

    parts = [p.strip() for p in sub.split("=")]
    if len(parts) < 2:
        return None
    lhs, rhs = parts[0].strip(" ."), parts[-1].strip(" .")
    # Vietnamese introductory prose is not part of the expression. Keep
    # trailing conditions intact so ambiguous statements fall back to NLI.
    lhs = re.split(r"\b(?:ta (?:luôn )?có|hàm số)\s+", lhs, flags=re.I)[-1]
    if not lhs or not rhs:
        return None
    return lhs, rhs


def _preprocess_for_sympy(s: str) -> str:
    s = s.replace("²", "**2").replace("³", "**3").replace("^", "**")
    s = re.sub(r"căn\(([^)]*)\)", r"sqrt(\1)", s)
    s = re.sub(r"√\(([^)]*)\)", r"sqrt(\1)", s)
    s = s.replace("±", "+")  # xấp xỉ: chỉ kiểm tra nhánh "+" — giới hạn đã ghi ở trên
    # dấu chấm dùng làm PHÉP NHÂN giữa 2 token (vd "n.x", "2bc.cos(A)")
    s = re.sub(r"(?<=[A-Za-z0-9\)])\.(?=[A-Za-z0-9\(])", "*", s)
    # Chuẩn hoá ký hiệu chỉ số dưới (subscripts): u_n -> un, u_1 -> u1, S_n -> Sn, y_0 -> y0
    s = re.sub(r"([A-Za-z])_([0-9A-Za-z])", r"\1\2", s)
    return s.strip().rstrip(".")


def equations_equivalent(eq_a: Tuple[str, str], eq_b: Tuple[str, str]) -> Optional[bool]:
    """So sánh 2 đẳng thức (lhs, rhs) có TƯƠNG ĐƯƠNG VỀ ĐẠI SỐ hay không
    (symbolic equivalence qua SymPy), KHÔNG phải so khớp chuỗi ký tự.

    Trả None nếu không parse được (cú pháp lạ, sympy chưa cài...) — để
    caller lùi về NLI như cũ, KHÔNG BAO GIỜ đoán bừa khi không chắc."""
    if not SYMPY_AVAILABLE:
        return None
    # Implicit multiplication treats prose as products of many variables.
    # Reject it before parsing, especially for OCR passages and extrema claims.
    for side in (*eq_a, *eq_b):
        expr = _preprocess_for_sympy(side)
        if (re.search(r"[À-ÖØ-öø-ɏẠ-ỹ]", expr) or
                re.search(r"\b[a-zA-Z]{2,}\s+[a-zA-Z]{2,}\s+[a-zA-Z]{2,}\b", expr)):
            return None
    try:
        safe_locals = {
            name: sympy.Symbol(name)
            for name in ("S", "I", "E", "N", "Q", "C", "O", "B", "R", "V")
        }
        a_lhs = parse_expr(_preprocess_for_sympy(eq_a[0]), local_dict=safe_locals, transformations=_TRANSFORMATIONS)
        a_rhs = parse_expr(_preprocess_for_sympy(eq_a[1]), local_dict=safe_locals, transformations=_TRANSFORMATIONS)
        b_lhs = parse_expr(_preprocess_for_sympy(eq_b[0]), local_dict=safe_locals, transformations=_TRANSFORMATIONS)
        b_rhs = parse_expr(_preprocess_for_sympy(eq_b[1]), local_dict=safe_locals, transformations=_TRANSFORMATIONS)
        diff_a = sympy.simplify(a_lhs - a_rhs)
        diff_b = sympy.simplify(b_lhs - b_rhs)
        if diff_a == 0 and diff_b == 0:
            return True
        if diff_a == 0 or diff_b == 0:
            return False
        if sympy.simplify(diff_a - diff_b) == 0 or sympy.simplify(diff_a + diff_b) == 0:
            return True
        ratio = sympy.cancel(diff_a / diff_b)
        if getattr(ratio, "is_number", False) and not getattr(ratio, "free_symbols", True) and ratio != 0:
            return True
        return False
    except Exception:
        return None


def claims_formula_contradiction(evidence_text: str, claim_text: str) -> Optional[bool]:
    """Hàm tiện ích dùng trong textbook_verifier.py::match(): trả True nếu
    phát hiện CHẮC CHẮN công thức trong claim KHÔNG tương đương với công
    thức trong evidence (nên override NLI, coi là mâu thuẫn thật); trả False
    nếu tương đương (không override gì, để NLI quyết định bình thường); trả
    None nếu không trích được công thức ở 1 trong 2 phía, hoặc không parse
    được — TRƯỜNG HỢP NÀY PHẢI ĐƯỢC XỬ LÝ NHƯ "KHÔNG CÓ Ý KIẾN", không phải
    "tương đương"."""
    eq_ev = extract_equation(evidence_text)
    eq_claim = extract_equation(claim_text)
    if eq_ev is None or eq_claim is None:
        return None
    result = equations_equivalent(eq_ev, eq_claim)
    if result is None:
        return None
    return not result
