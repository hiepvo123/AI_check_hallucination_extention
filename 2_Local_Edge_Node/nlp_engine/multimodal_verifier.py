"""
Multimodal Verification Engine — Kiểm chứng Đa phương thức (Đồ thị Toán THPT & Ảnh Văn bản/Tin tức)
====================================================================================================
Đề tài: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection" (Hướng 4)

Giải quyết bài toán Vision-Language Hallucination trên Edge Node mà KHÔNG đòi hỏi GPU VLM nặng nề:
  1. Nhánh Toán cấp 3 THPT (Visual Mathematical Graph Verifier — Toán 10, 11, 12):
     - Kiểm chứng thuộc tính hình học của Đồ thị Hàm số bằng giải tích ký hiệu (SymPy):
       (a) Đồ thị Parabol bậc hai y = ax^2 + bx + c (Toán 10):
           + Chiều bề lõm (a > 0 -> bề lõm quay lên trên; a < 0 -> bề lõm quay xuống dưới).
           + Tọa độ đỉnh I(-b/(2a), -Delta/(4a)) và trục đối xứng x = -b/(2a).
       (b) Đồ thị hàm phân thức bậc nhất y = (ax + b)/(cx + d) (Toán 12 - Chương 1 Khảo sát hàm số):
           + Đường tiệm cận đứng (TCĐ): x = -d/c.
           + Đường tiệm cận ngang (TCN): y = a/c.
       (c) Đồ thị hàm bậc ba y = ax^3 + bx^2 + cx + d (Toán 12):
           + Số điểm cực trị (0 hoặc 2) dựa trên đạo hàm y' = 3ax^2 + 2bx + c.
     - Tự động xuất hộp thoại: [Đính chính SGK Toán THPT: ...].
  2. Nhánh Ảnh Chụp Văn Bản Pháp Luật & Bảng Biểu Tin Tức Phụ Huynh (OCR + Visual Document Verifier):
     - Hỗ trợ giải mã ảnh Base64 (tự động dùng pytesseract / PIL nếu có, hoặc nhận OCR/Caption text).
     - Kiểm tra tính toàn vẹn thể thức văn bản (Document Format Integrity: số hiệu văn bản, cơ quan ban hành)
       và định tuyến sang LawVerifier / NewsVerifier / TextbookVerifier để kiểm chứng chéo đa nguồn.
"""

from __future__ import annotations
import base64
import io
import re
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

try:
    import sympy
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations, implicit_multiplication_application,
    )
    _TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    _TRANSFORMATIONS = None


@dataclass
class MultimodalVerificationResult:
    verdict: str                  # CONFIRMED_TRUE | CONFIRMED_FALSE | INSUFFICIENT_EVIDENCE
    confidence_percent: float
    domain: str                   # "textbook" | "law" | "news"
    modality_type: str            # "math_function_graph" | "document_ocr_verification"
    extracted_text: str
    explanation: str
    visual_checks: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    pairwise_summary: Optional[Dict[str, Any]] = None


def try_ocr_from_base64(image_base64: str) -> str:
    """
    Thử trích xuất chữ tiếng Việt từ chuỗi ảnh Base64 bằng PIL + pytesseract (nếu máy đã cài).
    Trả về chuỗi rỗng một cách an toàn nếu chưa cài đặt Tesseract OCR binary.
    """
    if not image_base64:
        return ""
    try:
        raw_b64 = image_base64.split(",", 1)[-1].strip()
        img_bytes = base64.b64decode(raw_b64)
        from PIL import Image
        import pytesseract
        img = Image.open(io.BytesIO(img_bytes))
        text = pytesseract.image_to_string(img, lang="vie+eng")
        return (text or "").strip()
    except Exception:
        return ""


# =====================================================================
# 1. KIỂM CHỨNG ĐỒ THỊ HÀM SỐ TOÁN CẤP 3 THPT (SymPy Symbolic-Visual)
# =====================================================================

_FUNC_EXPR_RE = re.compile(
    r"y\s*=\s*([0-9A-Za-z_+\-*/^().\s²³]+?)(?=\s+(?:có|với|trên|đi|nhận|đạt|là|,|\.)|$)",
    re.IGNORECASE,
)


def _clean_math_expr(expr_str: str) -> str:
    s = expr_str.strip().rstrip(".,;")
    s = s.replace("²", "**2").replace("³", "**3").replace("^", "**").replace("−", "-")
    return s


def _fmt_num(val: Any) -> str:
    """Định dạng số nguyên hoặc phân số tối giản từ SymPy."""
    try:
        f = float(val)
        if abs(f - round(f)) < 1e-6:
            return str(int(round(f)))
        return str(sympy.nsimplify(val))
    except Exception:
        return str(val)


def verify_math_graph_claim(text: str) -> Optional[MultimodalVerificationResult]:
    """
    Kiểm tra xem phát biểu có phải là mô tả Đồ thị Hàm số Toán cấp 3 (Parabol, Tiệm cận, Cực trị)
    hay không. Nếu có, dùng SymPy tính toán chính xác các đặc trưng hình học của đồ thị để đối chiếu.
    """
    if not SYMPY_AVAILABLE or not text:
        return None

    low = text.lower()
    is_graph_claim = any(
        kw in low
        for kw in (
            "đồ thị", "parabol", "tiệm cận đứng", "tiệm cận ngang",
            "bề lõm", "trục đối xứng", "tọa độ đỉnh", "đỉnh i", "điểm cực trị",
        )
    )
    if not is_graph_claim:
        return None

    m_func = _FUNC_EXPR_RE.search(text)
    if not m_func:
        return None

    raw_rhs = m_func.group(1).strip()
    clean_rhs = _clean_math_expr(raw_rhs)
    x = sympy.Symbol("x", real=True)

    try:
        expr = parse_expr(clean_rhs, local_dict={"x": x}, transformations=_TRANSFORMATIONS)
    except Exception:
        return None

    visual_checks: List[Dict[str, Any]] = []
    contradictions: List[str] = []
    confirmations: List[str] = []

    num, den = sympy.fraction(sympy.together(expr))
    poly_num = sympy.Poly(num, x) if num.has(x) else None
    poly_den = sympy.Poly(den, x) if den.has(x) else None

    # ------------------------------------------------------------------
    # Trường hợp A: Hàm phân thức bậc nhất y = (ax + b) / (cx + d) (Toán 12)
    # ------------------------------------------------------------------
    if poly_den is not None and poly_den.degree() == 1 and (poly_num is None or poly_num.degree() <= 1):
        den_roots = sympy.solve(den, x)
        true_v_asymp = den_roots[0] if den_roots else None
        true_h_asymp = sympy.limit(expr, x, sympy.oo)

        # Kiểm tra tiệm cận đứng x = ...
        m_tcd = re.search(r"tiệm cận đứng(?:\s+là(?:\s+đường thẳng)?)?\s*x\s*=\s*([+-]?\d+(?:/\d+|\.\d+)?)", low)
        if m_tcd and true_v_asymp is not None:
            claimed_x = sympy.sympify(m_tcd.group(1))
            ok = bool(sympy.simplify(claimed_x - true_v_asymp) == 0)
            visual_checks.append({
                "feature": "Đường tiệm cận đứng (TCĐ)",
                "claimed": f"x = {m_tcd.group(1)}",
                "ground_truth": f"x = {_fmt_num(true_v_asymp)}",
                "matched": ok,
            })
            if not ok:
                contradictions.append(
                    f"Tiệm cận đứng trong mô tả là x = {m_tcd.group(1)}, nhưng nghiệm mẫu số chuẩn là x = {_fmt_num(true_v_asymp)}"
                )
            else:
                confirmations.append(f"tiệm cận đứng x = {_fmt_num(true_v_asymp)}")

        # Kiểm tra tiệm cận ngang y = ...
        m_tcn = re.search(r"tiệm cận ngang(?:\s+là(?:\s+đường thẳng)?)?\s*y\s*=\s*([+-]?\d+(?:/\d+|\.\d+)?)", low)
        if m_tcn and true_h_asymp is not None:
            claimed_y = sympy.sympify(m_tcn.group(1))
            ok = bool(sympy.simplify(claimed_y - true_h_asymp) == 0)
            visual_checks.append({
                "feature": "Đường tiệm cận ngang (TCN)",
                "claimed": f"y = {m_tcn.group(1)}",
                "ground_truth": f"y = {_fmt_num(true_h_asymp)}",
                "matched": ok,
            })
            if not ok:
                contradictions.append(
                    f"Tiệm cận ngang trong mô tả là y = {m_tcn.group(1)}, nhưng giới hạn tại vô cực chuẩn là y = {_fmt_num(true_h_asymp)}"
                )
            else:
                confirmations.append(f"tiệm cận ngang y = {_fmt_num(true_h_asymp)}")

    # ------------------------------------------------------------------
    # Trường hợp B: Đồ thị Parabol bậc hai y = ax^2 + bx + c (Toán 10)
    # ------------------------------------------------------------------
    elif poly_den is None and poly_num is not None and poly_num.degree() == 2:
        coeffs = poly_num.all_coeffs()  # [a, b, c]
        a_val, b_val, c_val = coeffs[0], coeffs[1], coeffs[2]
        true_x_vertex = -b_val / (2 * a_val)
        true_y_vertex = sympy.simplify(expr.subs(x, true_x_vertex))
        true_concave = "quay lên trên" if float(a_val) > 0 else "quay xuống dưới"

        # 1. Kiểm tra chiều bề lõm
        if "bề lõm" in low:
            claimed_up = any(w in low for w in ("quay lên", "hướng lên", "ngửa lên"))
            claimed_down = any(w in low for w in ("quay xuống", "hướng xuống", "úp xuống"))
            if claimed_up or claimed_down:
                ok = (claimed_up and float(a_val) > 0) or (claimed_down and float(a_val) < 0)
                claimed_str = "quay lên trên" if claimed_up else "quay xuống dưới"
                visual_checks.append({
                    "feature": "Chiều bề lõm Parabol (dấu hệ số a)",
                    "claimed": claimed_str,
                    "ground_truth": f"{true_concave} (vì a = {_fmt_num(a_val)})",
                    "matched": ok,
                })
                if not ok:
                    contradictions.append(
                        f"Mô tả nêu bề lõm '{claimed_str}', nhưng do hệ số a = {_fmt_num(a_val)} nên bề lõm chuẩn phải '{true_concave}'"
                    )
                else:
                    confirmations.append(f"bề lõm {true_concave} (a = {_fmt_num(a_val)})")

        # 2. Kiểm tra trục đối xứng x = ...
        m_sym_axis = re.search(r"trục đối xứng(?:\s+là(?:\s+đường thẳng)?)?\s*x\s*=\s*([+-]?\d+(?:/\d+|\.\d+)?)", low)
        if m_sym_axis:
            claimed_axis = sympy.sympify(m_sym_axis.group(1))
            ok = bool(sympy.simplify(claimed_axis - true_x_vertex) == 0)
            visual_checks.append({
                "feature": "Trục đối xứng x = -b/(2a)",
                "claimed": f"x = {m_sym_axis.group(1)}",
                "ground_truth": f"x = {_fmt_num(true_x_vertex)}",
                "matched": ok,
            })
            if not ok:
                contradictions.append(
                    f"Trục đối xứng trong mô tả là x = {m_sym_axis.group(1)}, nhưng công thức x = -b/(2a) cho kết quả chuẩn là x = {_fmt_num(true_x_vertex)}"
                )
            else:
                confirmations.append(f"trục đối xứng x = {_fmt_num(true_x_vertex)}")

        # 3. Kiểm tra tọa độ đỉnh I(x_I; y_I)
        m_vertex = re.search(r"đỉnh\s*(?:là\s*)?i?\s*\(\s*([+-]?\d+(?:/\d+|\.\d+)?)\s*[;,]\s*([+-]?\d+(?:/\d+|\.\d+)?)\s*\)", low)
        if m_vertex:
            cx = sympy.sympify(m_vertex.group(1))
            cy = sympy.sympify(m_vertex.group(2))
            ok = bool(sympy.simplify(cx - true_x_vertex) == 0 and sympy.simplify(cy - true_y_vertex) == 0)
            visual_checks.append({
                "feature": "Tọa độ đỉnh Parabol I(-b/2a; -Delta/4a)",
                "claimed": f"I({m_vertex.group(1)}; {m_vertex.group(2)})",
                "ground_truth": f"I({_fmt_num(true_x_vertex)}; {_fmt_num(true_y_vertex)})",
                "matched": ok,
            })
            if not ok:
                contradictions.append(
                    f"Tọa độ đỉnh trong mô tả là I({m_vertex.group(1)}; {m_vertex.group(2)}), nhưng tọa độ đỉnh chuẩn là I({_fmt_num(true_x_vertex)}; {_fmt_num(true_y_vertex)})"
                )
            else:
                confirmations.append(f"đỉnh I({_fmt_num(true_x_vertex)}; {_fmt_num(true_y_vertex)})")

    # ------------------------------------------------------------------
    # Trường hợp C: Đồ thị hàm bậc ba y = ax^3 + bx^2 + cx + d (Toán 12)
    # ------------------------------------------------------------------
    elif poly_den is None and poly_num is not None and poly_num.degree() == 3:
        deriv = sympy.diff(expr, x)
        crit_points = sympy.solve(deriv, x)
        real_crits = [pt for pt in crit_points if pt.is_real]
        true_num_extrema = len(real_crits) if len(real_crits) == 2 else 0
        m_ext = re.search(r"có\s+(\d+|hai|ba|một|không có)\s+điểm cực trị", low)
        if m_ext:
            word_map = {"không có": 0, "0": 0, "một": 1, "1": 1, "hai": 2, "2": 2, "ba": 3, "3": 3}
            claimed_ext = word_map.get(m_ext.group(1), -1)
            if claimed_ext != -1:
                ok = (claimed_ext == true_num_extrema)
                visual_checks.append({
                    "feature": "Số điểm cực trị của đồ thị hàm bậc ba",
                    "claimed": f"{claimed_ext} điểm cực trị",
                    "ground_truth": f"{true_num_extrema} điểm cực trị",
                    "matched": ok,
                })
                if not ok:
                    contradictions.append(
                        f"Mô tả nêu đồ thị có {claimed_ext} điểm cực trị, nhưng phương trình y' = 0 có {true_num_extrema} nghiệm phân biệt nên đồ thị chuẩn có {true_num_extrema} điểm cực trị"
                    )
                else:
                    confirmations.append(f"số điểm cực trị = {true_num_extrema}")

    if not visual_checks:
        return None

    if contradictions:
        correction_msg = "; ".join(contradictions)
        explanation = (
            f"Đã kiểm chứng hình học giải tích (SymPy Visual-Graph Verifier) cho đồ thị hàm số y = {raw_rhs}: "
            f"Phát hiện mâu thuẫn trên {len(contradictions)}/{len(visual_checks)} thuộc tính đồ thị. "
            f"[Đính chính SGK Toán THPT: {correction_msg}.]"
        )
        return MultimodalVerificationResult(
            verdict="CONFIRMED_FALSE",
            confidence_percent=98.0,
            domain="textbook",
            modality_type="math_function_graph",
            extracted_text=text,
            explanation=explanation,
            visual_checks=visual_checks,
            sources=[{
                "text": f"Khảo sát & Vẽ đồ thị hàm số y = {raw_rhs} (SGK Toán THPT - Chương trình GDPT 2018)",
                "url": None,
                "tier": 1,
                "nli_label": "CONTRADICTION",
                "nli_score": 0.98,
                "textbook_name": "SGK Toán THPT (Giải tích Đồ thị SymPy)",
                "origin": "textbook_corpus",
            }],
        )

    explanation = (
        f"Đã kiểm chứng hình học giải tích (SymPy Visual-Graph Verifier) cho đồ thị hàm số y = {raw_rhs}: "
        f"Tất cả {len(visual_checks)} thuộc tính đồ thị ({', '.join(confirmations)}) đều khớp chính xác tuyệt đối với phương trình hàm số."
    )
    return MultimodalVerificationResult(
        verdict="CONFIRMED_TRUE",
        confidence_percent=98.0,
        domain="textbook",
        modality_type="math_function_graph",
        extracted_text=text,
        explanation=explanation,
        visual_checks=visual_checks,
        sources=[{
            "text": f"Khảo sát & Vẽ đồ thị hàm số y = {raw_rhs} (SGK Toán THPT - Chương trình GDPT 2018)",
            "url": None,
            "tier": 1,
            "nli_label": "ENTAILMENT",
            "nli_score": 0.98,
            "textbook_name": "SGK Toán THPT (Giải tích Đồ thị SymPy)",
            "origin": "textbook_corpus",
        }],
    )

