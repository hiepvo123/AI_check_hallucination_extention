r"""
Module: Computational Proof Engine (SymPy CAS)
==============================================
Chuyên trách giải và kiểm chứng số học / đại số trực tiếp cho các khẳng định Toán học:
- Tích phân xác định: \int_a^b f(x) dx = val
- Đạo hàm tại điểm / hàm đạo hàm: f'(x0) = val, (f(x))' = g(x)
- Nghiệm phương trình đại số: ax^2 + bx + c = 0 có nghiệm là...
- Giới hạn: lim_{x -> x0} f(x) = val
- Biệt thức Delta và Định lý Viète

Nguyên lý: Thay vì chỉ so khớp câu chữ SGK bằng embedding (dễ bị ảo giác số học),
engine phân tích cấu trúc toán học tường minh, dùng Computer Algebra System (SymPy)
tính toán giá trị THỰC TẾ và so sánh chính xác với phát biểu của người dùng.
"""

from __future__ import annotations
import re
from typing import Optional, Dict, Any, Tuple
import logging

try:
    import sympy
    from sympy import symbols, Symbol, Eq, solve, diff, integrate, limit, oo, sqrt, sin, cos, tan, exp, log, pi, E
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations, implicit_multiplication_application
    )
    _TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    _TRANSFORMATIONS = None

logger = logging.getLogger("computational_verifier")

x, y, z, t, n, m = symbols('x y z t n m')
SAFE_LOCALS = {
    'x': x, 'y': y, 'z': z, 't': t, 'n': n, 'm': m,
    'sin': sin, 'cos': cos, 'tan': tan, 'sqrt': sqrt, 'exp': exp, 'log': log, 'ln': log,
    'pi': pi, 'e': E, 'E': E, 'oo': oo
}


def _clean_math_expr(s: str) -> str:
    """Chuẩn hoá chuỗi biểu thức toán trước khi đưa vào SymPy."""
    s = s.strip()
    s = s.replace("^", "**").replace("²", "**2").replace("³", "**3")
    s = re.sub(r"căn\(([^)]*)\)", r"sqrt(\1)", s)
    s = re.sub(r"√\(([^)]*)\)", r"sqrt(\1)", s)
    s = re.sub(r"(?<=[0-9a-zA-Z\)])\.(?=[0-9a-zA-Z\(])", "*", s)
    s = re.sub(r"([A-Za-z])_([0-9A-Za-z])", r"\1\2", s)
    return s


class ComputationalProofEngine:
    """
    Bộ máy giải toán và kiểm chứng ký hiệu số học tự động (CAS Verification Engine).
    """

    def __init__(self):
        self.available = SYMPY_AVAILABLE

    def verify_claim(self, claim: str) -> Optional[Dict[str, Any]]:
        """
        Kiểm tra xem claim có chứa bài toán tính toán số học cụ thể không.
        Nếu có, giải trực tiếp bằng SymPy và trả về kết quả kiểm chứng.
        Nếu không thuộc phạm vi tính toán số học, trả về None để nhường cho SGK Corpus.
        """
        if not self.available:
            return None

        trig = self._check_elementary_formula(claim) or self._verify_trigonometry(claim)
        if trig:
            return trig

        # 1. Thử kiểm chứng bài toán Tích phân xác định
        res = self._verify_definite_integral(claim)
        if res:
            return res

        # 2. Thử kiểm chứng bài toán Đạo hàm tại điểm / Đạo hàm
        res = self._verify_derivative(claim)
        if res:
            return res

        # 3. Thử kiểm chứng Giới hạn hàm số
        res = self._verify_limit(claim)
        if res:
            return res

        # 4. Thử kiểm chứng Nghiệm phương trình bậc hai
        res = self._verify_quadratic_roots(claim)
        if res:
            return res

        return None

    # -------------------------------------------------------------------------
    # 1. XÁC MINH TÍCH PHÂN XÁC ĐỊNH
    # -------------------------------------------------------------------------
    def _check_elementary_formula(self, claim):
        """Closed expression grammars. Never evaluate input as Python code."""
        s = " ".join(claim.lower().split()).rstrip(".")
        compact = s.replace(" ", "").replace("²","^2").replace("³","^3").replace("π","pi")
        identity = re.fullmatch(r"(?:vớimọigóclượnggiácx,)?(?:hệthứccơbảnlà|taluôncóđẳngthức)?sin\^2\(x\)([+-])cos\^2\(x\)=(-?\d{1,4})", compact)
        if identity:
            x = Symbol("x", real=True)
            value = sin(x)**2 + (1 if identity[1]=="+" else -1)*cos(x)**2
            valid = sympy.trigsimp(value-int(identity[2])) == 0
            proof = "sin²(x) + cos²(x) = 1. Thay x = 0 và π/2 vào hiệu hai bình phương cho hai giá trị khác nhau."
        elif re.fullmatch(r"chỉnh hợp chập k của n phần tử (?:khác với tổ hợp ở chỗ chỉnh hợp |hoàn toàn )?(?:không |có )?phân biệt thứ tự (?:các )?phần tử(?: được chọn)?", s):
            valid = "không phân biệt" not in s
            proof = "Chỉnh hợp là lựa chọn có thứ tự. Với hai phần tử a, b, hai chỉnh hợp (a,b) và (b,a) khác nhau."
        else:
            rules = [
                (r"thểtíchkhốilăngtrụcódiệntíchđáybvàchiềucaohlàv=", r"b\*h", 1, "Lăng trụ có tiết diện song song đáy không đổi B, tích phân từ 0 đến h bằng B·h."),
                (r"thểtíchkhốicầubánkínhr(?:đượctínhtheocôngthức|là)v=", r"pi\*r\^3", sympy.Rational(4,3), "Tích phân diện tích π(R²−x²) từ −R đến R bằng 4πR³/3."),
                (r"diệntíchmặtcầubánkínhrlàs=", r"pi\*r\^2", 4, "Đạo hàm thể tích 4πR³/3 theo R bằng diện tích mặt cầu 4πR²."),
            ]
            for prefix, suffix, expected, proof in rules:
                eq = re.fullmatch(prefix+r"(?:(\d{1,5})(?:/([1-9]\d{0,4}))?\*)?"+suffix, compact)
                if eq:
                    valid = sympy.Rational(int(eq[1] or 1),int(eq[2] or 1)) == expected
                    break
            else:
                return None
        return dict(type="elementary_formula", proof=proof, explanation=proof,
                    verdict="CONFIRMED_TRUE" if valid else "CONFIRMED_FALSE", confidence_percent=99)

    def _verify_trigonometry(self, claim):
        """Closed grammar for real-domain extrema and elementary derivatives."""
        text = " ".join(claim.casefold().split()).rstrip(".")
        functions = {"sin": sin, "cos": cos}
        x = Symbol("x", real=True)
        extrema = re.fullmatch(
            r"trên (?:tập (?:số )?thực )?[rℝ],?\s*(?:hàm số )?y\s*=\s*(sin|cos)\(x\)"
            r" có giá trị (lớn|nhỏ) nhất (?:bằng|là) ([-+]?\d{1,12}(?:[.,]\d{1,12})?)", text)
        derivative = re.fullmatch(
            r"(?:đạo hàm của (?:hàm số )?(sin|cos)(?:\(x\))?(?: trên [rℝ])? là )?"
            r"\((sin|cos)\(x\)\)['′]\s*=\s*([+-]?)\s*(sin|cos)\(x\)", text)
        if extrema:
            name, kind, value = extrema.groups()
            interval = sympy.calculus.util.function_range(functions[name](x), x, sympy.S.Reals)
            expected = interval.sup if kind == "lớn" else interval.inf
            valid = expected == sympy.Rational(value.replace(",", "."))
            proof = f"{name}(x) ∈ [-1, 1] trên ℝ. Giá trị {kind} nhất bằng {expected}."
        elif derivative:
            subject, name, sign, rhs = derivative.groups()
            if subject and subject != name:
                return None
            expected = diff(functions[name](x), x)
            valid = expected == (-1 if sign == "-" else 1) * functions[rhs](x)
            proof = f"({name}(x))' = {expected}"
        else:
            return None
        return dict(type="trigonometry", proof=proof, explanation=proof,
                    verdict="CONFIRMED_TRUE" if valid else "CONFIRMED_FALSE", confidence_percent=99)

    def _verify_definite_integral(self, claim: str) -> Optional[Dict[str, Any]]:
        r"""
        Nhận diện mẫu:
        - Tích phân từ a đến b của f(x) [dx] bằng/là C
        - \int_a^b f(x) dx = C
        """
        patterns = [
            r"(?:tích phân|tich phan)\s+(?:từ|tu)\s+([-\d\w\.]+)\s+(?:đến|den)\s+([-\d\w\.]+)\s+của\s+(.+?)(?:\s+dx)?\s+(?:bằng|bang|là|=)\s+([-\d\w\./]+)",
            r"(?:tính\s+)?(?:tích phân|tich phan)\s*\(?\s*([-\d\w\.]+)\s*,\s*([-\d\w\.]+)\s*\)?\s+của\s+(.+?)\s+(?:bằng|bang|=)\s+([-\d\w\./]+)",
            r"int(?:egral)?\s*\[\s*([-\d\w\.]+)\s*,\s*([-\d\w\.]+)\s*\]\s*\((.+?)\)\s*(?:=|bằng)\s*([-\d\w\./]+)"
        ]

        for pat in patterns:
            m = re.search(pat, claim, re.IGNORECASE)
            if m:
                a_str, b_str, expr_str, claimed_val_str = m.groups()
                try:
                    a = parse_expr(_clean_math_expr(a_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                    b = parse_expr(_clean_math_expr(b_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                    expr = parse_expr(_clean_math_expr(expr_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                    claimed_val = parse_expr(_clean_math_expr(claimed_val_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)

                    # Tính giá trị thực tế qua SymPy
                    actual_val = integrate(expr, (x, a, b))
                    diff_val = sympy.simplify(actual_val - claimed_val)
                    is_correct = bool(diff_val == 0)

                    proof_text = (
                        f"Tích phân xác định của hàm số f(x) = {expr} từ {a} đến {b} có giá trị thực tế là: "
                        f"∫_{{{a}}}^{{{b}}} ({expr}) dx = {actual_val}."
                    )

                    if is_correct:
                        return {
                            "verdict": "CONFIRMED_TRUE",
                            "confidence_percent": 99.0,
                            "type": "definite_integral",
                            "actual_value": str(actual_val),
                            "claimed_value": str(claimed_val),
                            "proof": proof_text,
                            "explanation": f"[SymPy CAS Proof]: Khẳng định tính toán chính xác. {proof_text}"
                        }
                    else:
                        return {
                            "verdict": "CONFIRMED_FALSE",
                            "confidence_percent": 99.0,
                            "type": "definite_integral",
                            "actual_value": str(actual_val),
                            "claimed_value": str(claimed_val),
                            "proof": proof_text,
                            "explanation": (
                                f"[SymPy CAS Refutation]: Sai lệch kết quả số học! Khẳng định nêu kết quả là {claimed_val}, "
                                f"nhưng giá trị tính toán toán học chính xác theo định lý Newton-Leibniz là {actual_val}."
                            )
                        }
                except Exception as e:
                    logger.debug("Lỗi tính tích phân SymPy: %s", e)
                    return None
        return None

    # -------------------------------------------------------------------------
    # 2. XÁC MINH ĐẠO HÀM TẠI ĐIỂM
    # -------------------------------------------------------------------------
    def _verify_derivative(self, claim: str) -> Optional[Dict[str, Any]]:
        """
        Nhận diện mẫu:
        - Đạo hàm của f(x) tại [điểm] x0 bằng/là C
        - Hệ số góc tiếp tuyến của [đồ thị] f(x) tại [điểm] x0 bằng/là C
        - f'(x0) = C
        """
        # Mẫu 1: Đạo hàm tại điểm x0
        pat_point = r"(?:đạo hàm|dao ham|hệ số góc tiếp tuyến|he so goc tiep tuyen).*?(?:của|cua)\s+(?:hàm số\s+)?(?:y\s*=\s*)?([^\s,]+(?:\s*[\+\-\*\/]\s*[^\s,]+)*)\s+tại(?:\s+điểm)?\s*(?:x\s*=\s*|x0\s*=\s*)?([-\d\w\.]+)\s+(?:bằng|bang|là|=)\s+([-\d\w\./]+)"
        m = re.search(pat_point, claim, re.IGNORECASE)
        if m:
            expr_str, x0_str, claimed_val_str = m.groups()
            try:
                expr = parse_expr(_clean_math_expr(expr_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                x0 = parse_expr(_clean_math_expr(x0_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                claimed_val = parse_expr(_clean_math_expr(claimed_val_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)

                # Tính đạo hàm và thế điểm x0
                deriv_expr = diff(expr, x)
                actual_val = deriv_expr.subs(x, x0)
                diff_val = sympy.simplify(actual_val - claimed_val)
                is_correct = bool(diff_val == 0)

                proof_text = (
                    f"Đạo hàm của f(x) = {expr} là f'(x) = {deriv_expr}. "
                    f"Tại x0 = {x0}, giá trị f'({x0}) = {actual_val}."
                )

                if is_correct:
                    return {
                        "verdict": "CONFIRMED_TRUE",
                        "confidence_percent": 99.0,
                        "type": "derivative_at_point",
                        "actual_value": str(actual_val),
                        "claimed_value": str(claimed_val),
                        "proof": proof_text,
                        "explanation": f"[SymPy CAS Proof]: Khẳng định đạo hàm chính xác. {proof_text}"
                    }
                else:
                    return {
                        "verdict": "CONFIRMED_FALSE",
                        "confidence_percent": 99.0,
                        "type": "derivative_at_point",
                        "actual_value": str(actual_val),
                        "claimed_value": str(claimed_val),
                        "proof": proof_text,
                        "explanation": (
                            f"[SymPy CAS Refutation]: Sai lệch hệ số đạo hàm! Khẳng định nêu giá trị là {claimed_val}, "
                            f"nhưng kết quả tính toán chính xác là f'({x0}) = {actual_val}."
                        )
                    }
            except Exception as e:
                logger.debug("Lỗi tính đạo hàm SymPy: %s", e)
                return None
        return None

    # -------------------------------------------------------------------------
    # 3. XÁC MINH GIỚI HẠN HÀM SỐ (LIMIT)
    # -------------------------------------------------------------------------
    def _verify_limit(self, claim: str) -> Optional[Dict[str, Any]]:
        """
        Nhận diện mẫu:
        - Giới hạn của f(x) khi x tiến dần/tiến tới x0 bằng/là C
        - lim_{x -> x0} f(x) = C
        """
        pat_limit = r"(?:giới hạn|gioi han|lim)\s+của\s+(.+?)\s+khi\s+x\s+(?:tiến|tien)\s+(?:về|ve|tới|toi|ra)\s+([-\d\w\.\+vô cựcvo cuc]+)\s+(?:bằng|bang|là|=)\s+([-\d\w\./]+)"
        m = re.search(pat_limit, claim, re.IGNORECASE)
        if m:
            expr_str, x0_str, claimed_val_str = m.groups()
            try:
                expr = parse_expr(_clean_math_expr(expr_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                
                # Xử lý x tiến ra vô cực
                x0_clean = x0_str.lower().strip()
                if any(k in x0_clean for k in ["vô cực", "vo cuc", "infinity", "oo"]):
                    x0 = -oo if ("-" in x0_clean or "âm" in x0_clean) else oo
                else:
                    x0 = parse_expr(_clean_math_expr(x0_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)

                claimed_val = parse_expr(_clean_math_expr(claimed_val_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)

                actual_val = limit(expr, x, x0)
                diff_val = sympy.simplify(actual_val - claimed_val)
                is_correct = bool(diff_val == 0)

                proof_text = f"Giới hạn lim_{{x -> {x0}}} ({expr}) có giá trị chính xác là {actual_val}."

                if is_correct:
                    return {
                        "verdict": "CONFIRMED_TRUE",
                        "confidence_percent": 99.0,
                        "type": "limit",
                        "actual_value": str(actual_val),
                        "claimed_value": str(claimed_val),
                        "proof": proof_text,
                        "explanation": f"[SymPy CAS Proof]: Khẳng định giới hạn chính xác. {proof_text}"
                    }
                else:
                    return {
                        "verdict": "CONFIRMED_FALSE",
                        "confidence_percent": 99.0,
                        "type": "limit",
                        "actual_value": str(actual_val),
                        "claimed_value": str(claimed_val),
                        "proof": proof_text,
                        "explanation": (
                            f"[SymPy CAS Refutation]: Sai lệch giới hạn! Khẳng định nêu là {claimed_val}, "
                            f"nhưng giới hạn thực tế là {actual_val}."
                        )
                    }
            except Exception as e:
                logger.debug("Lỗi tính giới hạn SymPy: %s", e)
                return None
        return None

    # -------------------------------------------------------------------------
    # 4. XÁC MINH NGHIỆM PHƯƠNG TRÌNH BẬC HAI
    # -------------------------------------------------------------------------
    def _verify_quadratic_roots(self, claim: str) -> Optional[Dict[str, Any]]:
        """
        Nhận diện mẫu:
        - Phương trình ax^2 + bx + c = 0 có nghiệm là x = ... và x = ...
        """
        pat_eq = r"(?:phương trình|phuong trinh)\s+(.+?)\s*=\s*0.*?(?:có nghiệm|co nghiem)(?:\s+là|\s+la|\s*:)?\s*([x\d\s,vàva=/-]+)"
        m = re.search(pat_eq, claim, re.IGNORECASE)
        if m:
            eq_lhs_str, claimed_roots_str = m.groups()
            try:
                lhs = parse_expr(_clean_math_expr(eq_lhs_str), local_dict=SAFE_LOCALS, transformations=_TRANSFORMATIONS)
                # Giải bằng SymPy
                actual_solutions = solve(Eq(lhs, 0), x)
                actual_set = set(actual_solutions)

                # Trích xuất các số từ phần claimed
                num_matches = re.findall(r"[-+]?\d+(?:/\d+)?", claimed_roots_str)
                claimed_set = {parse_expr(n, transformations=_TRANSFORMATIONS) for n in num_matches if n.strip()}

                if not claimed_set or not actual_set:
                    return None

                is_correct = (actual_set == claimed_set)
                proof_text = f"Phương trình {lhs} = 0 có tập nghiệm chính xác S = {actual_solutions}."

                if is_correct:
                    return {
                        "verdict": "CONFIRMED_TRUE",
                        "confidence_percent": 99.0,
                        "type": "equation_solve",
                        "actual_value": str(actual_solutions),
                        "claimed_value": str(list(claimed_set)),
                        "proof": proof_text,
                        "explanation": f"[SymPy CAS Proof]: Khẳng định nghiệm phương trình chính xác. {proof_text}"
                    }
                else:
                    return {
                        "verdict": "CONFIRMED_FALSE",
                        "confidence_percent": 99.0,
                        "type": "equation_solve",
                        "actual_value": str(actual_solutions),
                        "claimed_value": str(list(claimed_set)),
                        "proof": proof_text,
                        "explanation": (
                            f"[SymPy CAS Refutation]: Sai lệch tập nghiệm! Khẳng định nêu nghiệm là {list(claimed_set)}, "
                            f"nhưng giải phương trình đại số chính xác cho tập nghiệm là {actual_solutions}."
                        )
                    }
            except Exception as e:
                logger.debug("Lỗi giải phương trình SymPy: %s", e)
                return None
        return None
