"""Generic quantity and formula consistency guard.

Added after the blind evaluation (benchmarks/blind_v0) showed that DD-MSV confirmed
altered statutory numbers and altered textbook formulas that no curated micro-slot covered.
Instead of one slot per provision, the guard compares, for any claim/evidence pair:

  1. Quantities with a unit (percent, days, hours, months, years of age, weeks, minutes).
     If the evidence states values for a unit and the claim states a value for the same
     unit that the evidence does not contain, the claim conflicts with the evidence.
  2. Equations `LHS = RHS`. If the evidence defines the same left-hand side with a
     different right-hand side (checked symbolically with SymPy when both sides parse,
     otherwise by normalised string), the claim conflicts.
  3. Comparator polarity ("lớn hơn"/"nhỏ hơn" in the claim against `>`/`<` in the evidence).

The guard only ever turns a confirmation into a refutation when it finds an explicit
conflict with the supplied evidence; it never turns a refutation into a confirmation.
Idea follows number-aware claim verification (e.g. QuanTemp, Venktesh et al., 2024) and
symbolic equivalence checking of formulas.
"""
import re
from typing import Dict, List, Optional, Tuple

UNIT_PATTERN = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|phần trăm|ngày|giờ|tháng|tuổi|tuần|phút)", re.IGNORECASE)
NUM_PATTERN_DAYS = re.compile(r"\b0+(\d)\b")
STOP_ASCII = {"khi", "hai", "ba", "ta", "cho", "can", "bao", "tu", "cu", "ca", "vao", "to", "the", "and"}
MATHY_WORD = re.compile(r"^[A-Za-z0-9_\^\*\+\-/\(\)'!\.,;=<>|]+$")


def _norm_unit(u: str) -> str:
    u = u.lower()
    return "%" if u in ("%", "phần trăm") else u


def extract_quantities(text: str) -> Dict[str, set]:
    out: Dict[str, set] = {}
    for num, unit in UNIT_PATTERN.findall(text):
        v = float(num.replace(",", "."))
        out.setdefault(_norm_unit(unit), set()).add(v)
    return out


def quantity_conflicts(claim: str, evidence: str) -> List[str]:
    cq, eq = extract_quantities(claim), extract_quantities(evidence)
    reasons = []
    for unit, vals in cq.items():
        if unit in eq:
            missing = sorted(v for v in vals if v not in eq[unit])
            if missing:
                reasons.append(f"quantity {missing} {unit} not in evidence {sorted(eq[unit])}")
    return reasons


def _balance(expr: str) -> str:
    depth, cut = 0, None
    stack = []
    for i, ch in enumerate(expr):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                return expr[:i]
    if stack:
        expr = expr[: stack[0]]
    return expr


def _chunks(text: str) -> List[str]:
    words, cur, out = text.split(), [], []
    for w in words:
        core = w.rstrip(":")
        if core and MATHY_WORD.match(core) and core.lower().strip(".,;") not in STOP_ASCII:
            cur.append(core)
            if core != w:
                out.append(" ".join(cur))
                cur = []
        else:
            if cur:
                out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def extract_equations(text: str) -> Dict[str, List[str]]:
    eqs: Dict[str, List[str]] = {}
    for ch in _chunks(text):
        if "=" not in ch or any(op in ch for op in ("<=", ">=", "==")):
            continue
        parts = [p.strip(" .,;") for p in ch.split("=")]
        if len(parts) < 2 or not parts[0]:
            continue
        rhs = [re.split(r"[<>]", _balance(p))[0].strip(" .,;") for p in parts[1:]]
        rhs = [r for r in rhs if r]
        if rhs:
            eqs.setdefault(_key(parts[0]), []).extend(rhs)
    return eqs


def _key(s: str) -> str:
    return re.sub(r"\s+", "", s.lower())


def _surface(s: str) -> str:
    s = s.lower().replace("*", "").replace(" ", "").replace("·", "")
    return s


def _sym_equal(a: str, b: str) -> Optional[bool]:
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                                implicit_multiplication_application, factorial_notation)
        tr = standard_transformations + (implicit_multiplication_application, factorial_notation)
        ea = parse_expr(a.replace("^", "**"), transformations=tr)
        eb = parse_expr(b.replace("^", "**"), transformations=tr)
        return bool(sp.simplify(ea - eb) == 0)
    except Exception:
        return None


def equation_conflicts(claim: str, evidence: str) -> List[str]:
    ceq, eeq = extract_equations(claim), extract_equations(evidence)
    reasons = []
    for lhs, crhs in ceq.items():
        if lhs not in eeq:
            continue
        for r in crhs:
            matched = False
            for e in eeq[lhs]:
                if _surface(r) == _surface(e):
                    matched = True
                    break
                se = _sym_equal(r, e)
                if se:
                    matched = True
                    break
            if not matched:
                reasons.append(f"{lhs} = {r} differs from evidence {eeq[lhs]}")
    return reasons


def comparator_conflicts(claim: str, evidence: str) -> List[str]:
    c = claim.lower()
    pol = {"lớn hơn": ">", "nhỏ hơn": "<"}
    cl = {sym for w, sym in pol.items() if re.search(w + r"\s*(?:0|không)\b", c)}
    ev = set(re.findall(r"([<>])\s*0\b", evidence))
    if len(cl) == 1 and len(ev) == 1 and cl != ev:
        return [f"comparator {cl} against evidence {ev}"]
    return []


def check_consistency(claim: str, evidence_texts: List[str]) -> Dict[str, object]:
    """Conflict if any evidence text explicitly conflicts and none fully agrees."""
    cq, ceq = extract_quantities(claim), extract_equations(claim)
    conflicts, agree = [], False
    for ev in evidence_texts:
        r = quantity_conflicts(claim, ev) + equation_conflicts(claim, ev) + comparator_conflicts(claim, ev)
        comparable = (set(cq) & set(extract_quantities(ev))) or (set(ceq) & set(extract_equations(ev))) \
            or bool(re.search(r"(lớn|nhỏ) hơn", claim.lower()) and re.search(r"[<>]\s*0", ev))
        if r:
            conflicts.extend(r)
        elif comparable:
            agree = True
    return {"conflict": bool(conflicts) and not agree, "reasons": conflicts}
