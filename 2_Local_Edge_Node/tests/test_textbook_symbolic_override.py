"""
Unit test tích hợp cho tín hiệu symbolic equivalence (SymPy) trong
TextbookVerifier.match()/decide() (2026-10-02).
"""

import os
import sys
import tempfile
import types

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
for _p in (_EDGE_NODE_DIR, os.path.join(_EDGE_NODE_DIR, "nlp_engine"), os.path.dirname(_EDGE_NODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nlp_engine
from nlp_engine.base_verifier import Evidence
from nlp_engine.textbook_verifier import TextbookVerifier


class _FakeDetector:
    _next_batch = None

    def detect_batch(self, pairs):
        return _FakeDetector._next_batch


def _ev(text, tier=1):
    return Evidence(
        text=text,
        source_url=None,
        tier=tier,
        origin="textbook_corpus",
        extra={"textbook_name": "Toán 10", "similarity": 0.9},
    )


def test_textbook_symbolic_override():
    orig_det_mod = sys.modules.get("nlp_engine.detector")
    orig_pkg_det = getattr(nlp_engine, "detector", None)
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name

    try:
        _fake_mod = types.ModuleType("nlp_engine.detector")
        _fake_mod.HallucinationDetector = _FakeDetector
        sys.modules["nlp_engine.detector"] = _fake_mod
        nlp_engine.detector = _fake_mod

        tv = TextbookVerifier(db_path)

        # 1. Đổi dấu công thức nghiệm -> symbolic override lật thành CONFIRMED_FALSE
        ev_quadratic = _ev("Công thức nghiệm là x=(-b+can(b^2-4ac))/2a, với a khác 0.")
        claim_wrong = "Công thức nghiệm là x=(-b-can(b^2-4ac))/2a, với a khác 0."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.978}]
        matches = tv.match(claim_wrong, [ev_quadratic])
        assert matches[0].symbolic_contradiction is True
        result = tv.decide(claim_wrong, matches)
        assert result.verdict == "CONFIRMED_FALSE"
        assert "Ghi đè" in result.explanation or "SymPy" in result.explanation

        # 2. Claim đúng -> symbolic_contradiction=False -> CONFIRMED_TRUE
        claim_right = "Công thức nghiệm là x=(-b+can(b^2-4ac))/2a, với a khác 0."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.95}]
        matches2 = tv.match(claim_right, [ev_quadratic])
        assert matches2[0].symbolic_contradiction is False
        result2 = tv.decide(claim_right, matches2)
        assert result2.verdict == "CONFIRMED_TRUE"
        assert "Ghi đè" not in result2.explanation

        # 3. Văn xuôi không có dấu '=' (F(a) trừ F(b)) -> symbolic=None, Lớp 3 bắt đúng
        ev_prose = _ev(
            "Tích phân xác định của hàm số f(x) trên đoạn [a, b] bằng F(b) - F(a), "
            "với F là một nguyên hàm của f."
        )
        claim_prose_wrong = "Tích phân xác định của hàm số f(x) trên đoạn [a,b] bằng F(a) trừ F(b)."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.93}]
        matches3 = tv.match(claim_prose_wrong, [ev_prose])
        assert matches3[0].symbolic_contradiction is None
        assert matches3[0].kg_contradiction is None
        assert matches3[0].lexicon_contradiction is True
        result3 = tv.decide(claim_prose_wrong, matches3)
        assert result3.verdict == "CONFIRMED_FALSE"

        # 4. Thiếu hệ số '2' trong định lý sin -> symbolic override bắt đúng
        ev_sine = _ev("Định lý sin: a/sin(A)=b/sin(B)=c/sin(C)=2R.")
        claim_sine_wrong = "Định lý sin: a/sin(A)=b/sin(B)=c/sin(C)=R."
        _FakeDetector._next_batch = [{"label": "ENTAILMENT", "score": 0.88}]
        matches4 = tv.match(claim_sine_wrong, [ev_sine])
        assert matches4[0].symbolic_contradiction is True
        result4 = tv.decide(claim_sine_wrong, matches4)
        assert result4.verdict == "CONFIRMED_FALSE"
    finally:
        _FakeDetector._next_batch = None
        if orig_det_mod is not None:
            sys.modules["nlp_engine.detector"] = orig_det_mod
            nlp_engine.detector = orig_pkg_det or orig_det_mod
        else:
            sys.modules.pop("nlp_engine.detector", None)
        try:
            os.unlink(db_path)
        except OSError:
            pass


if __name__ == "__main__":
    test_textbook_symbolic_override()
    print("TAT CA UNIT TEST TICH HOP SYMBOLIC OVERRIDE PASSED")
