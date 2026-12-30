"""
Unit test fl_calibration.apply_calibration — chạy trực tiếp:
    python 2_Local_Edge_Node/tests/test_fl_calibration.py
Dùng prob_fn/enabled giả lập (không cần model/server) -> chỉ kiểm tra LOGIC
(mặc định tắt, chỉ hạ, không đảo, bỏ qua khi LoRA chưa train), KHÔNG đo hiệu quả thật.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from nlp_engine.base_verifier import VerificationResult
from nlp_engine.fl_calibration import apply_calibration


def _res(verdict, conf):
    return VerificationResult(verdict=verdict, confidence_percent=conf,
                              matches_used=[], explanation="base", domain="textbook")


def test_disabled_returns_same_object():
    r = _res("CONFIRMED_FALSE", 90.0)
    assert apply_calibration("c", r, prob_fn=lambda t: 0.0, enabled=False) is r


def test_untrained_lora_is_ignored():
    r = _res("CONFIRMED_FALSE", 90.0)
    assert apply_calibration("c", r, prob_fn=lambda t: None, enabled=True) is r


def test_agreement_no_change():
    r = _res("CONFIRMED_FALSE", 90.0)
    assert apply_calibration("c", r, prob_fn=lambda t: 0.9, enabled=True) is r
    r = _res("CONFIRMED_TRUE", 90.0)
    assert apply_calibration("c", r, prob_fn=lambda t: 0.1, enabled=True) is r


def test_false_verdict_disagree_lowers_confidence_only():
    r = _res("CONFIRMED_FALSE", 95.0)
    out = apply_calibration("c", r, prob_fn=lambda t: 0.05, enabled=True)
    assert out.verdict == "CONFIRMED_FALSE" and out.confidence_percent == 57.0  # 95*0.6
    assert "FL calibration" in out.explanation and r.confidence_percent == 95.0


def test_big_drop_becomes_insufficient():
    r = _res("CONFIRMED_TRUE", 70.0)  # 70*0.6 = 42 < 50
    out = apply_calibration("c", r, prob_fn=lambda t: 0.95, enabled=True)
    assert out.verdict == "INSUFFICIENT_EVIDENCE" and out.confidence_percent == 42.0


def test_never_flips_or_upgrades():
    for v in ("INSUFFICIENT_EVIDENCE", "CONTESTED", "OUT_OF_SCOPE"):
        r = _res(v, 50.0)
        assert apply_calibration("c", r, prob_fn=lambda t: 0.0, enabled=True) is r
    for p in (0.0, 0.5, 1.0):
        for v in ("CONFIRMED_TRUE", "CONFIRMED_FALSE"):
            out = apply_calibration("c", _res(v, 99.0), prob_fn=lambda t, p=p: p, enabled=True)
            assert out.verdict in (v, "INSUFFICIENT_EVIDENCE")
            assert out.confidence_percent <= 99.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: OK")
    print("TAT CA UNIT TEST fl_calibration PASSED")

