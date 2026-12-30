"""
Unit test cho classify_volatility_nli() (2026-09-26, lần 4) — chế độ MỚI,
TÁI SỬ DỤNG kỹ thuật NLI zero-shot entailment (Yin, Hay & Roth 2019) đã dùng
cho domain_router.py v3, áp dụng cho bài toán phân loại KHÁC (ổn định/biến
động thay vì news/textbook).
"""

import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
for _p in (_EDGE_NODE_DIR, os.path.join(_EDGE_NODE_DIR, "nlp_engine"), os.path.dirname(_EDGE_NODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import configs.config as config
import nlp_engine.detector as detector
import nlp_engine.temporal_validity as tv


class FakeNLIModel:
    """Giả lập CrossEncoder.predict(pairs) -> logits (N, 3) thô (trước softmax)."""

    def __init__(self, logits_by_hypothesis: dict):
        self.logits_by_hypothesis = logits_by_hypothesis

    def predict(self, pairs):
        out = []
        for _premise, hypothesis in pairs:
            out.append(self.logits_by_hypothesis[hypothesis])
        return np.array(out)


def test_classify_volatility_nli():
    orig_load_model = detector._load_model
    orig_model = getattr(detector, "_model", None)
    orig_threshold = config.TEMPORAL_VOLATILITY_NLI_THRESHOLD
    orig_mode = config.TEMPORAL_VOLATILITY_MODE

    try:
        detector._load_model = lambda: None
        config.TEMPORAL_VOLATILITY_NLI_THRESHOLD = 0.5

        # 1. Claim BIẾN ĐỘNG rõ (entailment cao cho hypothesis VOLATILE) -> VOLATILE
        detector._model = FakeNLIModel({
            tv.NLI_HYPOTHESIS_STABLE: [3.0, 0.5, 0.5],
            tv.NLI_HYPOTHESIS_VOLATILE: [0.5, 6.0, 0.5],
        })
        result, debug = tv.classify_volatility_nli("giá bạc thế giới biến động mạnh trong phiên hôm nay")
        assert result == tv.Volatility.VOLATILE, f"entailment cao voi hypothesis VOLATILE phai ra VOLATILE, duoc {result}"
        assert debug["mode"] == "nli_entailment"
        assert debug["volatile_entailment"] > debug["stable_entailment"]

        # 2. Claim ỔN ĐỊNH rõ (entailment cao cho hypothesis STABLE) -> STABLE
        detector._model = FakeNLIModel({
            tv.NLI_HYPOTHESIS_STABLE: [0.5, 6.0, 0.5],
            tv.NLI_HYPOTHESIS_VOLATILE: [3.0, 0.5, 0.5],
        })
        result2, _ = tv.classify_volatility_nli("định lý Pytago đã được chứng minh từ thời cổ đại")
        assert result2 == tv.Volatility.STABLE, f"entailment cao voi hypothesis STABLE phai ra STABLE, duoc {result2}"

        # 3. Cả 2 đều dưới ngưỡng (mơ hồ) -> mặc định STABLE
        detector._model = FakeNLIModel({
            tv.NLI_HYPOTHESIS_STABLE: [1.0, -2.0, 1.0],
            tv.NLI_HYPOTHESIS_VOLATILE: [1.0, -2.0, 1.0],
        })
        result3, _ = tv.classify_volatility_nli("claim mo ho khong ro loai nao")
        assert result3 == tv.Volatility.STABLE

        # 4. NLI model chưa cài -> tự động lùi về keyword, không crash
        detector._model = "fallback"
        result4, debug4 = tv.classify_volatility_nli("giá vàng hôm nay tăng mạnh")
        assert result4 == tv._classify_volatility_keyword("giá vàng hôm nay tăng mạnh")
        assert debug4["fallback"] == "nli_model_unavailable_used_keyword"

        # 5. Dispatcher classify_volatility() chọn đúng mode theo TEMPORAL_VOLATILITY_MODE
        config.TEMPORAL_VOLATILITY_MODE = "keyword"
        assert tv.classify_volatility("giá vàng hôm nay tăng mạnh") == tv._classify_volatility_keyword("giá vàng hôm nay tăng mạnh")
        assert tv.last_volatility_debug["mode"] == "keyword"

        config.TEMPORAL_VOLATILITY_MODE = "nli_entailment"
        detector._model = FakeNLIModel({
            tv.NLI_HYPOTHESIS_STABLE: [3.0, 0.5, 0.5],
            tv.NLI_HYPOTHESIS_VOLATILE: [0.5, 6.0, 0.5],
        })
        result5 = tv.classify_volatility("giá bạc thế giới biến động mạnh")
        assert result5 == tv.Volatility.VOLATILE
        assert tv.last_volatility_debug["mode"] == "nli_entailment"
    finally:
        detector._load_model = orig_load_model
        detector._model = orig_model
        config.TEMPORAL_VOLATILITY_NLI_THRESHOLD = orig_threshold
        config.TEMPORAL_VOLATILITY_MODE = orig_mode


if __name__ == "__main__":
    test_classify_volatility_nli()
    print("TAT CA UNIT TEST classify_volatility_nli() (v2, Yin/Hay/Roth 2019) PASSED")
