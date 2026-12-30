import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
for _p in (_EDGE_NODE_DIR, os.path.join(_EDGE_NODE_DIR, "nlp_engine"), os.path.dirname(_EDGE_NODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import nlp_engine.detector as detector


class FakeModel:
    def __init__(self, logits_batch):
        self._logits_batch = logits_batch

    def predict(self, pairs):
        assert len(pairs) == len(self._logits_batch), \
            "so cap prompt-response phai khop so logits gia lap da chuan bi"
        return np.array(self._logits_batch)


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def make_detector(logits_batch):
    """Tao 1 HallucinationDetector voi model NLI GIA LAP, bo qua load model that va goi mang LoRA."""
    detector._model = FakeModel(logits_batch)
    detector._lora_model = None
    detector.HallucinationDetector._instance = None
    d = detector.HallucinationDetector()
    d._lora_loaded = True
    return d


def test_detector_batch_scores():
    orig_model = getattr(detector, "_model", None)
    orig_lora = getattr(detector, "_lora_model", None)
    orig_instance = getattr(detector.HallucinationDetector, "_instance", None)

    try:
        # 1. CONTRADICTION thắng -> score == contradiction_score
        logits_contradiction_wins = [4.0, 0.5, 0.5]
        probs = softmax(np.array(logits_contradiction_wins))
        d = make_detector([logits_contradiction_wins])
        res = d.detect_batch([("prompt bat ky", "response mau thuan voi prompt")])
        assert len(res) == 1
        r = res[0]
        assert r["label"] == "CONTRADICTION"
        assert abs(r["score"] - round(float(probs[0]), 4)) < 1e-6
        assert abs(r["contradiction_score"] - round(float(probs[0]), 4)) < 1e-6
        assert r["is_hallucination"] == (float(probs[0]) >= d.threshold)

        # 2. ENTAILMENT thắng, contradiction_score thấp -> score == entailment_score
        logits_entailment_wins = [0.2, 4.0, 0.3]
        probs2 = softmax(np.array(logits_entailment_wins))
        d2 = make_detector([logits_entailment_wins])
        res2 = d2.detect_batch([("prompt bat ky", "response khop voi prompt")])
        r2 = res2[0]
        assert r2["label"] == "ENTAILMENT"
        expected_entailment_score = round(float(probs2[1]), 4)
        expected_contradiction_score = round(float(probs2[0]), 4)
        assert expected_entailment_score > expected_contradiction_score
        assert abs(r2["score"] - expected_entailment_score) < 1e-6
        assert abs(r2["contradiction_score"] - expected_contradiction_score) < 1e-6
        assert r2["is_hallucination"] is False

        # 3. NEUTRAL thắng -> score == neutral_score
        logits_neutral_wins = [0.3, 0.3, 4.0]
        probs3 = softmax(np.array(logits_neutral_wins))
        d3 = make_detector([logits_neutral_wins])
        res3 = d3.detect_batch([("prompt bat ky", "response khong lien quan ro rang")])
        r3 = res3[0]
        assert r3["label"] == "NEUTRAL"
        assert abs(r3["score"] - round(float(probs3[2]), 4)) < 1e-6

        # 4. Batch nhiều cặp cùng lúc
        logits_batch = [
            logits_contradiction_wins,
            logits_entailment_wins,
            logits_neutral_wins,
        ]
        d4 = make_detector(logits_batch)
        res4 = d4.detect_batch([
            ("p1", "r1 mau thuan"),
            ("p2", "r2 khop"),
            ("p3", "r3 khong ro"),
        ])
        assert [r["label"] for r in res4] == ["CONTRADICTION", "ENTAILMENT", "NEUTRAL"]
        assert abs(res4[0]["score"] - round(float(softmax(np.array(logits_contradiction_wins))[0]), 4)) < 1e-6
        assert abs(res4[1]["score"] - round(float(softmax(np.array(logits_entailment_wins))[1]), 4)) < 1e-6
        assert abs(res4[2]["score"] - round(float(softmax(np.array(logits_neutral_wins))[2]), 4)) < 1e-6
    finally:
        detector._model = orig_model
        detector._lora_model = orig_lora
        detector.HallucinationDetector._instance = orig_instance


if __name__ == "__main__":
    test_detector_batch_scores()
    print("TAT CA UNIT TEST detect_batch() BUGFIX PASSED")
