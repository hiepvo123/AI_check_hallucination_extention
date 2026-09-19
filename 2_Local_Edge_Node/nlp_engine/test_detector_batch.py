import sys, os
sys.path.insert(0, "/tmp/repo_sim2/FL_basic/2_Local_Edge_Node")
sys.path.insert(0, "/tmp/repo_sim2/FL_basic")

import numpy as np

import nlp_engine.detector as detector


# ============================================================
# Fake NLI cross-encoder - tra ve RAW LOGITS (truoc softmax), dung
# _model.predict(list_of_pairs) -> np.ndarray shape (N, 3), dung thu tu
# nhan that cua model: 0=CONTRADICTION, 1=ENTAILMENT, 2=NEUTRAL.
# Gan truc tiep vao detector._model TRUOC KHI tao instance, de _load_model()
# thay _model da khac None va KHONG co gang load model that (khong the co
# model that/mang trong sandbox nay).
# ============================================================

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
    """Tao 1 HallucinationDetector voi model NLI GIA LAP, bo qua hoan toan
    viec load model that va goi mang LoRA (dat _lora_loaded=True truoc de
    detect_batch() khong tu goi reload_lora_weights() ra Global Server)."""
    detector._model = FakeModel(logits_batch)
    detector._lora_model = None  # khong test nhanh LoRA ensemble o day
    # Reset singleton de __init__ chay lai voi _model gia lap moi
    detector.HallucinationDetector._instance = None
    d = detector.HallucinationDetector()
    d._lora_loaded = True  # bo qua goi mang toi Global Server trong batch
    return d


# ============================================================
# 1. Truong hop CONTRADICTION thang -> "score" phai bang contradiction_score
#    (hanh vi nay dung ca truoc va sau fix, nen phai van dung sau khi sua).
# ============================================================
logits_contradiction_wins = [4.0, 0.5, 0.5]  # -> CONTRADICTION ap dao
probs = softmax(np.array(logits_contradiction_wins))
d = make_detector([logits_contradiction_wins])
res = d.detect_batch([("prompt bat ky", "response mau thuan voi prompt")])
assert len(res) == 1
r = res[0]
assert r["label"] == "CONTRADICTION"
assert abs(r["score"] - round(float(probs[0]), 4)) < 1e-6, \
    f"score phai bang xac suat CONTRADICTION khi label la CONTRADICTION, duoc {r}"
assert abs(r["contradiction_score"] - round(float(probs[0]), 4)) < 1e-6
assert r["is_hallucination"] == (float(probs[0]) >= d.threshold)
print("Case 1 (CONTRADICTION thang): score == contradiction_score -> OK (dung ca truoc/sau fix)")


# ============================================================
# 2. Truong hop ENTAILMENT thang, contradiction_score THAP -> day chinh la
#    BUG da bao cao: truoc fix, "score" se BI BAO CAO SAI thanh
#    contradiction_score (thap) thay vi entailment_score (cao) -> lam
#    NewsVerifier.match() loai nham evidence lien quan that.
# ============================================================
logits_entailment_wins = [0.2, 4.0, 0.3]  # -> ENTAILMENT ap dao, CONTRADICTION rat thap
probs2 = softmax(np.array(logits_entailment_wins))
d2 = make_detector([logits_entailment_wins])
res2 = d2.detect_batch([("prompt bat ky", "response khop voi prompt")])
r2 = res2[0]
assert r2["label"] == "ENTAILMENT"
expected_entailment_score = round(float(probs2[1]), 4)
expected_contradiction_score = round(float(probs2[0]), 4)
assert expected_entailment_score > expected_contradiction_score, \
    "test setup phai dam bao entailment_score >> contradiction_score de phan biet duoc bug"
assert abs(r2["score"] - expected_entailment_score) < 1e-6, (
    f"BUG TAI HIEN: score={r2['score']} nhung dung ra phai ~{expected_entailment_score} "
    f"(xac suat ENTAILMENT, nhan da thang), khong phai contradiction_score="
    f"{expected_contradiction_score}"
)
assert abs(r2["contradiction_score"] - expected_contradiction_score) < 1e-6, \
    "contradiction_score van phai duoc tra kem rieng, khong doi"
assert r2["is_hallucination"] is False, \
    "is_hallucination phai dua tren contradiction_score (thap), khong phai score (cao)"
print("Case 2 (ENTAILMENT thang, day la bug goc): score == entailment_score, KHONG con bang contradiction_score -> OK (fix dung)")


# ============================================================
# 3. Truong hop NEUTRAL thang -> "score" phai bang neutral_score.
# ============================================================
logits_neutral_wins = [0.3, 0.3, 4.0]
probs3 = softmax(np.array(logits_neutral_wins))
d3 = make_detector([logits_neutral_wins])
res3 = d3.detect_batch([("prompt bat ky", "response khong lien quan ro rang")])
r3 = res3[0]
assert r3["label"] == "NEUTRAL"
assert abs(r3["score"] - round(float(probs3[2]), 4)) < 1e-6, \
    f"score phai bang xac suat NEUTRAL khi label la NEUTRAL, duoc {r3}"
print("Case 3 (NEUTRAL thang): score == neutral_score -> OK")


# ============================================================
# 4. Batch nhieu cap cung luc - dam bao thu tu ket qua khop dung thu tu input
#    va tung phan tu duoc tinh doc lap dung (khong bi lech do zip sai).
# ============================================================
logits_batch = [
    logits_contradiction_wins,  # -> CONTRADICTION
    logits_entailment_wins,     # -> ENTAILMENT
    logits_neutral_wins,        # -> NEUTRAL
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
print("Case 4 (batch 3 cap tron lan): thu tu va gia tri tung phan tu dung doc lap -> OK")

print("\n" + "=" * 60)
print("TAT CA UNIT TEST detect_batch() BUGFIX PASSED")
print("Da tai hien dung bug goc (Case 2: ENTAILMENT thang nhung score bi bao")
print("cao thanh contradiction_score thap) va xac nhan fix tra ve dung xac")
print("suat cua nhan THANG cho moi truong hop CONTRADICTION/ENTAILMENT/NEUTRAL,")
print("dong thoi giu contradiction_score/is_hallucination dung y nghia goc.")
print("=" * 60)
