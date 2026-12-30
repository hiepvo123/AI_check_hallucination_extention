import sys
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..')))

from nlp_engine.textbook_verifier import TextbookVerifier

v = TextbookVerifier('2_Local_Edge_Node/local_database.db')
# Mock live search to be offline/empty
v._live_search_fallback = lambda c: []

cases = [
    ('tb_032', 'Tích phân xác định của hàm số f(x) trên đoạn [a,b] bằng F(a) trừ F(b).', True),
    ('tb_038', 'Trong không gian Oxyz, khoảng cách giữa hai điểm A và B được tính bằng tổng (x2-x1)+(y2-y1)+(z2-z1).', True),
    ('tb_042', 'Nước có công thức hóa học là H2O, gồm 2 nguyên tử hydro liên kết với 1 nguyên tử oxy.', False),
    ('tb_050', 'Áp suất khí quyển tiêu chuẩn ở mực nước biển xấp xỉ 101.325 Pascal.', False),
]

for cid, claim, expected_hall in cases:
    print(f"\n{'='*20} {cid} {'='*20}")
    print(f"Claim: {claim}")
    print(f"Expected Hallucination: {expected_hall}")
    evs = v.retrieve_evidence(claim)
    print(f"Evidences retrieved: {len(evs)}")
    for e in evs:
        print(f"  - sim={e.extra.get('similarity', 0):.3f} | text={e.text}")
    matches = v.match(claim, evs)
    for m in matches:
        print(f"  Match: label={m.nli_label}, sym={m.symbolic_contradiction}, kg={m.kg_contradiction}, lex={m.lexicon_contradiction}, rel={m.relevance_score:.3f}")
    result = v.decide(claim, matches)
    print(f"Verdict: {result.verdict} (conf={result.confidence_percent}%)")
    pred_hall = True if result.verdict == "CONFIRMED_FALSE" else (False if result.verdict == "CONFIRMED_TRUE" else None)
    covered = result.verdict in ("CONFIRMED_TRUE", "CONFIRMED_FALSE")
    print(f"Covered: {covered}, Pred Hall: {pred_hall}, Correct: {pred_hall == expected_hall if covered else 'ABSTAIN'}")
