"""Replay only the oracle decomposition stage on Suite C, without NLI."""
from pathlib import Path
import json
import sys
from compound_metrics import audit

root = Path(__file__).resolve().parents[1]
node = root/"2_Local_Edge_Node"
sys.path[:0] = [str(root), str(node)]
from nlp_engine.vn_hierarchical_decomposer import decompose_and_pinpoint_vietnamese_claim

cases = list(map(json.loads,(node/"datasets/vn_mixed_compound_30.jsonl").read_text(encoding="utf8").splitlines()))
outputs = {}
for c in cases:
    ev = c["evidences"]
    fresh = [e for e in ev if "age_hours" in e and e["age_hours"] <= 24]
    if fresh and any(e.get("age_hours",0)>24 for e in ev):
        ev = fresh
    dec = decompose_and_pinpoint_vietnamese_claim(ev[0]["text"], c["claim"], evidence_sources=ev, domain=c["primary_domain"])
    outputs[c["id"]] = dict(decomp=dec, verdict=None)
report = audit(cases, outputs)
report["scope"] = "Suite C oracle decomposition only, no final verdict"
for row in report["audit_rows"]:
    dec = outputs[row["id"]]["decomp"]
    row["evidence_verdicts"] = [p["evidence_verdict"] for p in dec["propositions"]]
    row["unknown_weight_pct"] = dec["unknown_weight_pct"]
    row["direct_support_pct"] = dec["direct_support_pct"]
(root/"report/followup_compound.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
print({k:v for k,v in report.items() if k!="audit_rows"})
