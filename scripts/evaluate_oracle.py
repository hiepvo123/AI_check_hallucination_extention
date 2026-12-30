"""Replay DD-MSV only on Suites A+C, or score the raw predictions of a previous run."""
from pathlib import Path
import argparse
import json
import os
from compound_metrics import audit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"report/week1_oracle_raw.jsonl"


def infer(cases):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import run_chapter4_experiments as r
    verifiers = [v(r.DB_PATH) for v in (r.LawVerifier, r.NewsVerifier, r.TextbookVerifier)]
    memo = {}
    with RAW.open("w", encoding="utf8") as stream:
        for c in cases:
            for ev in c["evidences"]:
                pair = ev["text"], c["claim"]
                if pair not in memo:
                    memo[pair] = r.compute_live_nli_for_pair(*pair)
            out = r.run_method_on_case(c, memo, *verifiers)
            print(json.dumps([c["id"],out], ensure_ascii=False, default=str), file=stream, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    mixed, single = [list(map(json.loads, (ROOT/"2_Local_Edge_Node/datasets"/(name+".jsonl")).read_text(encoding="utf8").splitlines()))
                     for name in ("vn_mixed_compound_30", "vn_hallucination_benchmark_150")]
    cases = mixed + single
    if not args.score_only:
        infer(cases)
    outputs = dict(map(json.loads, RAW.read_text(encoding="utf8").splitlines()))
    if len(outputs) != len(cases) or set(outputs) != {c["id"] for c in cases}:
        raise ValueError("Incomplete or duplicate case IDs")
    rows = [dict(id=c["id"], gold=c["gold"], verdict=outputs[c["id"]]["verdict"]) for c in cases]
    report = dict(mode="oracle_domain_and_evidence", evaluated=len(rows),
                  correct=sum(r["gold"]==r["verdict"] for r in rows),
                  compound=audit(mixed, outputs), rows=rows)
    (ROOT/"report/week1_oracle.json").write_text(json.dumps(report, ensure_ascii=False,indent=2),encoding="utf8")
    print(report["correct"], report["compound"]["span_repair_localized_count"])


if __name__ == "__main__":
    main()
