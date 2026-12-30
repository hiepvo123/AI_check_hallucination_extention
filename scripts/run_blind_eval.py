"""Run the frozen system once on the blind set and report metrics with uncertainty.

Usage:
  python scripts/run_blind_eval.py --freeze      # write SHA-256 manifest of the code under test
  python scripts/run_blind_eval.py               # verify manifest, infer, score, write report
  python scripts/run_blind_eval.py --score-only  # re-score stored predictions

Metrics: accuracy, abstention rate, selective risk (Geifman & El-Yaniv, 2017),
false-confirmation rate, ECE (Guo et al., 2017), exact Clopper-Pearson and Wilson
intervals, percentile bootstrap (Efron, 1979) for accuracy / macro-F1 / ECE, and
a paired exact McNemar test against each baseline.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SET = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "v0"
BLIND = ROOT / "benchmarks" / f"blind_{SET}"
DATA = BLIND / f"blind_{SET}.jsonl"
MANIFEST = BLIND / "frozen_manifest.json"
RAW = BLIND / "predictions.jsonl"
REPORT = ROOT / "report" / f"blind_{SET}_results.json"
METHODS = ["DD_MSV_FULL", "DD_MSV_CG", "B1_NLI_TOP1", "B2_RAG_NLI_MAJ", "B3_TSCV_NLI"]
LABELS = ["CONFIRMED_TRUE", "CONFIRMED_FALSE", "INSUFFICIENT_EVIDENCE"]
FROZEN_FILES = [
    "scripts/run_chapter4_experiments.py",
    "2_Local_Edge_Node/nlp_engine/consistency_guard.py",
    "2_Local_Edge_Node/nlp_engine/news_verifier.py",
    "configs/config.py",
]
SEED = 20261226


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def frozen_files():
    files = list(FROZEN_FILES)
    for p in sorted((ROOT / "2_Local_Edge_Node").glob("**/*verifier*.py")) + sorted((ROOT / "2_Local_Edge_Node").glob("**/*decomposer*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if rel not in files and "tests" not in rel:
            files.append(rel)
    return files


def freeze():
    BLIND.mkdir(parents=True, exist_ok=True)
    m = {f: sha(f) for f in frozen_files()}
    m["__dataset__"] = hashlib.sha256(DATA.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf8")
    print("frozen", len(m), "files")


def verify():
    m = json.loads(MANIFEST.read_text(encoding="utf8"))
    bad = [f for f, h in m.items() if f != "__dataset__" and sha(f) != h]
    if bad or hashlib.sha256(DATA.read_bytes()).hexdigest() != m["__dataset__"]:
        raise SystemExit(f"System or data changed since freeze: {bad or 'dataset'}")


# ---------------- statistics ----------------
def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def _binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k, n, a=0.05):
    def bisect(f, lo, hi):
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    lo = 0.0 if k == 0 else bisect(lambda p: 1 - _binom_cdf(k - 1, n, p) < a / 2, 0, 1)
    hi = 1.0 if k == n else bisect(lambda p: _binom_cdf(k, n, p) > a / 2, 0, 1)
    return lo, hi


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * _binom_cdf(min(b, c), n, 0.5))


def macro_f1(gold, pred):
    fs = []
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        if tp + fn == 0 and tp + fp == 0:
            continue
        fs.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(fs) / len(fs)


def ece(conf, ok, bins=5):
    n, tot = len(conf), 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if b / bins < c <= (b + 1) / bins or (b == 0 and c == 0)]
        if idx:
            tot += len(idx) / n * abs(sum(ok[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return tot


def boot(fn, n, reps=2000, seed=SEED):
    rng = random.Random(seed)
    vals = sorted(fn([rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def summarize(rows):
    gold = [r["gold"] for r in rows]
    pred = [r["verdict"] for r in rows]
    conf = [r["confidence"] for r in rows]
    ok = [int(g == p) for g, p in zip(gold, pred)]
    n, k = len(rows), sum(ok)
    committed = [i for i, p in enumerate(pred) if p != "INSUFFICIENT_EVIDENCE"]
    wrong_commit = sum(ok[i] == 0 for i in committed)
    false_claims = [i for i, g in enumerate(gold) if g == "CONFIRMED_FALSE"]
    false_confirm = sum(pred[i] == "CONFIRMED_TRUE" for i in false_claims)
    acc_fn = lambda ix: sum(ok[i] for i in ix) / len(ix)
    return {
        "n": n, "correct": k, "accuracy_pct": round(100 * k / n, 2),
        "accuracy_wilson95": [round(100 * x, 2) for x in wilson(k, n)],
        "accuracy_clopper_pearson95": [round(100 * x, 2) for x in clopper_pearson(k, n)],
        "accuracy_bootstrap95": [round(100 * x, 2) for x in boot(acc_fn, n)],
        "macro_f1_pct": round(100 * macro_f1(gold, pred), 2),
        "macro_f1_bootstrap95": [round(100 * x, 2) for x in boot(lambda ix: macro_f1([gold[i] for i in ix], [pred[i] for i in ix]), n)],
        "abstention_rate_pct": round(100 * (n - len(committed)) / n, 2),
        "selective_risk_pct": round(100 * wrong_commit / len(committed), 2) if committed else None,
        "false_confirmation": f"{false_confirm}/{len(false_claims)}",
        "false_confirmation_rate_pct": round(100 * false_confirm / len(false_claims), 2) if false_claims else None,
        "false_confirmation_clopper_pearson95": [round(100 * x, 2) for x in clopper_pearson(false_confirm, len(false_claims))] if false_claims else None,
        "ece_pct": round(100 * ece(conf, ok), 2),
        "ece_bootstrap95": [round(100 * x, 2) for x in boot(lambda ix: ece([conf[i] for i in ix], [ok[i] for i in ix]), n)],
    }


def infer(cases):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import run_chapter4_experiments as r
    verifiers = [v(r.DB_PATH) for v in (r.LawVerifier, r.NewsVerifier, r.TextbookVerifier)]
    memo = {}
    with RAW.open("w", encoding="utf8") as stream:
        for c in cases:
            for ev in c["evidences"]:
                if (ev["text"], c["claim"]) not in memo:
                    memo[(ev["text"], c["claim"])] = r.compute_live_nli_for_pair(ev["text"], c["claim"])
            from nlp_engine.consistency_guard import check_consistency
            for m in METHODS:
                base = "DD_MSV_FULL" if m == "DD_MSV_CG" else m
                out = r.run_method_on_case(c, memo, *verifiers, method=base)
                if m == "DD_MSV_CG":
                    g = check_consistency(c["claim"], [e["text"] for e in c["evidences"]])
                    out = dict(out)
                    out["guard_reasons"] = g["reasons"]
                    if g["conflict"] and out["verdict"] == "CONFIRMED_TRUE":
                        out["verdict"], out["confidence"] = "CONFIRMED_FALSE", 0.90
                print(json.dumps([c["id"], m, out], ensure_ascii=False, default=str), file=stream, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v0")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if a.freeze:
        return freeze()
    verify()
    cases = [json.loads(x) for x in DATA.read_text(encoding="utf8").splitlines() if x.strip()]
    if not a.score_only:
        infer(cases)
    preds = {}
    for line in RAW.read_text(encoding="utf8").splitlines():
        i, m, o = json.loads(line)
        preds[(i, m)] = o
    rep = {"seed": SEED, "label_status": "provisional_single_annotator", "n": len(cases), "methods": {}, "mcnemar_vs_ddmsv": {}}
    per = {}
    for m in METHODS:
        rows = [{"gold": c["gold"], "verdict": preds[(c["id"], m)]["verdict"],
                 "confidence": float(preds[(c["id"], m)]["confidence"]), "id": c["id"],
                 "branch": c["branch"]} for c in cases]
        per[m] = rows
        rep["methods"][m] = summarize(rows)
        rep["methods"][m]["by_branch"] = {br: summarize([r for r in rows if r["branch"] == br])["accuracy_pct"]
                                          for br in sorted({r["branch"] for r in rows})}
    d = per["DD_MSV_FULL"]
    for m in METHODS[1:]:
        if m == "DD_MSV_CG":
            continue
        b = sum(x["gold"] == x["verdict"] and not (y["gold"] == y["verdict"]) for x, y in zip(d, per[m]))
        c = sum(not (x["gold"] == x["verdict"]) and y["gold"] == y["verdict"] for x, y in zip(d, per[m]))
        rep["mcnemar_vs_ddmsv"][m] = {"ddmsv_only": b, "baseline_only": c, "p_value": mcnemar(b, c)}
    rep["errors_ddmsv"] = [{"id": r["id"], "gold": r["gold"], "pred": r["verdict"]} for r in d if r["gold"] != r["verdict"]]
    g = per["DD_MSV_CG"]
    rep["errors_ddmsv_cg"] = [{"id": r["id"], "gold": r["gold"], "pred": r["verdict"]} for r in g if r["gold"] != r["verdict"]]
    for m in ("B1_NLI_TOP1", "B2_RAG_NLI_MAJ", "B3_TSCV_NLI", "DD_MSV_FULL"):
        b = sum(x["gold"] == x["verdict"] and not (y["gold"] == y["verdict"]) for x, y in zip(g, per[m]))
        c2 = sum(not (x["gold"] == x["verdict"]) and y["gold"] == y["verdict"] for x, y in zip(g, per[m]))
        rep.setdefault("mcnemar_cg_vs", {})[m] = {"cg_only": b, "other_only": c2, "p_value": mcnemar(b, c2)}
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf8")
    for m in METHODS:
        s = rep["methods"][m]
        print(f"{m:16s} acc {s['accuracy_pct']:6.2f} CP95 {s['accuracy_clopper_pearson95']} F1 {s['macro_f1_pct']:.2f} "
              f"abst {s['abstention_rate_pct']:.1f} falseconf {s['false_confirmation']} ECE {s['ece_pct']:.2f}")
    print("McNemar", rep["mcnemar_vs_ddmsv"])
    print("McNemar CG vs", rep["mcnemar_cg_vs"])
    print("DD-MSV-CG errors", rep["errors_ddmsv_cg"])


if __name__ == "__main__":
    main()
