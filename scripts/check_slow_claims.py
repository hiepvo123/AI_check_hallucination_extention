"""Measure the embedding router and repeat slow backend calls with local models."""
from evaluate_pipeline import ROOT, NODE, predict
import json, os, tempfile, sqlite3
os.environ["HF_HUB_OFFLINE"]="1"
import configs.config as cfg
cfg.NEWS_SEARCH_BACKEND=cfg.TEXTBOOK_SEARCH_BACKEND="mock"
import torch
torch.set_num_threads(4)
import verify_v2_router as api
from nlp_engine import detector,retriever
from nlp_engine.domain_router import classify
cases = {}
for name in ("vn_hallucination_benchmark_150","vn_mixed_compound_30"):
    for c in map(json.loads,(NODE/"datasets"/(name+".jsonl")).read_text(encoding="utf8").splitlines()):
        cases[c["id"]] = c["claim"]
before = json.loads((ROOT/"report/week1_e2e_local.json").read_text())["rows"]
result = {"routing":[], "timings":[]}
with tempfile.TemporaryDirectory() as tmp:
    src,dst = sqlite3.connect(api.DB_PATH),sqlite3.connect(tmp+"/db")
    src.backup(dst)
    src.close()
    dst.close()
    api.DB_PATH=tmp+"/db"
    retriever._load_embed_model()
    detector._load_model()
    if detector._model=="fallback" or retriever._embed_model is None:
        raise RuntimeError("Model unavailable")
    for r in before:
        cid=r["id"]
        result["routing"].append(dict(id=cid,expected=r["expected_domain"],old=r["domain"],new=classify(cases[cid])))
    for r in before:
        if r["total_ms"] < 3000:
            continue
        cid=r["id"]
        runs=[predict(cases[cid]) for _ in range(3)]
        result["timings"].append(dict(id=cid,old_ms=r["total_ms"],old_verdict=r["verdict"],runs=runs))
        print(cid, [round(x["total_ms"]) for x in runs],flush=True)
        (ROOT/"report/followup_local.json").write_text(json.dumps(result,indent=2))
