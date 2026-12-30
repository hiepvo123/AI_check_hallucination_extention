"""Ten-claim pilot. Each case gets at most one Tavily HTTP request."""
import os, json, sqlite3, tempfile
from unittest.mock import patch
from evaluate_pipeline import ROOT, NODE, predict
os.environ["HF_HUB_OFFLINE"] = "1"
import requests
import torch
import verify_v2_router as api
from nlp_engine.search_backends import TavilySearchBackend
from nlp_engine import detector, retriever
from configs.config import NEWS_SEARCH_BACKEND
if NEWS_SEARCH_BACKEND != "tavily":
    raise SystemExit("Expected Tavily")
torch.set_num_threads(4)
path = ROOT/"report/tavily_pilot.json"
data = json.loads(path.read_text()) if path.exists() else {"calls": [], "rows": []}
cases = {c["id"]:c for c in map(json.loads,(NODE/"datasets/vn_hallucination_benchmark_150.jsonl").read_text(encoding="utf8").splitlines())}
post = requests.post

def save():
    path.write_text(json.dumps(data,indent=2),encoding="utf8")

def limited(url, **kw):
    if url != TavilySearchBackend.ENDPOINT or len(data["calls"]) >= 10 or any(c["id"] == cid for c in data["calls"]):
        raise requests.RequestException("Pilot budget")
    item = dict(id=cid,status="started")
    data["calls"].append(item)
    save()
    try:
        response = post(url,allow_redirects=False,**kw)
    except requests.RequestException as exc:
        item["status"] = type(exc).__name__
        save()
        raise SystemExit(item["status"])
    item["status"] = response.status_code
    save()
    if response.status_code != 200:
        raise SystemExit(response.status_code)
    item["results"] = len(response.json().get("results",[]))
    save()
    return response

original = TavilySearchBackend.search
def once(self,*a,**kw):
    if any(c["id"] == cid for c in data["calls"]):
        return []
    return original(self,*a,**kw)

with tempfile.TemporaryDirectory() as tmp:
    db = str(ROOT.__class__(tmp)/"snapshot.db")
    src,dst = sqlite3.connect(api.DB_PATH),sqlite3.connect(db)
    src.backup(dst)
    src.close()
    dst.close()
    api.DB_PATH=db
    detector._load_model()
    retriever._load_embed_model()
    with patch.object(TavilySearchBackend,"search",once),patch.object(requests,"post",limited):
        for cid in [f"{d}{i:02d}" for i in range(1,6) for d in "LN"]:
            if any(r["id"] == cid for r in data["rows"]+data["calls"]):
                continue
            row = predict(cases[cid]["claim"])
            data["rows"].append(dict(id=cid,gold=cases[cid]["gold"],**row))
            save()
            print(cid,row["verdict"],flush=True)
