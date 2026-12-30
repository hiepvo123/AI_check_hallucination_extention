"""Download fixed public URLs only. No user text or search API calls."""
from pathlib import Path
import datetime
import hashlib
import json
import sys
import re
import unicodedata
from urllib.parse import urlsplit

import requests
from lxml import html

NODE = Path(__file__).resolve().parents[1] / "2_Local_Edge_Node"
sys.path.insert(0, str(NODE))
from nlp_engine.local_references import DECREE, DOCUMENTS, IDENTITY

# Offsets in the normalized paragraph list of the reviewed HTML snapshot.
# Pin by digest so a changed page cannot silently remap fines to offences.
SELECTION = {
    DECREE: ("49ad82bc8b7e380a", {
        "6.0": [151,153], "7.0": [226,229],
        "6.1": [151,155], "7.1": [226,227],
        "6.2": [124,132], "7.2": [211,216], "7.3": [188,196],
        "6.4": [165,167], "7.4": [235,236,249,252],
        "6.5": [141,144], "7.5": [221,222],
        "6.6": [151,152], "7.6": [232,234],
        "6.7": [159,160], "7.7": [235,239],
    }),
    IDENTITY: ("88de7fa5f5d7ad8d", {"căn cước":[220], "định danh cá nhân":[125]}),
    DOCUMENTS[4][2]: ("d3223e54d8d5c868", {"học phí":[0]}),
    DOCUMENTS[5][2]: ("3834ca25c45df7ae", {"metro số 1":[3]}),
}


def extract(docs):
    selected = {}
    for url, doc in docs.items():
        if url not in SELECTION:
            continue
        prefix, offsets = SELECTION[url]
        if not doc["sha256"].startswith(prefix):
            raise ValueError("Document changed, review offsets before importing " + url)
        parts = {key: [doc["paragraphs"][i] for i in indexes] for key, indexes in offsets.items()}
        selected[url] = dict(fetched=doc["fetched"], sha256=doc["sha256"], excerpts=parts)
    return selected


def paragraphs(data):
    tree = html.fromstring(data.decode("utf8"))
    for p in tree.xpath("//p[not(ancestor::footer or ancestor::nav)]"):
        yield p.text_content()


if __name__ == "__main__":
    out = NODE / "datasets" / "public_sources.json"
    docs = json.loads(out.read_text(encoding="utf8")) if out.exists() else {}
    for url in SELECTION:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname.endswith(".chinhphu.vn"):
            raise ValueError(url)
        try:
            res = requests.get(url, timeout=20, allow_redirects=False)
            if res.status_code != 200:
                raise ValueError(res.status_code)
            lines = [unicodedata.normalize("NFC", " ".join(p.split())) for p in paragraphs(res.content)]
            lines = [p for p in lines if p]
            if not lines:
                raise ValueError("No extractable paragraphs")
            doc = dict(fetched=datetime.date.today().isoformat(),
                       sha256=hashlib.sha256(res.content).hexdigest(), paragraphs=lines)
            docs.update(extract({url: doc}))
            print(parsed.hostname, len(lines), flush=True)
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            print(parsed.hostname, type(exc).__name__, str(exc)[:100])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(out)
