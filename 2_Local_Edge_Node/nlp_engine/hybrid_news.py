"""Time-gated BM25 retrieval with multilingual reranking on local RSS."""
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
from math import log1p
import logging
import re
from urllib.parse import urlsplit

from .base_verifier import Evidence
from .news_feed import STORE, FEEDS, read_feed
from .temporal_validity import (vn_time, evidence_cutoff, extract_temporal_anchor,
                                classify_volatility, Volatility)

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
HOSTS = {urlsplit(url).hostname for url in FEEDS}
STOP = set("và của với được là trong trên các từ cho tại một có đến sẽ đang đã ngày tháng năm hôm nay qua vừa theo hiện mới khi về này đó những vào nhất như sau".split())


def tokens(text):
    return [w for w in re.findall(r"\w+", text.casefold()) if w not in STOP and len(w)>1]


@lru_cache(maxsize=1)
def encoder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(MODEL, device="cpu", local_files_only=True)
    except (ImportError, OSError, RuntimeError, ValueError):
        logging.getLogger(__name__).warning("Multilingual model unavailable, using BM25")
        return None


@lru_cache(maxsize=1)
def index(version):
    return [(r, Counter(tokens(r["text"]))) for r in read_feed()]


@lru_cache(maxsize=1024)
def vector(text):
    return encoder().encode(text, normalize_embeddings=True, show_progress_bar=False)


def retrieve(claim, tier_of, stale_hours, now=None, limit=4):
    if not STORE.exists():
        return []
    now = vn_time(now)
    anchor = extract_temporal_anchor(claim, now)
    upper = evidence_cutoff(anchor, now)
    volatile = classify_volatility(claim) == Volatility.VOLATILE
    lower = upper - (timedelta(hours=stale_hours) if volatile else timedelta(days=30))
    query = set(tokens(claim))
    if len(query) < 2:
        return []
    pool = []
    df = Counter()
    for row, counts in index(STORE.stat().st_mtime_ns):
        stamp = vn_time(datetime.fromisoformat(row["published_at"]))
        if not lower <= stamp <= upper:
            continue
        domain = row["domain"]
        url = urlsplit(row["url"])
        if url.scheme != "https" or domain not in HOSTS or url.hostname != domain:
            continue
        tier = tier_of(domain)
        if tier:
            pool.append((row, counts, stamp, tier))
            df.update(counts.keys())
    if not pool:
        return []
    size = len(pool)
    avg = max(1, sum(sum(c.values()) for _,c,_,_ in pool)/size)
    idf = {w:log1p((size-df[w]+0.5)/(df[w]+0.5)) for w in query}
    scores = []
    for row, counts, stamp, tier in pool:
        common = query.intersection(counts)
        if len(common) < min(4,len(query)) or len(common)/len(query) < .45:
            continue
        norm = 1.2*(.25+.75*sum(counts.values())/avg)
        bm25 = sum(idf[w]*counts[w]*2.2/(counts[w]+norm) for w in common)
        scores.append((bm25, row, stamp, tier))
    if not scores:
        return []
    scores.sort(key=lambda x:x[0], reverse=True)
    model = encoder()
    ranked = []
    for bm25, row, stamp, tier in scores[:10]:
        semantic = float(vector(claim) @ vector(row["text"])) if model is not None else None
        if semantic is not None and semantic < .55:
            continue
        lexical = bm25/scores[0][0]
        score = lexical if semantic is None else .45*lexical + .55*semantic
        if volatile:
            score *= .5**((upper-stamp).total_seconds()/3600/max(1,stale_hours))
        ev = Evidence(text=row["text"], source_url=row["url"], tier=tier,
                      origin="local_rss", domain_name=row["domain"], published_at=stamp,
                      extra=dict(bm25=bm25, cosine=semantic, fetched=row["fetched_at"]))
        ranked.append((score,ev))
    ranked.sort(key=lambda x:x[0], reverse=True)
    return [ev for _,ev in ranked[:limit]]
