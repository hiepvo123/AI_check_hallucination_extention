"""Claim-only backend evaluation. Use --online only for configured live services."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
from statistics import mean, median
import sys
import tempfile
from time import perf_counter
from math import ceil

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "2_Local_Edge_Node"
sys.path[:0] = [str(ROOT), str(NODE)]


def predict(text):
    from nlp_engine.domain_router import classify
    from verify_v2_router import _run_verifier, _verify_other_domain
    start = perf_counter()
    domain = classify(text)
    routed = perf_counter()
    out = (_verify_other_domain("", text) if domain == "other"
           else _run_verifier(domain, text))
    end = perf_counter()
    return dict(domain=domain, verdict=out["verdict"], sources=out["num_sources_checked"],
                candidates=len(out.get("candidates_checked") or []),
                evidence=[dict(origin=s.get("origin"),url=s.get("url")) for s in out.get("sources",[])],
                method=out.get("decision_method"),
                rss_urls=[s["url"] for s in out.get("sources", []) if s.get("origin")=="local_rss"],
                archive_urls=[s["url"] for s in out.get("sources", []) if s.get("origin")=="public_archive"],
                references=[s["url"] for s in out.get("reference_links", [])],
                route_ms=(routed-start)*1000, verify_including_retrieval_ms=(end-routed)*1000,
                total_ms=(end-start)*1000)


def stats(rows):
    result = {}
    for key in ("total_ms", "route_ms", "verify_including_retrieval_ms"):
        times = sorted(r[key] for r in rows)
        if times:
            result[key] = dict(mean=mean(times), p50=median(times), p95=times[ceil(.95*len(times))-1])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--per-group", type=int, default=50)
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("per-group must be positive")
    if not args.online:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import configs.config as cfg
    if not args.online:
        cfg.NEWS_SEARCH_BACKEND = cfg.TEXTBOOK_SEARCH_BACKEND = "mock"
        def block_network(event, params):
            if event == "socket.connect":
                raise OSError("Offline evaluation")
        sys.addaudithook(block_network)
    import verify_v2_router as api
    import torch
    torch.set_num_threads(4)
    from nlp_engine import retriever, detector
    groups = {}
    for filename in ("vn_hallucination_benchmark_150", "vn_mixed_compound_30"):
        for c in map(json.loads, (NODE/"datasets"/(filename+".jsonl")).read_text(encoding="utf8").splitlines()):
            c.setdefault("branch", c.get("primary_domain"))
            group = ("mixed" if c.get("compound_type") else "single") + "_" + c["branch"]
            groups.setdefault(group, []).append(c)
    cases = [group[i] for i in range(args.per_group) for group in groups.values() if i < len(group)]
    mode = "online" if args.online else "local"
    path = ROOT/"report"/f"review87_e2e_{mode}.json"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp)/"snapshot.db")
        source = sqlite3.connect(api.DB_PATH)
        dest = sqlite3.connect(db)
        source.backup(dest)
        source.close()
        dest.close()
        api.DB_PATH = db
        warmup = []
        for sample in ("H\u00f4m nay c\u00f3 tin m\u1edbi.", "H\u00e0m s\u1ed1 y = x c\u00f3 \u0111\u1ea1o h\u00e0m b\u1eb1ng 1."):
            warmup.append(predict(sample))
        detector._load_model()
        from nlp_engine.hybrid_news import encoder, STORE
        from nlp_engine.temporal_validity import vn_time
        start_load = perf_counter()
        multilingual = STORE.exists() and encoder() is not None
        rss_load_ms = (perf_counter() - start_load)*1000
        run_at_vn = vn_time().isoformat()
        if detector._model == "fallback" or retriever._embed_model is None:
            raise RuntimeError("Missing local models")
        for c in cases:
            try:
                row = predict(c["claim"])
            except Exception as exc:
                row = dict(error=type(exc).__name__)
                print(c["id"], type(exc).__name__, str(exc)[:150], flush=True)
            expected = {"parent_news":"news","math_textbook":"textbook"}.get(c["branch"],c["branch"])
            rows.append(dict(id=c["id"], expected_domain=expected, gold=c["gold"], **row))
            valid = [r for r in rows if "error" not in r]
            report = dict(mode=mode, router=cfg.DOMAIN_ROUTER_MODE, news=cfg.NEWS_SEARCH_BACKEND,
                          started_vn=run_at_vn, multilingual=multilingual, rss_init_ms=rss_load_ms,
                          textbook=cfg.TEXTBOOK_SEARCH_BACKEND, planned=len(cases), evaluated=len(rows),
                          errors=len(rows)-len(valid), correct=sum(r["verdict"]==r["gold"] for r in valid),
                          routed_correct=sum(r["domain"]==r["expected_domain"] for r in valid),
                          warmup_excluded=warmup, torch_threads=torch.get_num_threads(), latency=stats(valid),
                          by_route={d:stats([r for r in valid if r["domain"]==d]) for d in sorted({r["domain"] for r in valid})},
                          rows=rows)
            path.write_text(json.dumps(report,indent=2),encoding="utf8")
            print(len(rows), c["id"], row.get("total_ms"), flush=True)
    if report["errors"]:
        raise SystemExit("Incomplete run, see errors in report")


if __name__ == "__main__":
    main()

