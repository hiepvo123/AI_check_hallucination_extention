"""Build the chapter insert only from complete paired runs."""
from pathlib import Path
import json
from collections import Counter

base = Path(__file__).resolve().parents[1]/"report"
oracle = json.loads((base/"week1_oracle.json").read_text(encoding="utf8"))
local = json.loads((base/"week1_e2e_local.json").read_text(encoding="utf8"))
rows = local["rows"]
assert len(rows) == local["planned"] == oracle["evaluated"] == 180 and not local["errors"]
assert len({r["id"] for r in rows}) == len(rows)
assert {r["id"]:r["gold"] for r in rows} == {r["id"]:r["gold"] for r in oracle["rows"]}
n = len(rows)
timing = local["latency"]
slow = max(rows,key=lambda r:r["total_ms"])
empty = sum(r["sources"] == 0 for r in rows)
table = []
for name,key in [("Routing","route_ms"), ("Verification including retrieval","verify_including_retrieval_ms"), ("Total","total_ms")]:
    v = timing[key]
    table.append(f"{name} & {v['mean']:.2f} & {v['p50']:.2f} & {v['p95']:.2f} "+r"\\")
slow_id = slow["id"].replace("_",r"\_")
tex = rf"""The offline backend used the embedding router and a temporary snapshot of the local database. Web search was disabled. On the same {n} claims as the oracle run, the router selected the annotated domain for {local['routed_correct']}/{n} claims. The backend matched {local['correct']}/{n} reference verdicts ({100*local['correct']/n:.2f}\%). It reported zero sources on {empty}/{n} requests. The oracle experiment and application use different decision paths, so the difference cannot be attributed to routing alone.

\begin{{table}}[htbp]
\centering
\caption{{Offline backend time per claim in milliseconds. Two warm-up requests and explicit model loading were excluded.}}
\label{{tab:latency_profile}}
\begin{{tabular}}{{lrrr}}
\toprule
Stage & Mean & P50 & P95 \\
\midrule
""" + "\n".join(table) + rf"""
\bottomrule
\end{{tabular}}
\end{{table}}

The slowest request, \texttt{{{slow_id}}}, took {slow['total_ms']/1000:.2f} seconds and remains in the mean. The run used four PyTorch CPU threads. Requests with no matching evidence may return quickly. These measurements characterize this offline configuration only. They exclude web search latency and cannot support a speedup claim against separately timed baselines.
"""
(base/"latex/week1_backend.tex").write_text(tex,encoding="utf8")
print(tex)
print(Counter(r["verdict"] for r in rows))
for domain in sorted(local["by_route"]):
    group = [r for r in rows if r["domain"] == domain]
    print(domain,len(group),sum(r["sources"]==0 for r in group),local["by_route"][domain]["total_ms"])

counts = Counter(r["verdict"] for r in rows)
lines = [
    "# Week 1 evaluation",
    "",
    "The oracle and local backend runs use the same 180 IDs and reference labels from Suites A and C. Suite B is excluded.",
    "",
    "| Mode | Exact verdicts | Accuracy |",
    "|---|---:|---:|",
    f"| Supplied domain and evidence | {oracle['correct']}/{n} | {100*oracle['correct']/n:.2f}% |",
    f"| Claim only, offline backend | {local['correct']}/{n} | {100*local['correct']/n:.2f}% |",
    "",
    f"The embedding router selected the annotated domain on {local['routed_correct']}/{n} requests. {empty} requests reported zero sources. Verdicts included " + ", ".join(f"{k} ({v})" for k,v in sorted(counts.items())) + ".",
    "",
    "Both routing and retrieval change across these runs. The oracle uses the Chapter 4 decision logic. The local run uses the application verifier with the web provider disabled and a snapshot of SQLite. It cannot estimate performance with live search. A reference label must match exactly, including insufficient evidence.",
    "",
    "## Backend timing",
    "",
    "The timer covers classification through the backend verdict. It excludes HTTP, logging, browser rendering, two warm-up calls and explicit model initialization. PyTorch used four CPU threads. P95 uses the nearest rank.",
    "",
    "| Stage | Mean (ms) | Median (ms) | P95 (ms) |",
    "|---|---:|---:|---:|",
]
for key,v in timing.items():
    lines.append(f"| {key} | {v['mean']:.2f} | {v['p50']:.2f} | {v['p95']:.2f} |")
lines += ["",f"The slowest request was {slow['id']} at {slow['total_ms']/1000:.2f} seconds. It is included in all summaries.",
          "", "| Predicted route | Requests | Zero sources | Median (ms) | P95 (ms) |", "|---|---:|---:|---:|---:|"]
for domain,stages in local["by_route"].items():
    group = [r for r in rows if r["domain"] == domain]
    v = stages["total_ms"]
    lines.append(f"| {domain} | {len(group)} | {sum(r['sources']==0 for r in group)} | {v['p50']:.2f} | {v['p95']:.2f} |")
lines.append((base/"week1_methods.md").read_text(encoding="utf-8-sig"))
(base/"WEEK1.md").write_text("\n".join(lines),encoding="utf8")
