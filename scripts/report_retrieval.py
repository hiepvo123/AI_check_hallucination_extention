"""Pair the archived run with the baseline and export unresolved claims."""
import csv
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
report = root / "report"


def load_rows(filename):
    data = json.loads((report / filename).read_text(encoding="utf8"))
    rows = {r["id"]: r for r in data["rows"]}
    if data["errors"] or len(rows) != data["planned"] or len(rows) != len(data["rows"]):
        raise ValueError("Incomplete run")
    return rows


before = load_rows("followup_e2e_local.json")
after = load_rows("retrieval_e2e_local.json")
if before.keys() != after.keys():
    raise ValueError("Different benchmark IDs")
claims = {}
for name in ["vn_hallucination_benchmark_150", "vn_mixed_compound_30"]:
    path = root / "2_Local_Edge_Node/datasets" / (name + ".jsonl")
    for case in map(json.loads, path.read_text(encoding="utf8").splitlines()):
        claims[case["id"]] = case

counts = Counter()
with (report / "unmatched_sources.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.writer(stream)
    writer.writerow(["id", "topic", "claim", "route", "expected_domain", "status", "links", "verdict"])
    for cid, row in after.items():
        base = before[cid]
        case = claims[cid]
        if base["gold"] != row["gold"] or row["gold"] != case["gold"] or base["domain"] != row["domain"]:
            raise ValueError(cid)
        if not base["sources"]:
            status = ("archive" if row["archive_urls"] else
                      "link_only" if row["references"] else "no_link")
            counts[row["domain"], status] += 1
        if not row["sources"]:
            writer.writerow([cid, case.get("sub_topic", case.get("compound_type")), case["claim"],
                             row["domain"], row["expected_domain"],
                             "link_only" if row["references"] else "no_link",
                             " ".join(row["references"]), row["verdict"]])
print(counts)
print("Lost correct decisions:", [k for k,v in before.items()
                                  if v["verdict"] == v["gold"] != after[k]["verdict"]])
