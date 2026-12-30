"""Cohen's kappa between provisional gold labels and a second annotator's labels."""
import csv
import json
from collections import Counter
from pathlib import Path

B = Path(__file__).resolve().parents[1] / "benchmarks" / "blind_v0"


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in set(a) | set(b)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


gold = {json.loads(l)["id"]: json.loads(l)["gold"] for l in (B / "blind_v0.jsonl").read_text(encoding="utf8").splitlines() if l.strip()}
other = {r["id"]: r["label"] for r in csv.DictReader((B / "annotator2.csv").open(encoding="utf8"))}
ids = sorted(gold)
a, b = [gold[i] for i in ids], [other[i] for i in ids]
print("n", len(ids), "agreement", sum(x == y for x, y in zip(a, b)) / len(ids), "kappa", round(kappa(a, b), 3))
print("disagreements", [i for i, x, y in zip(ids, a, b) if x != y])
