"""Run the fixed-evidence, 15-claim Vietnamese domain pilot."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from run_chapter4_experiments import DB_PATH, compute_live_nli_for_pair, run_method_on_case
from configs.config import DOMAIN_ROUTER_MODE
from configs.news_sources import continuous_weight_info
from nlp_engine.base_verifier import Evidence
from nlp_engine.domain_router import classify, get_verifier


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "2_Local_Edge_Node/datasets/vn_domain_pilot_15.jsonl"
OUTPUT = ROOT / "report/domain_pilot_15_results.json"
DECISIVE = {"CONFIRMED_TRUE": "TRUE", "CONFIRMED_FALSE": "FALSE"}
PROFILES = {
    "default": {},
    "lower_vtv_weight": {"vtv.vn": 3},
    "exclude_vtv": {"vtv.vn": 0},
}


def verify(verifier, claim, evidence):
    matches = verifier.match(claim, evidence)
    result = verifier.decide(claim, matches)
    return {
        "verdict": result.verdict,
        "confidence_percent": result.confidence_percent,
        "explanation": result.explanation,
        "sources_used": [match.evidence.domain_name for match in result.matches_used],
    }


def evaluate_case(case, verifiers):
    claim = case["claim"]
    snippets = case["evidences"]
    evidence = [
        Evidence(row["text"], None, row["tier"], "pilot_fixture", row["domain"])
        for row in snippets
    ]
    nli_cache = {
        (premise, claim): compute_live_nli_for_pair(premise, claim)
        for premise in dict.fromkeys(row["text"] for row in snippets)
    }
    baseline = run_method_on_case(
        case, nli_cache, verifiers["law"], verifiers["news"], verifiers["textbook"],
        method="B2_RAG_NLI_MAJ",
    )
    predicted_domain = classify(claim)
    gold_domain = case["domain"]
    oracle = verify(verifiers[gold_domain], claim, evidence)
    if predicted_domain == gold_domain:
        automatic = oracle
    elif predicted_domain in verifiers:
        automatic = verify(verifiers[predicted_domain], claim, evidence)
    else:
        # The production fallback retrieves new evidence, outside this fixed-evidence comparison.
        automatic = {"verdict": baseline["verdict"], "fallback": "same_evidence_nli"}

    row = {
        **case, "predicted_domain": predicted_domain,
        "baseline": baseline, "automatic": automatic, "oracle": oracle,
    }
    if gold_domain == "news":
        row["profile_runs"] = {}
        for name, overrides in PROFILES.items():
            with patch("configs.user_trust_profile.get_custom_overrides", return_value=overrides):
                result = oracle if name == "default" else verify(verifiers["news"], claim, evidence)
                row["profile_runs"][name] = {
                    **result,
                    "source_weights": {
                        snippet["domain"]: continuous_weight_info(snippet["domain"])["Weight_final"]
                        for snippet in snippets
                    },
                }
    return row


def summarize(rows):
    totals = {}
    for method in ("baseline", "automatic", "oracle"):
        predictions = [DECISIVE.get(row[method]["verdict"], "ABSTAIN") for row in rows]
        totals[method] = {
            "correct": sum(pred == row["gold"] for pred, row in zip(predictions, rows)),
            "total": len(rows),
            "decisive": sum(pred != "ABSTAIN" for pred in predictions),
            "false_claims_confirmed_true": sum(
                pred == "TRUE" and row["gold"] == "FALSE" for pred, row in zip(predictions, rows)
            ),
            "false_gold_count": sum(row["gold"] == "FALSE" for row in rows),
            "abstention_gold_cases_given_definite_answer": sum(
                pred != "ABSTAIN" and row["gold"] == "ABSTAIN" for pred, row in zip(predictions, rows)
            ),
        }
    return totals


def main():
    cases = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    groups = Counter(case["domain"] for case in cases)
    if groups != {"law": 5, "news": 5, "textbook": 5} or len({c["id"] for c in cases}) != 15:
        raise ValueError("Expected five unique cases per domain.")
    with TemporaryDirectory() as directory:
        db_path = str(Path(directory) / "pilot.db")
        with closing(sqlite3.connect(Path(DB_PATH).as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(db_path)) as target:
                source.backup(target)
        with (
            patch("configs.user_trust_profile.get_custom_overrides", return_value={}),
            patch("configs.user_trust_profile.load_empirical_c3_deltas", return_value={}),
        ):
            verifiers = {domain: get_verifier(domain, db_path) for domain in groups}
            rows = []
            for case in cases:
                rows.append(evaluate_case(case, verifiers))
                print(f"{case['id']}: {rows[-1]['predicted_domain']}", flush=True)
    payload = {
        "scope": "Author-labeled pilot with fixed evidence and fictional law/news excerpts.",
        "router_mode": DOMAIN_ROUTER_MODE,
        "router_correct": sum(row["predicted_domain"] == row["domain"] for row in rows),
        "summary": summarize(rows),
        "by_domain": {
            domain: summarize([row for row in rows if row["domain"] == domain])
            for domain in groups
        },
        "cases": rows,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
