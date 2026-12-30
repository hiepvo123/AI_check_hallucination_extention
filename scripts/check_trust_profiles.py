"""Offline paired sensitivity check for thesis RQ5. Run from the repository root."""
import csv
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "2_Local_Edge_Node")]
from configs import news_sources, user_trust_profile as trust
from nlp_engine.news_verifier import Evidence, MatchResult, NewsVerifier

CLAIM = "Thư viện thành phố mở cửa vào Chủ nhật."
REPORTS = [
    ("alpha.example", "Thư viện thành phố đón độc giả vào Chủ nhật."),
    ("beta.example", "Lịch phục vụ của thư viện thành phố bao gồm ngày Chủ nhật."),
    ("gamma.example", "Thư viện thành phố đóng cửa vào Chủ nhật."),
    ("delta.example", "Độc giả không thể vào thư viện thành phố trong ngày Chủ nhật."),
]
PROFILES = {"A": (1, 1, 3, 3), "B": (3, 3, 1, 1), "C": (2, 2, 2, 2)}
CASES = {"support": (0, 1), "opposition": (2, 3), "mixed": (0, 1, 2, 3)}


def run():
    with TemporaryDirectory() as tmp, patch.object(trust, "_PROFILE_PATH", str(Path(tmp) / "profile.json")):
        for profile, tiers in PROFILES.items():
            for (domain, _), tier in zip(REPORTS, tiers):
                trust.set_domain_tier("news", domain, tier)
            for case, indices in CASES.items():
                verifier = NewsVerifier(str(Path(tmp) / "cache.db"))
                matches = []
                for i in indices:
                    domain, text = REPORTS[i]
                    tier = news_sources.tier_of(domain)
                    assert tier == tiers[i]
                    ev = Evidence(text, "https://" + domain, tier, "web", domain)
                    label = "ENTAILMENT" if i < 2 else "CONTRADICTION"
                    matches.append(MatchResult(ev, label, 1.0, 1.0))
                res = verifier.decide(CLAIM, matches, now=datetime(2026, 1, 1, 12))
                scores = verifier.last_pairwise_summary
                yield [profile, case, scores["propagated_CS"], scores["propagated_IS"],
                       res.confidence_percent, res.verdict, verifier.consensus_threshold,
                       verifier.min_independent_src, verifier.use_fine_tier, verifier.use_continuous_weight]


if __name__ == "__main__":
    rows = list(run())
    with (ROOT / "thesis_output" / "trust_profile_sensitivity.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["profile", "case", "CS", "IS", "confidence_percent", "verdict",
                         "threshold", "min_sources", "fine_tier", "continuous_weight"])
        writer.writerows(rows)
