"""Compare built-in profiles using simulated matches. No real statements are attributed to publishers."""
import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from check_trust_profiles import ROOT, Evidence, MatchResult, NewsVerifier, news_sources, trust

PAIRS = (("vaticannews.va", "hdgmvietnam.com"), ("phatgiao.org.vn", "giacngo.vn"))
TEXTS = ("Điểm phát thực phẩm mở cửa vào Chủ nhật.", "Lịch nhận thực phẩm có cả ngày Chủ nhật.")
CLAIM = "Điểm phát thực phẩm hoạt động vào Chủ nhật."


def run():
    with TemporaryDirectory() as tmp, patch.object(trust, "_PROFILE_PATH", str(Path(tmp) / "preset.json")):
        for name in ("default", "catholic_community", "buddhist_community"):
            trust.apply_trust_preset(name)
            for pair in PAIRS:
                verifier = NewsVerifier(str(Path(tmp) / "test.db"))
                tiers = [news_sources.tier_of(d) for d in pair]
                matches = [MatchResult(Evidence(t, None, v, "synthetic", d), "ENTAILMENT", 1., 1.)
                           for t, v, d in zip(TEXTS, tiers, pair)]
                result = verifier.decide(CLAIM, matches, now=datetime(2026, 1, 1, 12))
                yield [name, *pair, *tiers, verifier.last_pairwise_summary["propagated_CS"], result.verdict]


if __name__ == "__main__":
    rows = list(run())
    with (ROOT / "thesis_output" / "community_preset_demo.csv").open("w", newline="", encoding="utf8") as output:
        writer = csv.writer(output)
        writer.writerow(["preset", "domain1", "domain2", "tier1", "tier2", "support", "verdict"])
        writer.writerows(rows)
