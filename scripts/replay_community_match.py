"""Repeat the community example with the production news matcher and a blocked-source control."""
import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from check_community_presets import CLAIM, PAIRS, TEXTS
from check_trust_profiles import ROOT, Evidence, NewsVerifier, news_sources, trust


def run():
    with TemporaryDirectory() as tmp, patch.object(trust, "_PROFILE_PATH", str(Path(tmp) / "profile.json")):
        for group, pair, preset in zip("AB", PAIRS, ("catholic_community", "buddhist_community")):
            for setting in ("default", "matching", "block_second", "reset"):
                trust.apply_trust_preset("default" if setting in ("default", "reset") else preset)
                if setting == "block_second":
                    trust.set_domain_tier("news", pair[1], 0)
                verifier = NewsVerifier(str(Path(tmp) / "demo.db"))
                evidence = [Evidence(text, None, news_sources.tier_of(domain), "synthetic", domain)
                            for domain, text in zip(pair, TEXTS)]
                matches = verifier.match(CLAIM, evidence)
                verdict = verifier.decide(CLAIM, matches, now=datetime(2026, 1, 1, 12))
                yield [group, setting, *(e.tier for e in evidence), len(matches),
                       "|".join(m.nli_label for m in matches), verifier.last_pairwise_summary["propagated_CS"],
                       verdict.verdict]


if __name__ == "__main__":
    rows = list(run())
    for start in (0, 4):
        assert rows[start][2:] == rows[start + 3][2:], "Reset did not recover the original result"
    with (ROOT / "thesis_output" / "community_match_replay.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["pair", "setting", "tier_a", "tier_b", "matches", "stances", "support", "verdict"])
        writer.writerows(rows)
