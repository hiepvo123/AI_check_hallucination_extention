"""Wilson 95% confidence intervals for the headline proportions in the thesis.

Counts are the ones reported in Chapter 5 (report/chapter4_experiment_results.json
and report/week1_oracle.json). Output: report/confidence_intervals.json
"""
import json
import math
from pathlib import Path

Z = 1.959964

# name -> (successes, trials)
ITEMS = {
    "ddmsv_combined_180_accuracy": (171, 180),
    "ddmsv_grand_230_success": (220, 230),
    "b1_grand_230_success": (101, 230),
    "ddmsv_false_claim_detection_e2e": (93, 99),
    "b1_false_claim_detection_e2e": (11, 99),
    "ddmsv_true_claims_confirmed": (72, 75),
    "ddmsv_syndicated_rumors_rejected": (6, 6),
    "ddmsv_out_of_rule_safe_abstention": (14, 14),
    "ddmsv_binary_error_rate_230": (3, 230),
    "ddmsv_false_positive_rate_true_claims": (1, 95),
    "ddmsv_halftruths_detected": (10, 13),
    "ddmsv_exact_span_localization": (3, 16),
}


def wilson(k, n, z=Z):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    out = {}
    for name, (k, n) in ITEMS.items():
        lo, hi = wilson(k, n)
        out[name] = {"k": k, "n": n, "pct": round(100 * k / n, 2),
                     "wilson95": [round(100 * lo, 2), round(100 * hi, 2)]}
        print(f"{name:42s} {k:>3}/{n:<3} {100*k/n:6.2f}%  [{100*lo:6.2f}, {100*hi:6.2f}]")
    path = Path(__file__).resolve().parents[1] / "report" / "confidence_intervals.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
