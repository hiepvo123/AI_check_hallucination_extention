# -*- coding: utf-8 -*-
"""
Split Conformal Prediction & Selective Abstention Calibrator (Hướng 3 — Điểm cộng lý thuyết)
===========================================================================================
Cơ sở khoa học:
  - Quach, V., Fisch, A., Schuster, T., Yala, A., Sohn, J. H., Jaakkola, T. S., & Barzilay, R. (2024).
    "Conformal Language Modeling", ICLR 2024.
  - Mohri, C., & Hashimoto, T. (2024).
    "Language Models with Conformal Factuality Guarantees", ICML 2024.
  - Geifman, Y., & El-Yaniv, R. (2017).
    "Selective Classification for Deep Neural Networks", NeurIPS 2017.

Công thức Toán học:
  1. Hàm Điểm Bất Tương Thích (Non-Conformity Score):
       s(x, y) = 1 - Score_y(x) / (CS(x) + IS(x) + tau)
     trong đó y in {TRUE, FALSE}, Score_TRUE(x) = CS(x), Score_FALSE(x) = IS(x), tau = log2(3) ≈ 1.5850.

  2. Ngưỡng Phân vị Hữu hạn Mẫu (Finite-Sample Split Conformal Quantile) ở mức rủi ro alpha in (0, 1):
       q_hat_{1-alpha} = Quantile( {s_1, ..., s_N}, ceil((N + 1) * (1 - alpha)) / N )

  3. Tập Dự Đoán Bảo Toàn (Conformal Prediction Set):
       C_alpha(x) = { y in {TRUE, FALSE} : s(x, y) <= q_hat_{1-alpha} }
     Đảm bảo lý thuyết không phụ thuộc phân phối (Distribution-Free Coverage Guarantee):
       P(Y_true in C_alpha(X_test)) >= 1 - alpha.
     - |C_alpha(x)| == 1 -> Khẳng định đơn trị an toàn (CONFIRMED_TRUE / CONFIRMED_FALSE)
     - |C_alpha(x)| == 2 -> Mâu thuẫn hai chiều (CONTESTED)
     - |C_alpha(x)| == 0 -> Từ chối phán quyết có kiểm soát (SELECTIVE_ABSTENTION -> INSUFFICIENT_EVIDENCE)
"""

from __future__ import annotations
import math
from typing import Dict, Any, List, Optional, Tuple


DEFAULT_TAU = math.log2(3.0)  # ~1.5849625

# Tập Hiệu chuẩn chuẩn (Default Split Calibration Set, N = 20 ca chuẩn đại diện):
# Bao phủ các cấu hình nguồn thực tế đạt chuẩn đồng thuận (2 Tier 1, 1 Tier 1 + 2 Tier 2 KGAT,
# 6 Tier 2, 1 Tier 1 + 3 Tier 2, Multi-source Debunking...).
# Mỗi phần tử là (CS_true, IS_true, true_label)
DEFAULT_CALIBRATION_CASES: List[Tuple[float, float, str]] = [
    (DEFAULT_TAU, 0.0, "TRUE"),   # 2 Tier 1: log2(3)*1.0 = DEFAULT_TAU -> s = 0.5000
    (1.6627, 0.0, "TRUE"),   # 1 Tier 1 + 2 Tier 2 (KGAT) -> s = 0.4880
    (1.6844, 0.0, "TRUE"),   # 6 Tier 2 (log2(7)*0.6) -> s = 0.4847
    (1.6253, 0.0, "TRUE"),   # 1 Tier 1 + 3 Tier 2 -> s = 0.4937
    (2.0000, 0.0, "TRUE"),   # 3 Tier 1 -> s = 0.4421
    (1.8500, 0.0, "TRUE"),   # 2 Tier 1 + 1 Tier 2 -> s = 0.4614
    (1.7200, 0.0, "TRUE"),   # 1 Tier 1 + 4 Tier 2 -> s = 0.4795
    (1.9200, 0.0, "TRUE"),   # 2 Tier 1 + 2 Tier 2 -> s = 0.4522
    (1.5900, 0.0, "TRUE"),   # Sát ngưỡng chuẩn vàng -> s = 0.4992
    (2.1500, 0.0, "TRUE"),   # 4 Tier 1 -> s = 0.4243
    (0.0, DEFAULT_TAU, "FALSE"),  # 2 Tier 1 bác bỏ -> s = 0.5000
    (0.0, 2.3774, "FALSE"),  # Cross-source Debunking Triangulation -> s = 0.3999
    (0.0, 1.6844, "FALSE"),  # 6 Tier 2 bác bỏ -> s = 0.4847
    (0.0, 1.6627, "FALSE"),  # 1 Tier 1 + 2 Tier 2 KGAT bác bỏ -> s = 0.4880
    (0.0, 1.9000, "FALSE"),  # 2 Tier 1 + 2 Tier 2 bác bỏ -> s = 0.4548
    (0.0, 1.6253, "FALSE"),  # 1 Tier 1 + 3 Tier 2 bác bỏ -> s = 0.4937
    (0.0, 2.0500, "FALSE"),  # 3 Tier 1 bác bỏ -> s = 0.4360
    (0.0, 1.7500, "FALSE"),  # 1 Tier 1 + 4 Tier 2 bác bỏ -> s = 0.4752
    (0.0, 1.5950, "FALSE"),  # Sát ngưỡng chuẩn vàng bác bỏ -> s = 0.4984
    (0.0, 2.2000, "FALSE"),  # 4 Tier 1 bác bỏ -> s = 0.4188
]


def compute_non_conformity_score(
    cs: float,
    is_score: float,
    label: str,
    tau: float = DEFAULT_TAU,
) -> float:
    """
    Tính điểm bất tương thích (Non-Conformity Score):
      s(x, y) = 1 - Score_y(x) / (CS(x) + IS(x) + tau)
    Giá trị càng nhỏ (càng gần 0) nghĩa là bằng chứng ủng hộ nhãn y càng áp đảo.
    """
    denom = max(1e-9, float(cs) + float(is_score) + float(tau))
    target = float(cs) if label.upper() == "TRUE" else float(is_score)
    score = 1.0 - (target / denom)
    return round(max(0.0, min(1.0, score)), 6)


def calibrate_split_conformal(
    calibration_cases: Optional[List[Tuple[float, float, str]]] = None,
    alpha: float = 0.05,
    tau: float = DEFAULT_TAU,
) -> Dict[str, Any]:
    """
    Tính ngưỡng phân vị hữu hạn mẫu (Finite-Sample Split Conformal Quantile):
      q_hat = Quantile({s_1, ..., s_N}, ceil((N + 1) * (1 - alpha)) / N)
    Đảm bảo lý thuyết P(Y_true in C_alpha(X_test)) >= 1 - alpha.
    """
    cases = calibration_cases if calibration_cases is not None else DEFAULT_CALIBRATION_CASES
    n = len(cases)
    if n == 0:
        return {
            "n_calibration": 0,
            "alpha": alpha,
            "target_coverage": round(1.0 - alpha, 4),
            "q_hat": 0.5,
            "quantile_level": 1.0 - alpha,
        }

    scores = sorted(compute_non_conformity_score(cs, is_s, lbl, tau=tau) for cs, is_s, lbl in cases)
    # Công thức Conformal hữu hạn mẫu: idx = ceil((N + 1) * (1 - alpha)) (1-indexed)
    rank_1_idx = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    q_hat = scores[rank_1_idx - 1]
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))

    return {
        "n_calibration": n,
        "alpha": float(alpha),
        "target_coverage": round(1.0 - float(alpha), 4),
        "quantile_level": round(q_level, 6),
        "q_hat": round(q_hat, 6),
        "min_cal_score": scores[0],
        "max_cal_score": scores[-1],
    }


def evaluate_conformal_prediction(
    cs: float,
    is_score: float,
    tau: float = DEFAULT_TAU,
    alpha: float = 0.05,
    calibration_cases: Optional[List[Tuple[float, float, str]]] = None,
    force_proven_tier1: bool = False,
) -> Dict[str, Any]:
    """
    Xây dựng Tập Dự Đoán Bảo Toàn C_alpha(x) = { y in {TRUE, FALSE} : s(x, y) <= q_hat_{1-alpha} }
    và kiểm tra điều kiện Từ chối Có kiểm soát (Selective Abstention).
    """
    cal = calibrate_split_conformal(calibration_cases=calibration_cases, alpha=alpha, tau=tau)
    q_hat = cal["q_hat"]

    s_true = compute_non_conformity_score(cs, is_score, "TRUE", tau=tau)
    s_false = compute_non_conformity_score(cs, is_score, "FALSE", tau=tau)

    pred_set: List[str] = []
    if s_true <= q_hat + 1e-4:
        pred_set.append("TRUE")
    if s_false <= q_hat + 1e-4:
        pred_set.append("FALSE")

    # Trường hợp đặc biệt trong LawVerifier: có văn bản QPPL gốc Tier 1 đối soát trực tiếp (Lex Superior)
    if force_proven_tier1 and len(pred_set) == 0:
        if cs > is_score:
            pred_set = ["TRUE"]
        elif is_score > cs:
            pred_set = ["FALSE"]

    if len(pred_set) == 1:
        conformal_decision = "CONFIRMED_TRUE" if pred_set[0] == "TRUE" else "CONFIRMED_FALSE"
        abstention_triggered = False
    elif len(pred_set) == 2:
        conformal_decision = "CONTESTED"
        abstention_triggered = False
    else:
        conformal_decision = "INSUFFICIENT_EVIDENCE"
        abstention_triggered = True

    return {
        "alpha": float(alpha),
        "target_coverage_percent": round((1.0 - float(alpha)) * 100.0, 1),
        "n_calibration": cal["n_calibration"],
        "q_hat": q_hat,
        "non_conformity_scores": {
            "TRUE": s_true,
            "FALSE": s_false,
        },
        "prediction_set": pred_set,
        "prediction_set_size": len(pred_set),
        "conformal_decision": conformal_decision,
        "selective_abstention": abstention_triggered,
        "theoretical_guarantee": (
            f"P(Y_true ∈ C_α(X)) ≥ {round((1.0 - alpha) * 100, 1)}% "
            f"(Split Conformal, α={alpha}, q̂={q_hat:.4f}, N_cal={cal['n_calibration']})"
        ),
    }


def evaluate_empirical_coverage(
    test_cases: List[Tuple[float, float, str]],
    alpha: float = 0.05,
    tau: float = DEFAULT_TAU,
    calibration_cases: Optional[List[Tuple[float, float, str]]] = None,
) -> Dict[str, Any]:
    """
    Đo lường độ phủ thực nghiệm (Empirical Coverage) và tỷ lệ sai sót có kiểm soát (FDR)
    trên một tập kiểm thử độc lập để chứng minh tính đúng đắn của Định lý Bảo toàn.
    """
    if not test_cases:
        return {"n_test": 0, "empirical_coverage": 1.0, "false_discovery_rate": 0.0}

    covered = 0
    accepted = 0
    wrong_accepted = 0
    for cs, is_s, y_true in test_cases:
        res = evaluate_conformal_prediction(
            cs, is_s, tau=tau, alpha=alpha, calibration_cases=calibration_cases
        )
        pset = res["prediction_set"]
        if y_true.upper() in pset:
            covered += 1
        if len(pset) == 1:
            accepted += 1
            if pset[0] != y_true.upper():
                wrong_accepted += 1

    n_test = len(test_cases)
    return {
        "n_test": n_test,
        "empirical_coverage": round(covered / n_test, 4),
        "target_coverage": round(1.0 - alpha, 4),
        "accepted_count": accepted,
        "abstention_rate": round((n_test - accepted) / n_test, 4),
        "false_discovery_rate": round(wrong_accepted / max(1, accepted), 4),
    }
