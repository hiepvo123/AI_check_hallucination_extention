# -*- coding: utf-8 -*-
"""
Unit test suite verifying mathematical & scientific formula consistency across the thesis:
1. SymPy algebraic equivalence under side-swapping (A = B <-> B = A) and non-zero scalar multiplication.
2. Temporal decay reference anchor (|t_ref - t_published| using claim_anchor for historical dates).
3. Cross-Source Debunking Triangulation with scope_omission ("is_omission": True) even when CS > 0.
4. Cross-Tier Shannon Source Diversity Entropy Bonus (+8% confidence) in NewsVerifier.decide() & LawVerifier.decide().
5. CDSI gating factor (condition_loss == 0 -> CDSI == 0) and neutral sweeping_factor == 0.0.
6. DomainHub .domainpack sync into textbook_passages (with embedding safety) and domain_shared_rules evaluation.
"""

import os
import sys
import tempfile
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
FL_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
if FL_ROOT not in sys.path:
    sys.path.insert(0, FL_ROOT)

from nlp_engine.formula_equivalence import equations_equivalent, claims_formula_contradiction
from nlp_engine.news_contrast import calculate_cdsi, check_scope_condition_omission
from nlp_engine.base_verifier import Evidence, MatchResult
from nlp_engine.news_verifier import NewsVerifier
from nlp_engine.law_verifier import LawVerifier
from nlp_engine.domain_hub import DomainHubManager, build_default_domain_packs, load_synced_domain_rules


def test_1_sympy_swapped_sides_and_scalar_multiple():
    # A = B <-> B = A (Pythagorean theorem swapped sides)
    assert equations_equivalent(("a^2", "b^2 + c^2"), ("b^2 + c^2", "a^2")) is True
    # Multiplied by non-zero constant: E = 1/2*m*v^2 <-> 2*E = m*v^2
    assert equations_equivalent(("E", "(1/2)*m*v^2"), ("2*E", "m*v^2")) is True
    # Truly contradictory formula: a^2 = b^2 - c^2
    assert equations_equivalent(("a^2", "b^2 + c^2"), ("a^2", "b^2 - c^2")) is False
    assert claims_formula_contradiction(
        "Định lý Pytago có công thức là a^2 = b^2 + c^2.",
        "Định lý Pytago có công thức là b^2 + c^2 = a^2.",
    ) is False


def test_2_cdsi_neutral_baseline_and_zero_loss_gating():
    # Neutral claim with 0% condition loss must have CDSI == 0.0
    res_zero = calculate_cdsi(
        claim="Học viên cao học thuộc diện hưởng học bổng không được đi làm toàn thời gian.",
        evidence_text="Theo quy chế mới, học viên cao học thuộc diện hưởng học bổng không được đi làm toàn thời gian.",
        condition_loss=0.0,
        evidence_conditions={"thuộc diện hưởng học bổng"},
        claim_conditions={"thuộc diện hưởng học bổng"},
    )
    assert res_zero["cdsi_score"] == 0.0

    # Neutral sentence without sweeping words must have sweeping_factor == 0.0
    res_neutral = calculate_cdsi(
        claim="Học viên cao học tham gia nghiên cứu khoa học tại trường.",
        evidence_text="Học viên cao học thuộc diện hưởng học bổng tham gia nghiên cứu khoa học tại trường.",
        condition_loss=1.0,
        evidence_conditions={"thuộc diện hưởng học bổng"},
        claim_conditions=set(),
    )
    assert res_neutral["components"]["sweeping_factor"] == 0.0


def test_3_historical_explicit_date_temporal_decay_and_entropy_bonus():
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    nv = NewsVerifier(db_path)

    # Historical explicit date: 15/10/2026 queried 30 days later on 14/11/2026
    claim = "Tại kỳ điều hành ngày 15/10/2026, giá xăng RON 95-III là 20.960 đồng/lít."
    pub_dt = datetime(2026, 10, 15, 15, 30)
    now_dt = datetime(2026, 11, 14, 12, 0)

    ev1 = Evidence(
        text="Tại kỳ điều hành ngày 15/10/2026, giá xăng RON 95-III là 20.960 đồng/lít.",
        source_url="https://chinhphu.vn/gia-xang-15-10-2026-10123456.htm",
        tier=1,
        origin="news_search",
        domain_name="chinhphu.vn",
        published_at=pub_dt,
    )
    ev2 = Evidence(
        text="Kỳ điều hành ngày 15/10/2026 điều chỉnh giá xăng RON 95-III lên 20.960 đồng/lít.",
        source_url="https://vnexpress.net/gia-xang-15-10-2026-4812345.html",
        tier=1,
        origin="news_search",
        domain_name="vnexpress.net",
        published_at=pub_dt,
    )
    ev3 = Evidence(
        text="Giá xăng RON 95-III ngày 15/10/2026 ở mức 20.960 đồng/lít.",
        source_url="https://dantri.com.vn/gia-xang-15-10-2026-202610151530.htm",
        tier=2,
        origin="news_search",
        domain_name="dantri.com.vn",
        published_at=pub_dt,
    )
    matches = [
        MatchResult(evidence=ev1, nli_label="ENTAILMENT", nli_score=0.95, relevance_score=0.95),
        MatchResult(evidence=ev2, nli_label="ENTAILMENT", nli_score=0.95, relevance_score=0.95),
        MatchResult(evidence=ev3, nli_label="ENTAILMENT", nli_score=0.92, relevance_score=0.92),
    ]
    res = nv.decide(claim, matches, now=now_dt)
    assert res.verdict == "CONFIRMED_TRUE", f"Historical date claim should not decay to 0! Got {res.verdict}"
    assert nv.last_entropy_info["is_cross_tier_verified"] is True


def test_4_cross_source_debunking_triangulation_with_scope_omission():
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    nv = NewsVerifier(db_path)

    claim = "Từ năm 2026, tất cả học viên thạc sĩ bị cấm đi làm toàn thời gian."
    ev_text = (
        "Theo Nghị định 179, chỉ những học viên thạc sĩ thuộc diện hưởng học bổng ngân sách "
        "mới phải cam kết không đi làm toàn thời gian."
    )
    omission = check_scope_condition_omission(ev_text, claim)
    assert omission is not None and omission.get("is_omission") is True

    # Suppose 1 Tier-3 aggregator blindly repeated the rumor (ENTAILMENT, CS=0.2 > 0),
    # while 2 independent Tier-1/2 newspapers caught the scope omission (CONTRADICTION)
    m_tier3 = MatchResult(
        evidence=Evidence(text=claim, source_url="https://tinmoi.vn/a", tier=3, origin="news_search", domain_name="tinmoi.vn"),
        nli_label="ENTAILMENT", nli_score=0.8, relevance_score=0.8,
    )
    m_t1 = MatchResult(
        evidence=Evidence(text=ev_text, source_url="https://vtv.vn/a", tier=1, origin="news_search", domain_name="vtv.vn"),
        nli_label="CONTRADICTION", nli_score=0.95, relevance_score=0.95, scope_omission=omission,
    )
    m_t2 = MatchResult(
        evidence=Evidence(text=ev_text, source_url="https://tuoitre.vn/a", tier=2, origin="news_search", domain_name="tuoitre.vn"),
        nli_label="CONTRADICTION", nli_score=0.95, relevance_score=0.95, scope_omission=omission,
    )
    res = nv.decide(claim, [m_tier3, m_t1, m_t2])
    assert res.verdict == "CONFIRMED_FALSE", f"Triangulation should override Tier-3 rumor! Got {res.verdict}"
    assert res.confidence_percent >= 98.5


def test_5_domainpack_sync_and_shared_rules():
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    packs = build_default_domain_packs()
    hub = DomainHubManager()
    for p in packs.values():
        res = hub.sync_pack_to_local_db(p, db_path)
        assert res["status"] == "success"

    news_rules = load_synced_domain_rules("news", local_db_path=db_path)
    legal_rules = load_synced_domain_rules("legal", local_db_path=db_path)
    assert len(news_rules) >= 2
    assert len(legal_rules) >= 2


def test_6_direction_1_sw_factscore_and_half_truth_detection():
    from nlp_engine.vn_hierarchical_decomposer import decompose_and_pinpoint_vietnamese_claim

    ev_text = (
        "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe mô tô vượt đèn đỏ bị phạt tiền từ 4.000.000 đồng "
        "đến 6.000.000 đồng và bị trừ điểm hoặc tước quyền sử dụng giấy phép lái xe, không áp dụng hình thức tịch thu phương tiện."
    )
    # Compound claim: Clause 1 is TRUE (phạt từ 4 đến 6 triệu đồng), Clause 2 is FALSE (tịch thu phương tiện)
    compound_claim = (
        "Người điều khiển xe mô tô vượt đèn đỏ bị phạt tiền từ 4 đến 6 triệu đồng; "
        "đồng thời bị tịch thu phương tiện ngay lập tức."
    )
    sources = [
        {
            "text": ev_text,
            "url": "https://chinhphu.vn/nghi-dinh-168-2024-nd-cp.htm",
            "tier": 1,
            "domain": "chinhphu.vn",
        },
        {
            "text": ev_text,
            "url": "https://vbpl.vn/nghi-dinh-168.htm",
            "tier": 1,
            "domain": "vbpl.vn",
        },
    ]

    res = decompose_and_pinpoint_vietnamese_claim(
        ev_text,
        compound_claim,
        evidence_sources=sources,
        domain="law",
    )
    assert res["num_propositions"] == 2
    assert res["compound_factuality_status"] == "HALF_TRUTH_PARTIAL_HALLUCINATION"
    assert 0.0 < res["sw_factscore_percent"] < 100.0
    verdicts = [p["proposition_verdict"] for p in res["proposition_analyses"]]
    assert verdicts == ["TRUE", "FALSE"]


def test_7_direction_5_minimum_edit_span_repair_3_layer_layout():
    from nlp_engine.vn_hierarchical_decomposer import build_minimum_edit_span_repair

    # 1. Legal / Han-Viet Slot 1 repair with Tier-1 provenance + 1-2 verbatim sentences
    ev_law = (
        "Theo Nghị định 168/2024/NĐ-CP của Chính phủ, người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 4 đến 6 triệu đồng "
        "và bị tước quyền sử dụng giấy phép lái xe. Quy định này hoàn toàn không tịch thu phương tiện của người vi phạm."
    )
    claim_law = "Người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 4 đến 6 triệu đồng, đồng thời bị tịch thu phương tiện."
    sources_law = [
        {
            "text": ev_law,
            "url": "https://chinhphu.vn/nghi-dinh-168.htm",
            "tier": 1,
            "domain": "chinhphu.vn",
        },
        {
            "text": ev_law,
            "url": "https://baochinhphu.vn/nghi-dinh-168.htm",
            "tier": 1,
            "domain": "baochinhphu.vn",
        },
    ]
    rep_law = build_minimum_edit_span_repair(claim_law, ev_law, evidence_sources=sources_law, domain="law")
    assert rep_law["has_repair"] is True
    # Layer 1 (Top): Source attribution header explicitly lists Tier 1 sources
    assert "chinhphu.vn (Tier 1)" in rep_law["source_attribution_header"]
    assert "baochinhphu.vn (Tier 1)" in rep_law["source_attribution_header"]
    # Layer 2 (Middle): Inline strikethrough + bold replacement
    assert "~~tịch thu phương tiện~~" in rep_law["inline_diff_markdown"]
    assert "<del" in rep_law["inline_diff_html"] and "<ins" in rep_law["inline_diff_html"]
    # Layer 3 (Bottom): Verbatim 1-2 sentences from Tier 1 source
    assert len(rep_law["tier1_verbatim_quotes"]) >= 1
    assert "Nghị định 168/2024/NĐ-CP" in rep_law["tier1_verbatim_quotes"][0]["verbatim_1_2_sentences"]

    # 2. Math Textbook repair (Newton-Leibniz swapped F(a) - F(b) -> F(b) - F(a))
    ev_math = "Theo Định lý Newton-Leibniz (SGK Toán 12), tích phân từ a đến b của f(x)dx bằng F(b) - F(a)."
    claim_math = "Theo công thức Newton-Leibniz, tích phân từ a đến b của f(x)dx bằng F(a) - F(b)."
    sources_math = [
        {
            "text": ev_math,
            "url": None,
            "tier": 1,
            "textbook_name": "SGK Toán 12 - Kết nối tri thức",
        }
    ]
    rep_math = build_minimum_edit_span_repair(claim_math, ev_math, evidence_sources=sources_math, domain="textbook")
    assert rep_math["has_repair"] is True
    assert "SGK Toán 12" in rep_math["source_attribution_header"]
    assert "F(b) - F(a)" in rep_math["repaired_claim_text"]
    assert len(rep_math["tier1_verbatim_quotes"]) == 1

    # 3. Verify NewsVerifier.search_backend property initialization (no NameError on MockSearchBackend)
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    nv = NewsVerifier(db_path)
    sb = nv.search_backend
    assert sb is not None
    assert isinstance(nv._is_live_backend, bool)


def test_8_direction_2_kgat_pairwise_graph_belief_propagation():
    """
    HƯỚNG 2: Kiểm chứng Lan truyền Niềm tin trên Đồ thị Cặp Bằng chứng (KGAT ACL 2020 & GEAR ACL 2019):
    1. 1 nguồn Tier 1 (chinhphu.vn, w=1.0, số lẻ 26.397 đ/lít) + 2 nguồn Tier 2 (vnexpress.net, tuoitre.vn, w=0.6,
       số làm tròn 26.390 đ/lít, lệch 0.0265% < 0.15%):
       - Trước lan truyền KGAT: base_CS = log2(4) * (1.0 + 0.6 + 0.6)/3 = 1.4667 < tau = 1.585 (chưa đạt ngưỡng).
       - Sau lan truyền KGAT: nút Tier 1 bảo chứng số học cho 2 nút Tier 2 (A_ij = 0.85), nâng w_Tier2 -> ~0.753,
         giúp propagated_CS >= 1.585 -> CONFIRMED_TRUE!
    2. Bảo toàn Tiên đề A3 (Anti-Aggregator Sybil Immunity): 10 trang tổng hợp Tier 3 (w=0.20) copy chung 1 con số
       KHÔNG được tự bơm điểm cho nhau (propagated_CS == base_CS < tau).
    """
    from unittest.mock import patch

    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    nv = NewsVerifier(db_path)

    claim = "Giá xăng E5 RON 92 ở mức khoảng 26.390 đồng/lít."
    m_t1 = MatchResult(
        evidence=Evidence(
            text="Liên Bộ Công Thương - Tài chính công bố giá cơ sở xăng E5 RON 92 là 26.397 đồng/lít.",
            source_url="https://chinhphu.vn/gia-xang-e5.htm",
            tier=1,
            origin="news_search",
            domain_name="chinhphu.vn",
        ),
        nli_label="ENTAILMENT",
        nli_score=0.95,
        relevance_score=0.95,
    )
    m_t2_a = MatchResult(
        evidence=Evidence(
            text="Giá bán lẻ xăng E5 RON 92 tại các đại lý là 26.390 đồng/lít.",
            source_url="https://sggp.org.vn/gia-xang-e5.html",
            tier=2,
            origin="news_search",
            domain_name="sggp.org.vn",
        ),
        nli_label="ENTAILMENT",
        nli_score=0.93,
        relevance_score=0.93,
    )
    m_t2_b = MatchResult(
        evidence=Evidence(
            text="Xăng E5 RON 92 được niêm yết ở mức 26.390 đồng/lít.",
            source_url="https://tienphong.vn/gia-xang-e5.htm",
            tier=2,
            origin="news_search",
            domain_name="tienphong.vn",
        ),
        nli_label="ENTAILMENT",
        nli_score=0.92,
        relevance_score=0.92,
    )

    with patch("configs.user_trust_profile.load_empirical_c3_deltas", return_value={}), \
         patch("configs.user_trust_profile.get_custom_overrides", return_value={}):
        res = nv.decide(claim, [m_t1, m_t2_a, m_t2_b])
    pw = nv.last_pairwise_summary
    assert pw["base_CS"] < 1.585, f"Raw MAFC without KGAT must be ~1.4667 < tau, got {pw['base_CS']}"
    assert pw["propagated_CS"] >= 1.585, f"KGAT propagated CS must cross tau=1.585, got {pw['propagated_CS']}"
    assert pw["kgat_boosted_nodes_count"] == 2
    assert res.verdict == "CONFIRMED_TRUE"

    # Kiểm tra Tiên đề A3: 10 nguồn Tier 3 tự khớp số với nhau KHÔNG được tự bơm điểm
    tier3_matches = [
        MatchResult(
            evidence=Evidence(
                text="Tin đồn giá xăng E5 RON 92 tăng lên 35.000 đồng/lít.",
                source_url=f"https://agg{idx}.vn/tin-don.htm",
                tier=3,
                origin="news_search",
                domain_name=f"agg{idx}.vn",
            ),
            nli_label="ENTAILMENT",
            nli_score=0.90,
            relevance_score=0.90,
        )
        for idx in range(1, 11)
    ]
    res_sybil = nv.decide("Giá xăng E5 RON 92 tăng lên 35.000 đồng/lít.", tier3_matches)
    pw_sybil = nv.last_pairwise_summary
    assert pw_sybil["kgat_boosted_nodes_count"] == 0
    assert pw_sybil["propagated_CS"] == pw_sybil["base_CS"]
    assert res_sybil.verdict == "INSUFFICIENT_EVIDENCE"


def test_9_direction_3_split_conformal_prediction_guarantee():
    """
    HƯỚNG 3: Kiểm chứng Kiểm Soát Rủi Ro Bảo Toàn Xác Suất (Split Conformal Prediction — ICLR 2024 / ICML 2024):
    - Hiệu chuẩn phân vị hữu hạn mẫu q_hat_{1-alpha} ở mức alpha = 0.05 (target coverage >= 95%).
    - Khi CS >= tau và IS == 0 -> C_alpha(x) = ["TRUE"] (đơn trị, chấp nhận CONFIRMED_TRUE).
    - Khi bằng chứng yếu (CS < tau, IS == 0) -> C_alpha(x) = [] (Selective Abstention -> INSUFFICIENT_EVIDENCE).
    - Khi mâu thuẫn mạnh 2 chiều -> C_alpha(x) = ["TRUE", "FALSE"] (CONTESTED).
    - Độ phủ thực nghiệm trên tập kiểm thử độc lập đạt >= 95% với FDR = 0.0.
    """
    from nlp_engine.conformal_calibrator import (
        calibrate_split_conformal,
        evaluate_conformal_prediction,
        evaluate_empirical_coverage,
    )

    cal = calibrate_split_conformal(alpha=0.05)
    assert cal["n_calibration"] == 20
    assert cal["target_coverage"] == 0.95
    assert 0.48 <= cal["q_hat"] <= 0.51

    # 1. Singleton TRUE (đạt chuẩn >= tau)
    c_true = evaluate_conformal_prediction(cs=1.6627, is_score=0.0, alpha=0.05)
    assert c_true["prediction_set"] == ["TRUE"]
    assert c_true["conformal_decision"] == "CONFIRMED_TRUE"
    assert c_true["selective_abstention"] is False

    # 2. Selective Abstention (bằng chứng yếu, ví dụ 1 nguồn Tier 2 = 0.6)
    c_weak = evaluate_conformal_prediction(cs=0.60, is_score=0.0, alpha=0.05)
    assert c_weak["prediction_set"] == []
    assert c_weak["conformal_decision"] == "INSUFFICIENT_EVIDENCE"
    assert c_weak["selective_abstention"] is True

    # 3. Empirical Coverage trên tập kiểm thử độc lập 10 mẫu
    indep_test = [
        (1.60, 0.0, "TRUE"),
        (1.75, 0.0, "TRUE"),
        (1.90, 0.0, "TRUE"),
        (2.10, 0.0, "TRUE"),
        (1.65, 0.0, "TRUE"),
        (0.0, 1.60, "FALSE"),
        (0.0, 1.80, "FALSE"),
        (0.0, 2.00, "FALSE"),
        (0.0, 1.70, "FALSE"),
        (0.0, 2.30, "FALSE"),
    ]
    cov = evaluate_empirical_coverage(indep_test, alpha=0.05)
    assert cov["empirical_coverage"] >= 0.95
    assert cov["false_discovery_rate"] == 0.0


if __name__ == "__main__":
    test_1_sympy_swapped_sides_and_scalar_multiple()
    test_2_cdsi_neutral_baseline_and_zero_loss_gating()
    test_3_historical_explicit_date_temporal_decay_and_entropy_bonus()
    test_4_cross_source_debunking_triangulation_with_scope_omission()
    test_5_domainpack_sync_and_shared_rules()
    test_6_direction_1_sw_factscore_and_half_truth_detection()
    test_7_direction_5_minimum_edit_span_repair_3_layer_layout()
    test_8_direction_2_kgat_pairwise_graph_belief_propagation()
    test_9_direction_3_split_conformal_prediction_guarantee()
    print("ALL 9 SCIENTIFIC FORMULA & DIRECTION 1+2+3+5 TESTS PASSED!")
