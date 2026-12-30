# -*- coding: utf-8 -*-
"""
Regression test suite for Cross-Sector Legal Routing & Noise Elimination:
Verifies exact fixes for the Organ/Tissue Donation Law case study:
  1. Niche religious custom domains (btgcp.gov.vn, vaticannews.va...) are topic-gated
     and never pollute non-religious legal/news queries.
  2. Sectoral Health Law routing automatically includes moh.gov.vn, suckhoedoisong.vn, kcb.vn, vnhot.vn.
  3. Named-statute mismatch filters out unrelated laws (e.g., Luật Tín ngưỡng, tôn giáo)
     and IVF/reproductive decrees (tinh trùng, noãn, phôi).
  4. Pre-enactment draft articles ('FILE WORD Dự thảo...', 'Những đề xuất trong dự thảo...')
     and navigation menu boilerplate are never promoted to ENTAILMENT or passed_threshold=True.
  5. Structural counts (7 chương, 39 điều) and effective dates (01/01/2028 == ngày 01 tháng 01 năm 2028)
     both confirm faithful claims and catch counterfactual hallucinations.
"""

import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
FL_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
if FL_ROOT not in sys.path:
    sys.path.insert(0, FL_ROOT)

from nlp_engine.base_verifier import Evidence
from nlp_engine.law_verifier import LawVerifier
from nlp_engine.legal_contrast import (
    claims_legal_contradiction,
    extract_effective_dates,
    extract_law_structure_counts,
    extract_named_law_titles,
    is_legal_mismatch,
    make_legal_search_query,
    summarize_legal_correction,
)
from configs.law_sources import sectoral_law_domains_for_claim, tier_of_law
from configs.user_trust_profile import is_niche_domain_relevant


CLAIM_ORGAN_LAW = (
    "Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi), "
    "được Quốc hội khóa XVI thông qua ngày 21/11/2026, gồm 7 chương, 39 điều, "
    "có hiệu lực từ 01/01/2028"
)


def test_1_topic_gated_niche_domains_and_sectoral_health_routing():
    # Religious domains must be blocked when asking about Health/Traffic Law,
    # but allowed when asking about Religious Law
    assert is_niche_domain_relevant("btgcp.gov.vn", CLAIM_ORGAN_LAW) is False
    assert is_niche_domain_relevant("vaticannews.va", CLAIM_ORGAN_LAW) is False
    assert is_niche_domain_relevant(
        "btgcp.gov.vn",
        "Quốc hội thông qua Luật Tín ngưỡng, tôn giáo (sửa đổi)",
    ) is True

    # Health law routing must include Vietnamese health authorities
    health_doms = sectoral_law_domains_for_claim(CLAIM_ORGAN_LAW)
    assert "moh.gov.vn" in health_doms
    assert "suckhoedoisong.vn" in health_doms
    assert "kcb.vn" in health_doms
    assert "vnhot.vn" in health_doms
    assert "btgcp.gov.vn" not in health_doms
    assert tier_of_law("moh.gov.vn") == 1
    assert tier_of_law("suckhoedoisong.vn") == 2

    # Grounding query must preserve full comma-containing law title
    titles = extract_named_law_titles(CLAIM_ORGAN_LAW)
    assert titles and "ghép mô" in titles[0].lower() and "lấy xác" in titles[0].lower()
    q = make_legal_search_query(CLAIM_ORGAN_LAW)
    assert "ghép mô" in q.lower()


def test_2_real_world_noisy_candidates_filtered_cleanly():
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    lv = LawVerifier(db_path)

    evidences = [
        # 1. Religious law noise #1 (from screenshot)
        Evidence(
            text="Hội thảo lấy ý kiến chức sắc, chức việc các tổ chức tôn giáo vào hồ sơ dự thảo Nghị định hướng dẫn thi hành Luật Tín ngưỡng, tôn giáo (sửa đổi).",
            source_url="https://btgcp.gov.vn/hoi-thao-ton-giao",
            tier=1, origin="law_search", domain_name="btgcp.gov.vn",
        ),
        # 2. Religious law noise #2 with conflicting 9 chapters, 61 articles (from screenshot)
        Evidence(
            text="Ngày 23/4/2026, tại Kỳ họp thứ Nhất, Quốc hội khóa XVI đã thông qua Luật Tín ngưỡng, tôn giáo số 07/2026/QH16. Luật gồm 9 chương, 61 điều, có hiệu lực thi hành.",
            source_url="https://btgcp.gov.vn/luat-tin-nguong-ton-giao",
            tier=1, origin="law_search", domain_name="btgcp.gov.vn",
        ),
        # 3. Gov portal menu boilerplate (from screenshot)
        Evidence(
            text="+ Tin hoạt động của Ban Tôn giáo Chính phủ * Công tác cải cách hành chính + Lịch làm việc của Lãnh đạo Ban + Dự án, đấu thầu mua sắm công + Ý kiến góp ý",
            source_url="https://btgcp.gov.vn/tin-hoat-dong",
            tier=1, origin="law_search", domain_name="btgcp.gov.vn",
        ),
        # 4. Assisted reproduction / IVF noise (from screenshot)
        Evidence(
            text="1. Nam từ đủ hai mươi tuổi trở lên, nữ từ đủ mười tám tuổi trở lên, có năng lực hành vi dân sự đầy đủ có quyền hiến, nhận tinh trùng, noãn, phôi trong thụ tinh",
            source_url="https://vanban.chinhphu.vn/ivf-decree",
            tier=1, origin="law_search", domain_name="vanban.chinhphu.vn",
        ),
        # 5. Old October pre-vote draft Word file (from screenshot)
        Evidence(
            text="FILE WORD Dự thảo Luật Hiến lấy ghép mô bộ phận cơ thể người và hiến lấy xác sửa đổi thế nào? Ngày 12/10/2026 đã có Dự thảo Luật Hiến, lấy, ghép mô, bộ phận",
            source_url="https://thuvienphapluat.vn/file-word-du-thao-12-10-2026",
            tier=1, origin="law_search", domain_name="thuvienphapluat.vn",
        ),
        # 6. Genuine Ministry of Health article confirming passage
        Evidence(
            text="Bộ Y tế: Quốc hội khóa XVI chính thức thông qua Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi) gồm 7 chương, 39 điều, có hiệu lực từ 01/01/2028.",
            source_url="https://moh.gov.vn/luat-hien-ghep-mo-tang-2026",
            tier=1, origin="law_search", domain_name="moh.gov.vn",
        ),
        # 7. Genuine effective-date clause from LuatVietNam (from screenshot)
        Evidence(
            text="Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi) — Chương VII ĐIỀU KHOẢN THI HÀNH Điều 38. Hiệu lực thi hành 1. Luật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2028. 2. Luật số 75/2006/QH11 hết hiệu lực.",
            source_url="https://luatvietnam.vn/luat-hien-ghep-mo-2026",
            tier=2, origin="law_search", domain_name="luatvietnam.vn",
        ),
        # 8. Genuine Sức khỏe & Đời sống article
        Evidence(
            text="Giải trình về Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi) gồm 7 chương, 39 điều được Quốc hội thông qua ngày 21/11/2026, Bộ trưởng Đào Hồng Lan nhấn mạnh ý nghĩa nhân đạo.",
            source_url="https://suckhoedoisong.vn/quoc-hoi-thong-qua-luat-hien-ghep-mo",
            tier=2, origin="law_search", domain_name="suckhoedoisong.vn",
        ),
    ]

    matches = lv.match(CLAIM_ORGAN_LAW, evidences)
    matched_domains = [m.evidence.domain_name for m in matches]

    assert "btgcp.gov.vn" not in matched_domains, "Religious law noise must not pass match()"
    assert "vanban.chinhphu.vn" not in matched_domains, "IVF sperm/embryo decree must not pass match()"
    assert "thuvienphapluat.vn" not in matched_domains, "Pre-vote Oct 12 draft file must stay NEUTRAL"
    assert set(matched_domains) == {"moh.gov.vn", "luatvietnam.vn", "suckhoedoisong.vn"}

    # Ensure no NEUTRAL candidate ever has passed_threshold == True
    for c in lv.last_candidates:
        if c["nli_label"] == "NEUTRAL":
            assert c["passed_threshold"] is False, f"NEUTRAL candidate wrongly marked passed: {c}"

    verdict_res = lv.decide(CLAIM_ORGAN_LAW, matches)
    assert verdict_res.verdict == "CONFIRMED_TRUE"


def test_3_counterfactual_structure_and_effective_date_hallucination():
    ev_text = (
        "Quốc hội thông qua Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi) "
        "gồm 7 chương, 39 điều, có hiệu lực thi hành từ ngày 01 tháng 01 năm 2028."
    )
    assert extract_law_structure_counts(ev_text) == {"chapters": {7}, "articles": {39}}
    assert extract_effective_dates(ev_text) == {(1, 1, 2028)}
    assert claims_legal_contradiction(ev_text, CLAIM_ORGAN_LAW) is False

    bad_date_claim = (
        "Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi), "
        "gồm 7 chương, 39 điều, có hiệu lực từ 01/07/2027"
    )
    assert claims_legal_contradiction(ev_text, bad_date_claim) is True
    corr_date = summarize_legal_correction(bad_date_claim, [ev_text])
    assert "01/01/2028" in corr_date

    bad_struct_claim = (
        "Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác (sửa đổi), "
        "được Quốc hội thông qua gồm 10 chương, 65 điều, có hiệu lực từ 01/01/2028"
    )
    assert claims_legal_contradiction(ev_text, bad_struct_claim) is True
    corr_struct = summarize_legal_correction(bad_struct_claim, [ev_text])
    assert "7 chương" in corr_struct and "39 điều" in corr_struct


if __name__ == "__main__":
    test_1_topic_gated_niche_domains_and_sectoral_health_routing()
    test_2_real_world_noisy_candidates_filtered_cleanly()
    test_3_counterfactual_structure_and_effective_date_hallucination()
    print("ALL CROSS-SECTOR LAW NOISE FILTERING & HEALTH ROUTING TESTS PASSED!")
