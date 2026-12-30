"""
LawVerifier — Specialized Verifier for Legal Claims (Case Study)
================================================================
Kế thừa kiến trúc từ NewsVerifier nhưng chuyên môn hóa cho Pháp luật:
1. Sử dụng LAW_TIER_1_DOMAINS (vbpl.vn, congbao.chinhphu.vn, thuvienphapluat.vn, toaan.gov.vn...).
2. Tăng cường trọng số văn bản quy phạm pháp luật (Tier 1 = 1.0, Tier 2 = 0.6, Tier 3 = 0.2).
3. Đòi hỏi độ đồng thuận cao: Nguồn Tier 1 (Văn bản gốc) có thẩm quyền tối cao (1 nguồn Tier 1 là đủ),
   trong khi nguồn thứ cấp Tier 2/3 đòi hỏi tối thiểu 2 nguồn độc lập.
4. Lớp đối soát quy phạm và mức phạt (Normative & Penalty Contrast): Khắc phục hạn chế
   của Cross-Encoder NLI trên số liệu tiền phạt và thời hạn tù.
"""

from __future__ import annotations
import math
from datetime import datetime
from typing import List, Optional

from nlp_engine.news_verifier import NewsVerifier, _normalize_url_for_dedup
from nlp_engine.base_verifier import Evidence, MatchResult, VerificationResult
from configs import law_sources
from configs.law_sources import (
    LAW_TIER_WEIGHTS,
    law_search_domains,
    sectoral_law_domains_for_claim,
    tier_of_law,
)


def _fmt_pub_date(dt_val) -> Optional[str]:
    if dt_val is None:
        return None
    return dt_val.isoformat() if hasattr(dt_val, "isoformat") else str(dt_val)


class LawVerifier(NewsVerifier):
    domain = "law"

    def __init__(self, db_path: str):
        super().__init__(db_path)
        # Trong luật, cần ít nhất 2 nguồn độc lập nếu là Tier 2/3, hoặc tối thiểu 1 nguồn Tier 1 (Văn bản gốc)
        self.min_independent_src = 2
        from configs.config import NEWS_CONSENSUS_THRESHOLD
        self.consensus_threshold = NEWS_CONSENSUS_THRESHOLD

    def retrieve_evidence(self, claim: str, expand: bool = False) -> List[Evidence]:
        """Ghi đè retrieve_evidence để tập trung search vào các domain pháp luật & bộ chuyên ngành liên quan."""
        import re
        top_n_12 = self.top_n_tier12 * 2 if expand else self.top_n_tier12
        top_n_3 = self.top_n_tier3 * 2 if expand else self.top_n_tier3
        from nlp_engine.legal_contrast import make_legal_search_query
        normative_q = make_legal_search_query(claim)
        queries = [claim]
        if normative_q and normative_q != claim:
            queries.append(normative_q)
        if expand:
            from nlp_engine.news_verifier import _query_variants
            for vq in _query_variants(claim):
                if vq not in queries:
                    queries.append(vq)

        results = []
        seen_urls = set()

        def _append_candidates(cand_list):
            for r in cand_list or []:
                if not r.url:
                    continue
                url_l = r.url.lower()
                if any(bad in url_l for bad in (
                    "adsclick", "/adclick", "/quang-cao", "/banner/", "/adv/",
                    "/chu-de/", "/tieu-diem/", "/tags/", "/tag/",
                )):
                    continue
                dedup_key = _normalize_url_for_dedup(r.url)
                if dedup_key in seen_urls:
                    continue
                seen_urls.add(dedup_key)
                results.append(r)

        custom_prio = []
        try:
            from configs.user_trust_profile import get_priority_custom_domains
            custom_prio = get_priority_custom_domains("law", query_text=claim)
        except Exception:
            pass

        sectoral_domains = sectoral_law_domains_for_claim(claim)

        from nlp_engine.news_verifier import _claim_hash, _normalize
        from nlp_engine.search_backends import SearchCandidate
        normalized = _normalize(claim)
        cache_key = _claim_hash("law:" + normalized)
        cached = None if expand else self._cache_lookup(cache_key)
        if cached:
            _append_candidates([SearchCandidate(**item) for item in cached])
        for q in ([] if results else queries):
            if custom_prio:
                _append_candidates(self.search_backend.search(
                    q, site_filter=custom_prio, top_n=max(3, len(custom_prio) * 2)
                ))

            # Ưu tiên chuyên ngành: Nếu câu hỏi luật gắn với Y tế / Giáo dục / Lao động / Tài chính...,
            # truy vấn trực tiếp cổng Bộ chủ quản (vd moh.gov.vn, suckhoedoisong.vn, kcb.vn, vnhot.vn)
            # để không bị các cổng tổng hợp lớn lấn át hết kết quả.
            if sectoral_domains:
                _append_candidates(self.search_backend.search(
                    q, site_filter=sectoral_domains, top_n=max(4, top_n_12 // 2)
                ))

            # Ưu tiên số 1: Tìm kiếm trong các cổng văn bản luật và cơ quan nhà nước
            _append_candidates(self.search_backend.search(
                q, site_filter=law_search_domains(query_text=claim), top_n=top_n_12
            ))

            # Dự phòng: Báo chí chính thống
            if law_sources.LAW_TIER_3_DOMAINS:
                _append_candidates(self.search_backend.search(
                    q, site_filter=law_sources.LAW_TIER_3_DOMAINS, top_n=top_n_3
                ))

        if results and not cached:
            self._cache_store(cache_key, normalized, [
                dict(url=r.url, domain=r.domain, title=r.title, snippet=r.snippet,
                     published_at=r.published_at) for r in results
            ])
        from nlp_engine.news_verifier import _extract_published_at
        evidence_list: List[Evidence] = []
        for cand in results:
            tier = tier_of_law(cand.domain)
            title_clean = re.sub(r"\s+", " ", (cand.title or "")).strip()
            snip_clean = (cand.snippet or "").strip()
            if title_clean and title_clean.lower()[:35] not in snip_clean.lower():
                combined_text = f"{title_clean} — {snip_clean}" if snip_clean else title_clean
            else:
                combined_text = snip_clean or title_clean

            pub_dt = _extract_published_at(
                cand.url or "", title_clean, cand.published_at, snippet=snip_clean
            )
            evidence_list.append(Evidence(
                text=combined_text,
                source_url=cand.url,
                tier=tier,
                origin="law_search",
                domain_name=cand.domain,
                extra={"title": title_clean} if title_clean else {},
                published_at=pub_dt,
            ))
        return self._with_local_fallback(claim, evidence_list, tier_of_law)

    def match(self, claim: str, evidence: List[Evidence]) -> List[MatchResult]:
        """Đối soát quy phạm & mức phạt số học (Normative & Penalty Contrast - KHÔNG DÙNG NLI)."""
        import re
        self.last_candidates = []
        self.last_blocked_by_user_count = 0
        if not evidence:
            return []

        from nlp_engine.legal_contrast import (
            LEGAL_PROPOSED_MARKERS,
            claims_legal_contradiction,
            compute_substantive_legal_overlap,
            has_unsubstantiated_legal_numbers,
            is_legal_mismatch,
        )
        from nlp_engine.news_contrast import _content_word_overlap, is_news_boilerplate
        from configs.user_trust_profile import is_domain_blocked

        c_lower = claim.lower()
        claim_modern_years = {int(y) for y in re.findall(r"\b(202[5-9]|203\d)\b", c_lower)}
        is_claim_enacted = ("thông qua" in c_lower) and not any(m in c_lower for m in LEGAL_PROPOSED_MARKERS)

        matches: List[MatchResult] = []
        for ev in evidence:
            label = "NEUTRAL"
            score = 0.35
            pub_iso = _fmt_pub_date(ev.published_at)

            # Kiểm tra nguồn bị người dùng chặn (Tier 0)
            if (ev.tier == 0) or is_domain_blocked("law", ev.domain_name):
                self.last_blocked_by_user_count += 1
                self.last_candidates.append({
                    "text": ev.text,
                    "url": ev.source_url,
                    "domain": ev.domain_name,
                    "tier": 0,
                    "nli_label": label,
                    "match_percent": 0.0,
                    "passed_threshold": False,
                    "origin": "law_search",
                    "published_at": pub_iso,
                    "legal_contradiction": None,
                    "legal_mismatch": False,
                    "blocked_by_user": True,
                })
                continue

            # Lọc bỏ menu điều hướng / sidebar rác của cổng thông tin
            if is_news_boilerplate(ev.text):
                continue

            # Kiểm tra lệch ngữ cảnh pháp lý (sai Tên Luật, sai phân ngành y sinh, sai hành vi hoặc chủ thể)
            mismatch = is_legal_mismatch(ev.text, claim)
            if mismatch:
                self.last_candidates.append({
                    "text": ev.text,
                    "url": ev.source_url,
                    "domain": ev.domain_name,
                    "tier": ev.tier,
                    "nli_label": label,
                    "match_percent": 20.0,
                    "passed_threshold": False,
                    "origin": "law_search",
                    "published_at": pub_iso,
                    "legal_contradiction": None,
                    "legal_mismatch": True,
                    "blocked_by_user": False,
                })
                continue

            # Tính độ tương đồng tổng thể & độ tương đồng thuật ngữ chuyên ngành (đã tách từ khóa khung Quốc hội)
            overlap = _content_word_overlap(ev.text, claim)
            sub_overlap = compute_substantive_legal_overlap(ev.text, claim)
            ev_lower = ev.text.lower()
            ev_all_years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", ev_lower)}

            # Kiểm tra bài chỉ bàn về Dự thảo cũ chưa thông qua khi Claim đang kiểm chứng Luật ĐÃ THÔNG QUA
            is_ev_draft_only = (
                is_claim_enacted
                and any(m in ev_lower for m in LEGAL_PROPOSED_MARKERS)
                and ("thông qua" not in ev_lower)
            )

            # Kiểm tra văn bản thuộc ấn bản luật cũ (vd Luật 2006 / 2016) không chứa bất kỳ mốc năm mới nào của đạo luật sửa đổi
            is_outdated_statute_edition = (
                bool(claim_modern_years)
                and is_claim_enacted
                and bool(ev_all_years)
                and ev_all_years.isdisjoint(claim_modern_years)
                and max(ev_all_years) < min(claim_modern_years)
            )

            # Lớp đối soát quy phạm, mức phạt, bố cục chương/điều & ngày hiệu lực
            legal_contra = claims_legal_contradiction(ev.text, claim)
            if legal_contra is True and not is_outdated_statute_edition:
                label = "CONTRADICTION"
                score = round(min(0.97, 0.88 + 0.09 * sub_overlap), 3)
            elif legal_contra is False and not is_outdated_statute_edition:
                label = "ENTAILMENT"
                score = round(min(0.97, 0.88 + 0.09 * sub_overlap), 3)
            elif (
                overlap >= 0.45
                and sub_overlap >= 0.45
                and not has_unsubstantiated_legal_numbers(ev.text, claim)
                and not is_ev_draft_only
                and not is_outdated_statute_edition
            ):
                label = "ENTAILMENT"
                score = round(min(0.94, 0.68 + 0.26 * sub_overlap), 3)
            else:
                label = "NEUTRAL"
                score = round(min(0.58, 0.25 + 0.33 * sub_overlap), 3)

            passed = (label in ("ENTAILMENT", "CONTRADICTION")) and (score >= self.relevance_threshold)

            # Lưu candidate để hiển thị minh bạch (NEUTRAL không bao giờ được gắn passed_threshold=True)
            self.last_candidates.append({
                "text": ev.text,
                "url": ev.source_url,
                "domain": ev.domain_name,
                "tier": ev.tier,
                "nli_label": label,
                "match_percent": round(score * 100, 1),
                "passed_threshold": passed,
                "origin": "law_search",
                "published_at": pub_iso,
                "legal_contradiction": legal_contra,
                "legal_mismatch": False,
                "is_draft_only": is_ev_draft_only,
            })

            if not passed:
                continue

            matches.append(MatchResult(
                evidence=ev,
                nli_label=label,
                nli_score=score,
                relevance_score=score,
                legal_contradiction=legal_contra,
            ))
        return matches

    def decide(self, claim: str, matches: List[MatchResult], now: Optional[datetime] = None) -> VerificationResult:
        """Thuật toán đồng thuận tính điểm có trọng số pháp luật dựa trên MAFC log-score (Dong & Ito, 2026)."""
        from nlp_engine.legal_contrast import check_legal_supersession, summarize_legal_correction
        from configs.news_sources import canonical_editorial_domain
        from nlp_engine.pairwise_evidence import analyze_evidence_pairs

        support = [m for m in matches if m.nli_label == "ENTAILMENT"]
        refute = [m for m in matches if m.nli_label == "CONTRADICTION"]

        # Nguyên tắc Thứ bậc hiệu lực pháp lý (Lex Superior - Luật Ban hành VBQPPL):
        # Văn bản QPPL gốc (Tier 1) có thẩm quyền tối cao, trực tiếp phán quyết nếu đã đối soát quy phạm.
        proven_tier1_support = [m for m in support if m.evidence.tier == 1 and m.legal_contradiction is False]
        proven_tier1_refute = [m for m in refute if m.evidence.tier == 1 and m.legal_contradiction is True]

        def _law_weight(m: MatchResult) -> float:
            base_w = LAW_TIER_WEIGHTS.get(m.evidence.tier, 0.2)
            try:
                from configs.news_sources import continuous_weight_info
                cw = continuous_weight_info(m.evidence.domain_name or "")
                if cw.get("online_delta_n", 0) > 0 and not cw.get("user_overridden", False):
                    n_on = cw["online_delta_n"]
                    c_on = cw["online_delta_correct"]
                    k_sh = 10.0
                    base_w = round((k_sh * base_w + n_on * (c_on / n_on)) / (k_sh + n_on), 4)
            except Exception:
                pass
            return base_w

        # Phân tích Đồ thị Cặp Bằng chứng & Lan truyền Niềm tin KGAT (Hướng 2 — Liu et al., ACL 2020)
        pairwise_summary = analyze_evidence_pairs(matches, weight_fn=_law_weight)
        pairwise_note = pairwise_summary.format_explanation_note()

        def _calc_score(group: List[MatchResult], use_propagated: bool = True) -> float:
            """Công thức MAFC bảo toàn tính đơn điệu kết hợp trọng số lan truyền đồ thị KGAT (Hướng 2)."""
            if not group:
                return 0.0
            if use_propagated:
                weights = sorted(
                    (getattr(m, "kgat_propagated_weight", _law_weight(m)) for m in group),
                    reverse=True,
                )
            else:
                weights = sorted((_law_weight(m) for m in group), reverse=True)
            best = 0.0
            running_sum = 0.0
            for idx, w in enumerate(weights, start=1):
                running_sum += w
                score_k = math.log2(idx + 1) * (running_sum / idx)
                if score_k > best:
                    best = score_k
            return best

        base_CS = _calc_score(support, use_propagated=False)
        base_IS = _calc_score(refute, use_propagated=False)
        CS = _calc_score(support, use_propagated=True)
        IS = _calc_score(refute, use_propagated=True)

        pw_dict = pairwise_summary.to_dict()
        pw_dict["base_CS"] = round(base_CS, 4)
        pw_dict["propagated_CS"] = round(CS, 4)
        pw_dict["base_IS"] = round(base_IS, 4)
        pw_dict["propagated_IS"] = round(IS, 4)
        self.last_pairwise_summary = pw_dict

        supersession_note = check_legal_supersession(claim)
        correction_note = summarize_legal_correction(claim, [m.evidence.text for m in refute])

        if len(proven_tier1_support) > len(proven_tier1_refute):
            verdict = "CONFIRMED_TRUE"
            confidence = 100.0
            explanation = (
                f"[Case Study: Law Verifier] Văn bản QPPL gốc (Tier 1) xác nhận đúng quy phạm và chế tài. "
                f"Đã đối soát {len(matches)} nguồn pháp luật ({len(proven_tier1_support)} nguồn Tier 1 đối chứng). "
                f"CS={CS:.2f}, IS={IS:.2f}."
            )
            if pairwise_note:
                explanation += f" {pairwise_note}"
            if supersession_note:
                explanation += f" {supersession_note}"
            return VerificationResult(
                verdict=verdict,
                confidence_percent=confidence,
                matches_used=proven_tier1_support,
                explanation=explanation,
                domain="law"
            )
        elif len(proven_tier1_refute) > len(proven_tier1_support):
            verdict = "CONFIRMED_FALSE"
            confidence = 100.0
            explanation = (
                f"[Case Study: Law Verifier] Phát hiện Hallucination! Văn bản QPPL gốc (Tier 1) bác bỏ mức phạt/quy phạm bịa đặt. "
                f"Đã đối soát {len(matches)} nguồn pháp luật ({len(proven_tier1_refute)} nguồn Tier 1 đối chứng). "
                f"CS={CS:.2f}, IS={IS:.2f}."
            )
            if pairwise_note:
                explanation += f" {pairwise_note}"
            if correction_note:
                explanation += f" {correction_note}"
            if supersession_note:
                explanation += f" {supersession_note}"
            return VerificationResult(
                verdict=verdict,
                confidence_percent=confidence,
                matches_used=proven_tier1_refute,
                explanation=explanation,
                domain="law"
            )

        distinct_support_domains = {
            canonical_editorial_domain(m.evidence.domain_name)
            for m in support if m.evidence.domain_name
        }
        distinct_refute_domains = {
            canonical_editorial_domain(m.evidence.domain_name)
            for m in refute if m.evidence.domain_name
        }

        has_tier1_support = any(m.evidence.tier == 1 for m in support)
        has_tier1_refute = any(m.evidence.tier == 1 for m in refute)

        # Trong luật pháp, 1 nguồn Tier 1 (Cổng thông tin chính phủ/VBPL) có thẩm quyền tối cao
        support_domain_ok = (len(distinct_support_domains) >= self.min_independent_src) or has_tier1_support
        refute_domain_ok = (len(distinct_refute_domains) >= self.min_independent_src) or has_tier1_refute

        eps = 1e-9
        support_threshold_ok = CS >= (1.0 - eps if has_tier1_support else self.consensus_threshold - eps)
        refute_threshold_ok = IS >= (1.0 - eps if has_tier1_refute else self.consensus_threshold - eps)

        if support_domain_ok and support_threshold_ok and IS == 0:
            verdict = "CONFIRMED_TRUE"
        elif refute_domain_ok and refute_threshold_ok and CS == 0:
            verdict = "CONFIRMED_FALSE"
        elif CS > 0 and IS > 0:
            verdict = "CONTESTED"
        else:
            verdict = "INSUFFICIENT_EVIDENCE"

        dominant = CS if CS >= IS else IS
        effective_threshold = 1.0 if (has_tier1_support or has_tier1_refute) else self.consensus_threshold
        confidence = (
            100.0
            * (dominant / (CS + IS + eps))
            * min(1.0, dominant / effective_threshold)
        )

        from nlp_engine.news_contrast import compute_source_ecosystem_entropy
        active_group = support if verdict == "CONFIRMED_TRUE" else (refute if verdict == "CONFIRMED_FALSE" else matches)
        active_dom_count = len({
            canonical_editorial_domain(m.evidence.domain_name)
            for m in active_group if m.evidence.domain_name
        })
        entropy_info = compute_source_ecosystem_entropy([m.evidence.tier for m in active_group], active_dom_count)
        self.last_entropy_info = entropy_info
        if verdict in ("CONFIRMED_TRUE", "CONFIRMED_FALSE") and entropy_info.get("is_cross_tier_verified"):
            confidence = min(99.5, confidence + entropy_info["confidence_bonus"] * 100.0)

        from nlp_engine.conformal_calibrator import evaluate_conformal_prediction
        conformal_info = evaluate_conformal_prediction(
            cs=CS,
            is_score=IS,
            tau=effective_threshold,
            alpha=0.05,
            force_proven_tier1=bool(has_tier1_support or has_tier1_refute),
        )
        self.last_conformal_info = conformal_info

        n_tier1 = sum(1 for m in matches if m.evidence.tier == 1)
        explanation = (
            f"[Case Study: Law Verifier] Đã tra cứu {len(matches)} nguồn pháp luật "
            f"({n_tier1} nguồn cơ quan nhà nước/VBPL). CS={CS:.2f}, IS={IS:.2f}. "
            f"[Conformal Risk Control (ICLR 2024): {conformal_info['theoretical_guarantee']}, C_α={conformal_info['prediction_set']}]."
        )
        if pairwise_note:
            explanation += f" {pairwise_note}"
        if verdict == "CONFIRMED_FALSE" and correction_note:
            explanation += f" {correction_note}"
        if supersession_note:
            explanation += f" {supersession_note}"

        return VerificationResult(
            verdict=verdict,
            confidence_percent=round(confidence, 1),
            matches_used=support if verdict == "CONFIRMED_TRUE" else (refute if verdict == "CONFIRMED_FALSE" else matches),
            explanation=explanation,
            domain="law"
        )
