"""
TSCV — Tiered-Source Consensus Verification (domain "news")
==============================================================
Implement Algorithm 1 trong framework doc (framework-chi-tiet-tin-tuc-va-textbook.md).

Luồng: normalize claim -> cache lookup -> search (Tier1+2, rồi Tier3 dự phòng)
       -> NLI(evidence, claim) cho từng nguồn -> lọc nguồn không liên quan
       -> luật đồng thuận theo tầng -> công thức % chắc chắn.

retrieve_evidence(claim, expand=False): expand=True (dùng bởi /check-more,
2026-09-18) bỏ qua cache, tăng gấp đôi top_k, và thêm 1 biến thể câu hỏi rút
gọn — xem _query_variants()/_live_search() bên dưới.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import hashlib
import json
import re
import sqlite3
import time
from typing import List, Optional
from urllib.parse import urlparse

from nlp_engine.base_verifier import BaseVerifier, Evidence, MatchResult, VerificationResult
from nlp_engine.search_backends import get_search_backend, SearchCandidate


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _claim_hash(claim_norm: str) -> str:
    return hashlib.sha256(claim_norm.encode("utf-8")).hexdigest()


_DEDUP_STRIP_PATH_PREFIXES = ("/print/", "/amp/", "/amp")


def _normalize_url_for_dedup(url: str) -> str:
    """Chuẩn hoá URL trước khi dedup evidence (2026-09-19) — tránh đếm 2 biến
    thể của CÙNG 1 bài (vd bản '/print/...' và bản thường, hoặc '/amp/...')
    thành 2 nguồn khác nhau trong evidence_list. Nếu không chuẩn hoá, MỘT bài
    duy nhất không chỉ xuất hiện 2 lần trong danh sách hiển thị cho người
    dùng (gây cảm giác "toàn 1 báo lặp lại") mà còn làm SAI LỆCH công thức
    MAFC thật: decide() chỉ dedupe theo domain_name cho ĐIỀU KIỆN verdict
    (distinct_support_domains/distinct_refute_domains), còn CS/IS =
    log2(|group|+1) × avg_w lại tính trên SỐ LƯỢNG MATCH (len(group)) —
    2 evidence cùng 1 bài (cùng ENTAILMENT) sẽ đẩy CS lên log2(3) thay vì
    log2(2) đúng ra phải có cho 1 nguồn thật, phóng đại confidence% một cách
    không chính đáng.

    Phạm vi CHỦ ĐÍCH thu hẹp: chỉ gộp các biến thể URL CÙNG 1 domain của CÙNG
    1 bài (khác path cosmetic). KHÔNG xử lý trường hợp 2 domain khác nhau
    cùng đăng lại 1 tin (syndicated/wire content, vd TTXVN phát rồi nhiều báo
    đăng lại) — đó là bài toán near-duplicate khó hơn (cần so khớp nội dung,
    không chỉ URL), vẫn còn trong roadmap (xem Phần 5.3 tài liệu đánh giá cấu
    trúc: "Lọc near-duplicate giữa các evidence... tránh tin đăng lại/
    syndicated bị tính nhiều nguồn")."""
    try:
        parsed = urlparse(url)
        path = parsed.path
        for prefix in _DEDUP_STRIP_PATH_PREFIXES:
            if path.startswith(prefix):
                path = "/" + path[len(prefix):].lstrip("/")
                break
        path = path.rstrip("/").lower()
        return f"{parsed.netloc.lower().replace('www.', '')}{path}"
    except Exception:
        return url


def _query_variants(claim_norm: str) -> List[str]:
    """Sinh thêm 1 biến thể câu hỏi rút gọn (heuristic thuần, KHÔNG cần LLM) —
    dùng khi expand=True (/check-more, xem verify_v2_router.py). Lý do: claim
    càng dài/càng cụ thể thì càng dễ không khớp index của search engine (0 kết
    quả), trong khi phần từ khoá cốt lõi ở đầu câu vẫn khớp được. Future work
    (Phần 5.4 trong đánh giá cấu trúc): thay bằng LLM paraphrase để chất lượng
    tốt hơn thay vì cắt cơ học theo số từ."""
    variants = [claim_norm]
    words = claim_norm.split()
    if len(words) > 8:
        variants.append(" ".join(words[:8]))
    return variants


class NewsVerifier(BaseVerifier):
    domain = "news"

    def __init__(self, db_path: str):
        from configs import news_sources
        from configs.config import (
            NEWS_CONSENSUS_THRESHOLD, NEWS_MIN_INDEPENDENT_SRC,
            NEWS_MATCH_RELEVANCE_THRESHOLD, NEWS_EVIDENCE_CACHE_TTL_HOURS,
            NEWS_TOP_N_TIER12, NEWS_TOP_N_TIER3,
        )
        self.db_path = db_path
        self.news_sources = news_sources
        self.consensus_threshold = NEWS_CONSENSUS_THRESHOLD
        self.min_independent_src = NEWS_MIN_INDEPENDENT_SRC
        self.relevance_threshold = NEWS_MATCH_RELEVANCE_THRESHOLD
        self.cache_ttl_sec = NEWS_EVIDENCE_CACHE_TTL_HOURS * 3600
        self.top_n_tier12 = NEWS_TOP_N_TIER12
        self.top_n_tier3 = NEWS_TOP_N_TIER3
        self._search_backend = None  # lazy — tránh raise lỗi thiếu API key khi chỉ import module
        # Minh bạch hoá: lưu lại TẤT CẢ ứng viên đã đối chiếu NLI (kể cả không đạt ngưỡng liên quan)
        self.last_candidates: list = []
        self._init_cache_table()

    # ------------------------------------------------------------------
    def _init_cache_table(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS evidence_cache (
                claim_hash TEXT PRIMARY KEY,
                claim_text TEXT,
                candidates_json TEXT,
                fetched_at REAL
            )
        ''')
        conn.commit()
        conn.close()

    @property
    def search_backend(self):
        if self._search_backend is None:
            self._search_backend = get_search_backend()
        return self._search_backend

    # ------------------------------------------------------------------
    # Bước 1: retrieve_evidence
    # ------------------------------------------------------------------
    def retrieve_evidence(self, claim: str, expand: bool = False) -> List[Evidence]:
        claim_norm = _normalize(claim)
        h = _claim_hash(claim_norm)

        if expand:
            # /check-more (2026-09-18): trước đây đây là stub — chạy lại verify()
            # với đúng config tĩnh, gần như luôn ra lại kết quả cũ (kể cả từ cache).
            # Giờ mở rộng THẬT: bỏ qua cache (có thể đã cache kết quả rỗng/ít từ
            # lần trước), tăng gấp đôi top_k cả Tier1+2 lẫn Tier3, và thử thêm 1
            # biến thể câu hỏi rút gọn — xem Phần 1 mục 6 / Phần 4 mục 6 trong
            # tài liệu đánh giá cấu trúc.
            candidates = self._live_search(claim_norm, expand=True)
            self._cache_store(h, claim_norm, candidates)  # cập nhật cache bằng kết quả đầy đủ hơn
        else:
            candidates = self._cache_lookup(h)
            if candidates is None:
                candidates = self._live_search(claim_norm)
                self._cache_store(h, claim_norm, candidates)

        evidence_list: List[Evidence] = []
        for cand in candidates:
            tier = self.news_sources.tier_of(cand["domain"])
            evidence_list.append(Evidence(
                text=cand["snippet"],
                source_url=cand["url"],
                tier=tier,
                origin="news_search",
                domain_name=cand["domain"],
            ))
        return evidence_list

    def _cache_lookup(self, claim_hash: str) -> Optional[list]:
        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT candidates_json, fetched_at FROM evidence_cache WHERE claim_hash = ?",
            (claim_hash,)
        ).fetchone()
        conn.close()
        if not row:
            return None
        candidates_json, fetched_at = row
        if (time.time() - fetched_at) > self.cache_ttl_sec:
            return None  # het han -> tim lai
        return json.loads(candidates_json)

    def _cache_store(self, claim_hash: str, claim_text: str, candidates: list):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT OR REPLACE INTO evidence_cache (claim_hash, claim_text, candidates_json, fetched_at) "
            "VALUES (?, ?, ?, ?)",
            (claim_hash, claim_text, json.dumps(candidates, ensure_ascii=False), time.time())
        )
        conn.commit()
        conn.close()

    def _live_search(self, claim_norm: str, expand: bool = False) -> list:
        top_n_12 = self.top_n_tier12 * 2 if expand else self.top_n_tier12
        top_n_3 = self.top_n_tier3 * 2 if expand else self.top_n_tier3
        queries = _query_variants(claim_norm) if expand else [claim_norm]

        results: List[SearchCandidate] = []
        seen_urls: set = set()  # luu URL da CHUAN HOA (xem _normalize_url_for_dedup), khong
                                 # phai URL goc — de gop dung cac bien the /print/, /amp/... cua
                                 # CUNG 1 bai vao lam 1 (2026-09-19)

        def _add(new_results):
            for r in new_results:
                key = _normalize_url_for_dedup(r.url) if r.url else None
                if key and key in seen_urls:
                    continue  # tránh trùng khi nhiều biến thể câu hỏi/domain ra cùng 1 bài
                if key:
                    seen_urls.add(key)
                results.append(r)

        for q in queries:
            _add(self.search_backend.search(
                q, site_filter=self.news_sources.tier1_and_2_domains(), top_n=top_n_12
            ))
            if self.news_sources.TIER_3_DOMAINS:
                _add(self.search_backend.search(
                    q, site_filter=self.news_sources.TIER_3_DOMAINS, top_n=top_n_3
                ))

        return [
            {"url": r.url, "domain": r.domain, "title": r.title, "snippet": r.snippet}
            for r in results
        ]

    # ------------------------------------------------------------------
    # Bước 2: match — NLI(evidence, claim) cho từng nguồn
    # ------------------------------------------------------------------
    def match(self, claim: str, evidence: List[Evidence]) -> List[MatchResult]:
        self.last_candidates = []
        if not evidence:
            return []

        from nlp_engine.detector import HallucinationDetector
        detector = HallucinationDetector()

        pairs = [(ev.text, claim) for ev in evidence]
        batch_results = detector.detect_batch(pairs)

        matches: List[MatchResult] = []
        for ev, res in zip(evidence, batch_results):
            label = res["label"]
            score = res["score"]

            # Lưu lại toàn bộ ứng viên (kể cả dưới ngưỡng liên quan) để hiển thị minh bạch trên UI.
            self.last_candidates.append({
                "text": ev.text,
                "url": ev.source_url,
                "domain": ev.domain_name,
                "tier": ev.tier,
                "nli_label": label,
                "match_percent": round(score * 100, 1),
                "passed_threshold": score >= self.relevance_threshold,
                "origin": "news_search",
            })

            # relevance_score xấp xỉ = xác suất của nhãn mạnh nhất (đã là max trong detect_batch)
            if score < self.relevance_threshold:
                continue  # nguồn không thực sự nói về claim này -> loại
            matches.append(MatchResult(evidence=ev, nli_label=label, nli_score=score, relevance_score=score))
        return matches

    # ------------------------------------------------------------------
    # Bước 3: decide — luật đồng thuận theo tầng (Algorithm 1 + A.3)
    #
    # CẬP NHẬT (2026-09-12): công thức tổng hợp độ tin cậy đổi từ TỔNG TRỌNG SỐ
    # TUYẾN TÍNH (Score = Σ w(tier)) sang MAFC Score (log-diminishing-return),
    # theo:
    #   Dong, Y., & Ito, T. (2026). "Multi-agent systems and credibility-based
    #   advanced scoring mechanism in fact-checking." Scientific Reports.
    #   https://www.nature.com/articles/s41598-026-41862-z
    # Lý do đổi: công thức tuyến tính cũ có thể bị "lách" — vd 10 nguồn Tier 3
    # (w=0.2) cộng dồn = 2.0, đủ vượt NEWS_CONSENSUS_THRESHOLD giống như 2 nguồn
    # Tier 1 thật, dù không nguồn nào đáng tin. Nhân log2(n+1) làm mỗi nguồn
    # thêm vào đóng góp GIẢM DẦN (diminishing return) thay vì cộng thẳng, nên
    # gom nhiều nguồn yếu khó đạt điểm cao như 1-2 nguồn Tier 1 thật.
    #
    # LƯU Ý CHO PHẦN LIMITATIONS CỦA LUẬN VĂN: đây là ADAPTATION, không phải copy
    # y nguyên paper gốc — paper gốc dùng trọng số ngang bằng cho mọi agent
    # (equal weighting), còn ở đây W(a) vẫn lấy theo TIER_WEIGHTS (khác nhau
    # theo tier) để giữ đúng ý tưởng "nguồn chính phủ/thông tấn đáng tin hơn
    # nguồn không rõ danh tính" — cách phân tier đó tham khảo tiêu chí minh
    # bạch/tuân thủ chuẩn biên tập của Journalism Trust Initiative (RSF+AFNOR,
    # CWA 17493 / tiền đề ISO/PAS 24392) chứ không tự đặt tuỳ ý — xem
    # configs/news_sources.py. Công thức log CS/IS bên dưới CẦN được validate
    # lại bằng benchmark (FEVER + bộ claim tự xây) trước khi chốt số liệu cuối
    # cùng cho luận văn — xem claude/co-so-khoa-hoc-trong-so-nguon-tscv.md.
    # ------------------------------------------------------------------
    def decide(self, matches: List[MatchResult]) -> VerificationResult:
        import math
        from configs.news_sources import TIER_WEIGHTS

        support = [m for m in matches if m.nli_label == "ENTAILMENT"]
        refute = [m for m in matches if m.nli_label == "CONTRADICTION"]

        def _mafc_component(group: List[MatchResult]) -> float:
            """CS(c)/IS(c) trong paper Dong & Ito (2026): log2(|group|+1) nhân
            trọng số trung bình của group. Với group có đúng 1 nguồn,
            log2(2)=1 nên công thức trùng với trọng số tier gốc — chỉ khi
            gộp NHIỀU nguồn cùng chiều (ủng hộ hoặc phản bác) thì hiệu ứng
            giảm dần mới xuất hiện."""
            if not group:
                return 0.0
            avg_w = sum(TIER_WEIGHTS.get(m.evidence.tier, 0.2) for m in group) / len(group)
            return math.log2(len(group) + 1) * avg_w

        CS = _mafc_component(support)   # Credibility Score — điểm ủng hộ "đúng"
        IS = _mafc_component(refute)    # Inconsistency Score — điểm ủng hộ "sai"
        VS = CS - IS                     # Veracity Score net (bài toán 2 chiều support/
                                          # refute nên gộp thành hiệu số, khác paper gốc
                                          # multi-label dùng CS+IS riêng theo từng nhãn)

        distinct_support_domains = {m.evidence.domain_name for m in support if m.evidence.domain_name}
        distinct_refute_domains = {m.evidence.domain_name for m in refute if m.evidence.domain_name}

        eps = 1e-9

        if (len(distinct_support_domains) >= self.min_independent_src
                and CS >= self.consensus_threshold - eps
                and IS == 0):
            verdict = "CONFIRMED_TRUE"
        elif (len(distinct_refute_domains) >= self.min_independent_src
                and IS >= self.consensus_threshold - eps
                and CS == 0):
            verdict = "CONFIRMED_FALSE"
        elif CS > 0 and IS > 0:
            verdict = "CONTESTED"
        else:
            verdict = "INSUFFICIENT_EVIDENCE"

        dominant = CS if CS >= IS else IS
        confidence = (
            100.0
            * (dominant / (CS + IS + eps))
            * min(1.0, dominant / self.consensus_threshold)
        )

        n_src = len({m.evidence.domain_name for m in matches if m.evidence.domain_name})
        explanation = (
            f"[MAFC log-score, Dong & Ito 2026] Đã kiểm tra {n_src} nguồn độc lập "
            f"({len(support)} ủng hộ, {len(refute)} phản bác). "
            f"CS={CS:.2f}, IS={IS:.2f}, VS={VS:.2f} (ngưỡng đồng thuận={self.consensus_threshold})."
        )

        return VerificationResult(
            verdict=verdict,
            confidence_percent=round(confidence, 1),
            matches_used=matches,
            explanation=explanation,
        )
