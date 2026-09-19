"""
CGV — Curriculum-Grounded Verification (domain "textbook")
=============================================================
Implement Algorithm 2 trong framework doc (framework-chi-tiet-tin-tuc-va-textbook.md).

Nguồn ưu tiên #1: kho ngữ liệu tĩnh (bảng textbook_passages, đã seed trước qua
seed_data/seed_from_textbook.py) — vì đã được thẩm định sẵn nội dung.
Nguồn dự phòng: nếu kho tĩnh KHÔNG có passage nào đủ liên quan, tự động tìm
kiếm SỐNG (giống cơ chế TSCV) nhưng giới hạn trong danh sách nguồn giáo dục
chính thống ở configs/textbook_sources.py (moet.gov.vn, openstax.org...) —
xem TextbookVerifier._live_search_fallback(). Mặc định TEXTBOOK_SEARCH_BACKEND
= "mock" (an toàn, không gọi mạng) cho tới khi cắm GOOGLE_CSE_API_KEY.

Luật đồng thuận: 1 nguồn SGK Bộ GD&ĐT (tier=1) là đủ thẩm quyền, không cần
nhiều nguồn độc lập như tin tức — áp dụng như nhau cho cả kho tĩnh lẫn kết
quả search sống (miễn đã đối chiếu embedding + NLI đạt ngưỡng).
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import sqlite3
from typing import List

import numpy as np

from nlp_engine.base_verifier import BaseVerifier, Evidence, MatchResult, VerificationResult


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class TextbookPassageStore:
    """Quản lý bảng textbook_passages — tách riêng khỏi AtomicFactRetriever
    vì có thêm metadata (subject/grade/textbook_name/publisher/tier) mà
    atomic_facts không có."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def add_passage(self, text: str, subject: str, grade: str, textbook_name: str,
                     publisher: str, tier: int = 1, source_doc: str = "") -> int:
        from nlp_engine.retriever import _get_embedding, _load_embed_model
        _load_embed_model()  # lazy-load: retriever.py chỉ nạp model khi được gọi tường minh
        vec = _get_embedding(text)
        vec_bytes = np.asarray(vec, dtype=np.float32).tobytes()

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO textbook_passages "
            "(text, embedding, subject, grade, textbook_name, publisher, tier, source_doc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (text, vec_bytes, subject, grade, textbook_name, publisher, tier, source_doc)
        )
        passage_id = cur.lastrowid
        conn.commit()
        conn.close()
        return passage_id

    def search(self, query: str, top_k: int = 5, subject_hint: str | None = None):
        from nlp_engine.retriever import _get_embedding, _load_embed_model
        _load_embed_model()
        query_vec = _get_embedding(query)

        conn = sqlite3.connect(self.db_path)
        if subject_hint:
            rows = conn.execute(
                "SELECT passage_id, text, embedding, subject, grade, textbook_name, publisher, tier "
                "FROM textbook_passages WHERE subject = ?", (subject_hint,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT passage_id, text, embedding, subject, grade, textbook_name, publisher, tier "
                "FROM textbook_passages"
            ).fetchall()
        conn.close()

        scored = []
        for pid, text, emb_bytes, subject, grade, textbook_name, publisher, tier in rows:
            vec = np.frombuffer(emb_bytes, dtype=np.float32)
            sim = _cosine_similarity(query_vec, vec)
            scored.append({
                "passage_id": pid, "text": text, "similarity": sim,
                "subject": subject, "grade": grade,
                "textbook_name": textbook_name, "publisher": publisher, "tier": tier,
            })
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        conn = sqlite3.connect(self.db_path)
        n = conn.execute("SELECT COUNT(*) FROM textbook_passages").fetchone()[0]
        conn.close()
        return n


class TextbookVerifier(BaseVerifier):
    domain = "textbook"

    def __init__(self, db_path: str):
        from configs.config import (
            TEXTBOOK_RELEVANCE_THRESHOLD, TEXTBOOK_TOP_K,
            TEXTBOOK_TIER1_MIN_MATCH, TEXTBOOK_TIER2_MIN_MATCH,
            TEXTBOOK_TIER_WEIGHTS, FACT_CONTRADICTION_THRESHOLD,
        )
        self.db_path = db_path
        self.store = TextbookPassageStore(db_path)
        self.relevance_threshold = TEXTBOOK_RELEVANCE_THRESHOLD
        self.top_k = TEXTBOOK_TOP_K
        self.tier1_min_match = TEXTBOOK_TIER1_MIN_MATCH
        self.tier2_min_match = TEXTBOOK_TIER2_MIN_MATCH
        self.tier_weights = TEXTBOOK_TIER_WEIGHTS
        self.contradiction_threshold = FACT_CONTRADICTION_THRESHOLD
        # Minh bạch hoá: lưu lại TẤT CẢ ứng viên đã tra (kể cả không đạt ngưỡng)
        # để API/UI hiển thị "đã đối chiếu với gì, khớp bao nhiêu %" ngay cả khi OUT_OF_SCOPE.
        self.last_candidates: list = []

    # ------------------------------------------------------------------
    # Bước 1: retrieve_evidence
    # ------------------------------------------------------------------
    def retrieve_evidence(self, claim: str, expand: bool = False) -> List[Evidence]:
        # /check-more (2026-09-18): expand=True tra kho tĩnh với top_k gấp đôi
        # VÀ luôn thử thêm tìm kiếm sống dự phòng (không chỉ khi kho tĩnh rỗng
        # như mặc định) rồi gộp kết quả — trước đây đây là stub chạy lại verify()
        # với config tĩnh, gần như không đổi gì so với lần check đầu.
        top_k = self.top_k * 2 if expand else self.top_k
        results = self.store.search(claim, top_k=top_k)

        # Lưu lại toàn bộ ứng viên (kể cả dưới ngưỡng) để hiển thị minh bạch trên UI.
        self.last_candidates = [
            {
                "text": r["text"],
                "textbook_name": r["textbook_name"],
                "subject": r["subject"],
                "grade": r["grade"],
                "tier": r["tier"],
                "similarity_percent": round(r["similarity"] * 100, 1),
                "passed_threshold": r["similarity"] >= self.relevance_threshold,
                "origin": "textbook_corpus",
            }
            for r in results
        ]

        evidence_list: List[Evidence] = []
        for r in results:
            if r["similarity"] < self.relevance_threshold:
                continue  # không đủ liên quan -> loại ngay ở bước retrieve
            evidence_list.append(Evidence(
                text=r["text"],
                source_url=None,   # textbook không có URL online
                tier=r["tier"],
                origin="textbook_corpus",
                extra={
                    "subject": r["subject"], "grade": r["grade"],
                    "textbook_name": r["textbook_name"], "publisher": r["publisher"],
                    "similarity": r["similarity"],
                },
            ))

        # Mặc định: kho tĩnh không có gì đủ liên quan -> thử tìm kiếm sống dự phòng.
        # expand=True: LUÔN thử thêm (kể cả khi kho tĩnh đã có kết quả) để mở rộng
        # phạm vi nguồn thật sự, rồi gộp với kết quả kho tĩnh.
        if not evidence_list:
            evidence_list = self._live_search_fallback(claim)
        elif expand:
            evidence_list = evidence_list + self._live_search_fallback(claim)

        return evidence_list

    # ------------------------------------------------------------------
    # Fallback: tìm kiếm SỐNG trong nguồn giáo dục chính thống khi kho tĩnh
    # không có passage nào đủ liên quan (xem configs/textbook_sources.py)
    # ------------------------------------------------------------------
    def _live_search_fallback(self, claim: str) -> List[Evidence]:
        from configs import textbook_sources
        from configs.config import TEXTBOOK_LIVE_TOP_N
        from nlp_engine.search_backends import get_textbook_search_backend
        from nlp_engine.retriever import _get_embedding, _load_embed_model

        backend = get_textbook_search_backend()
        candidates = backend.search(
            claim, site_filter=textbook_sources.tier1_and_2_domains(), top_n=TEXTBOOK_LIVE_TOP_N
        )
        if not candidates:
            return []  # MockSearchBackend (chưa cắm API key) hoặc search thật không ra gì

        _load_embed_model()
        claim_vec = _get_embedding(claim)

        evidence_list: List[Evidence] = []
        for c in candidates:
            snippet = c.snippet or c.title
            if not snippet:
                continue
            sim = _cosine_similarity(claim_vec, _get_embedding(snippet))
            tier = textbook_sources.tier_of(c.domain)

            # Ghi lại để hiển thị minh bạch trên UI (kể cả không đạt ngưỡng)
            self.last_candidates.append({
                "text": snippet,
                "textbook_name": f"{c.title} ({c.domain})",
                "url": c.url,
                "tier": tier,
                "similarity_percent": round(sim * 100, 1),
                "passed_threshold": sim >= self.relevance_threshold,
                "origin": "textbook_search_live",
            })

            if sim < self.relevance_threshold:
                continue
            evidence_list.append(Evidence(
                text=snippet,
                source_url=c.url,
                tier=tier,
                origin="textbook_search_live",
                extra={"textbook_name": c.title, "similarity": sim},
            ))
        return evidence_list

    # ------------------------------------------------------------------
    # Bước 2: match — NLI(passage, claim)
    # ------------------------------------------------------------------
    def match(self, claim: str, evidence: List[Evidence]) -> List[MatchResult]:
        if not evidence:
            return []

        from nlp_engine.detector import HallucinationDetector
        detector = HallucinationDetector()

        pairs = [(ev.text, claim) for ev in evidence]
        batch_results = detector.detect_batch(pairs)

        matches: List[MatchResult] = []
        for ev, res in zip(evidence, batch_results):
            matches.append(MatchResult(
                evidence=ev,
                nli_label=res["label"],
                nli_score=res["score"],
                relevance_score=ev.extra.get("similarity", 0.0),
            ))
        return matches

    # ------------------------------------------------------------------
    # Bước 3: decide — B.5 trong framework doc
    # ------------------------------------------------------------------
    def decide(self, matches: List[MatchResult]) -> VerificationResult:
        if not matches:
            return VerificationResult(
                verdict="OUT_OF_SCOPE",
                confidence_percent=0.0,
                matches_used=[],
                explanation=(
                    "Không tìm thấy nội dung liên quan trong kho SGK hiện có — "
                    "có thể ngoài phạm vi môn/lớp đã số hoá, không phải claim sai."
                ),
            )

        tier1_entail = [m for m in matches if m.evidence.tier == 1 and m.nli_label == "ENTAILMENT"]
        tier2_entail = [m for m in matches if m.evidence.tier == 2 and m.nli_label == "ENTAILMENT"]
        strong_contra = [
            m for m in matches
            if m.evidence.tier in (1, 2) and m.nli_label == "CONTRADICTION"
            and m.nli_score >= self.contradiction_threshold
        ]

        if len(tier1_entail) >= self.tier1_min_match:
            verdict = "CONFIRMED_TRUE"
            best = max(tier1_entail, key=lambda m: m.relevance_score)
        elif len(tier2_entail) >= self.tier2_min_match:
            verdict = "CONFIRMED_TRUE"
            best = max(tier2_entail, key=lambda m: m.relevance_score)
        elif strong_contra:
            verdict = "CONFIRMED_FALSE"
            best = max(strong_contra, key=lambda m: m.relevance_score)
        else:
            verdict = "INSUFFICIENT_EVIDENCE"
            best = max(matches, key=lambda m: m.relevance_score)

        if verdict in ("CONFIRMED_TRUE", "CONFIRMED_FALSE"):
            w = self.tier_weights.get(best.evidence.tier, 0.3)
            confidence = 100.0 * w * best.relevance_score
        else:
            confidence = 0.0

        tb_name = best.evidence.extra.get("textbook_name", "?")
        explanation = (
            f"Nguồn khớp mạnh nhất: '{tb_name}' (tier {best.evidence.tier}), "
            f"similarity={best.relevance_score:.2f}, nhãn NLI={best.nli_label}."
        )

        return VerificationResult(
            verdict=verdict,
            confidence_percent=round(confidence, 1),
            matches_used=matches,
            explanation=explanation,
        )
