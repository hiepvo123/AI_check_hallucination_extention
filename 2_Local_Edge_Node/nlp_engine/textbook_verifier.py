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

import logging
import sqlite3
from typing import List, Optional

import numpy as np

from nlp_engine.base_verifier import BaseVerifier, Evidence, MatchResult, VerificationResult
from nlp_engine.formula_equivalence import claims_formula_contradiction, extract_equation
from nlp_engine.textbook_kg import claims_kg_contradiction, extract_kg_triple
from nlp_engine.lexicon_contrast import claims_lexical_contradiction

logger = logging.getLogger("textbook_verifier")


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
            if emb_bytes:
                vec = np.frombuffer(emb_bytes, dtype=np.float32)
            else:
                vec = np.asarray(_get_embedding(text), dtype=np.float32)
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

    def __init__(
        self,
        db_path: str,
        claim_decomposer: Optional[object] = None,
        cov_backend: Optional[object] = None,
        cov_secondary_backend: Optional[object] = None,
    ):
        """
        claim_decomposer, cov_backend, cov_secondary_backend (2026-10-04,
        xem "Kiến trúc CGV Đa Lớp"): TẤT CẢ mặc định None — KHÔNG đổi hành
        vi hiện có của 2 lời gọi đã có trong repo (domain_router.py,
        evaluate_domain.py đều gọi TextbookVerifier(db_path), không truyền
        tham số mới) khi không cấu hình gì thêm.

          - claim_decomposer: 1 instance BaseClaimExtractor (xem
            claim_extractor.py) — khi được truyền, verify() sẽ tách claim
            phức hợp thành mệnh đề nguyên tử TRƯỚC khi chạy retrieve/match/
            decide (SAFE, Wei et al. 2024) rồi gộp verdict (xem _decompose/
            _aggregate bên dưới). Dùng RuleBasedClaimExtractor() là an toàn
            100% local; LLMClaimExtractor cần llm_backend riêng (xem
            claim_extractor.py), không liên quan tới cov_backend bên dưới.
          - cov_backend: 1 LLMBackend (xem chain_of_verification.py) — khi
            được truyền, Lớp 4 (Chain-of-Verification) có thể chạy làm dự
            phòng khi Lớp 1/2/3 đều không xác định được gì. CHƯA được test
            với LLM thật trong sandbox này — xem GIỚI HẠN THẬT trong
            chain_of_verification.py trước khi tin tưởng.
          - cov_secondary_backend: model/LLM phụ CHỈ dùng để hạ confidence
            khi bất đồng với cov_backend — KHÔNG BAO GIỜ dùng để nâng
            confidence hay làm bằng chứng (xem lý do McCoy et al. 2019 HANS
            đã trích trong chain_of_verification.py).
        """
        from configs.config import (
            TEXTBOOK_RELEVANCE_THRESHOLD, TEXTBOOK_TOP_K,
            TEXTBOOK_TIER1_MIN_MATCH, TEXTBOOK_TIER2_MIN_MATCH,
            TEXTBOOK_TIER_WEIGHTS, FACT_CONTRADICTION_THRESHOLD,
            TEXTBOOK_USE_FINE_TIER,
            TEXTBOOK_OVERRIDE_CEILING_SYMBOLIC, TEXTBOOK_OVERRIDE_CEILING_KG,
            TEXTBOOK_OVERRIDE_CEILING_LEXICON,
        )
        self.db_path = db_path
        self.claim_decomposer = claim_decomposer
        self.cov_backend = cov_backend
        self.cov_secondary_backend = cov_secondary_backend
        self.store = TextbookPassageStore(db_path)
        self.relevance_threshold = TEXTBOOK_RELEVANCE_THRESHOLD
        self.top_k = TEXTBOOK_TOP_K
        self.tier1_min_match = TEXTBOOK_TIER1_MIN_MATCH
        self.tier2_min_match = TEXTBOOK_TIER2_MIN_MATCH
        self.tier_weights = TEXTBOOK_TIER_WEIGHTS
        self.contradiction_threshold = FACT_CONTRADICTION_THRESHOLD
        # CẬP NHẬT 2026-10-02 (v2) — KHÔNG còn dùng TEXTBOOK_ENTAILMENT_MIN_SCORE
        # nữa (xem CẬP NHẬT trong configs/config.py cạnh hằng số đó, và trong
        # decide() bên dưới): v1 đã được đo lại thật bằng evaluate_domain.py
        # --domain textbook và chứng minh KHÔNG hiệu quả (coverage sụp 96%->30%,
        # recall trên claim sai vẫn 0%) — hằng số vẫn giữ trong config.py để lưu
        # lại lịch sử thử nghiệm, nhưng không import/dùng ở đây nữa. Thay vào đó
        # dùng formula_equivalence.claims_formula_contradiction() làm tín hiệu
        # bổ sung — xem self.symbolic check trong match()/decide().
        # 2026-09-19: bật tier con (1a/1b/2a/2b) cho evidence đến từ tìm kiếm
        # sống — xem configs/textbook_sources.py::TEXTBOOK_TIER_WEIGHTS_FINE
        self.use_fine_tier = TEXTBOOK_USE_FINE_TIER
        self.override_ceiling_symbolic = TEXTBOOK_OVERRIDE_CEILING_SYMBOLIC
        self.override_ceiling_kg = TEXTBOOK_OVERRIDE_CEILING_KG
        self.override_ceiling_lexicon = TEXTBOOK_OVERRIDE_CEILING_LEXICON
        # Minh bạch hoá: lưu lại TẤT CẢ ứng viên đã tra (kể cả không đạt ngưỡng)
        # để API/UI hiển thị "đã đối chiếu với gì, khớp bao nhiêu %" ngay cả khi OUT_OF_SCOPE.
        self.last_candidates: list = []
        try:
            from nlp_engine.computational_verifier import ComputationalProofEngine
            self.computational_engine = ComputationalProofEngine()
        except Exception as _e:
            logger.warning("Không thể khởi tạo ComputationalProofEngine: %s", _e)
            self.computational_engine = None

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
                extra={"textbook_name": c.title, "similarity": sim, "domain": c.domain},
            ))
        return evidence_list

    # ------------------------------------------------------------------
    # Bước 2: match — NLI(passage, claim)
    # ------------------------------------------------------------------
    # Bước 2: match — CGV Symbolic & Knowledge Graph Matching (KHÔNG DÙNG NLI ĐOÁN MÒ)
    # ------------------------------------------------------------------
    def match(self, claim: str, evidence: List[Evidence]) -> List[MatchResult]:
        if not evidence:
            return []

        from nlp_engine.formula_equivalence import claims_formula_contradiction
        from nlp_engine.textbook_kg import claims_kg_contradiction
        from nlp_engine.lexicon_contrast import claims_lexical_contradiction, _tokenize

        claim_tokens = {t for t in _tokenize(claim) if len(t) > 2}

        matches: List[MatchResult] = []
        for ev in evidence:
            ev_tokens = {t for t in _tokenize(ev.text) if len(t) > 2}
            tok_overlap = (len(claim_tokens & ev_tokens) / max(len(claim_tokens), 1)) if claim_tokens else 0.0
            sim = ev.extra.get("similarity", tok_overlap)
            # Lớp 1: Đại số hình thức SymPy
            symbolic = claims_formula_contradiction(ev.text, claim)
            # Lớp 2: Đồ thị tri thức SGK (Knowledge Graph Triples)
            kg = claims_kg_contradiction(ev.text, claim)
            # Lớp 3: Tương phản từ vựng sư phạm (Lexicon Contrast)
            lexicon = claims_lexical_contradiction(ev.text, claim)

            # Xác định nhãn tất định bằng 3 lớp logic hình thức
            if symbolic is True or kg is True or lexicon is True:
                label = "CONTRADICTION"
                score = 0.95
            elif symbolic is False or kg is False or lexicon is False:
                label = "ENTAILMENT"
                score = 0.95
            elif (sim >= 0.65 or tok_overlap >= 0.45) and tok_overlap >= 0.35:
                # Trùng khớp ngữ nghĩa khái niệm SGK cao và không vi phạm công thức/định nghĩa
                label = "ENTAILMENT"
                score = 0.85
            else:
                label = "NEUTRAL"
                score = 0.50

            matches.append(MatchResult(
                evidence=ev,
                nli_label=label,
                nli_score=score,
                relevance_score=sim,
                symbolic_contradiction=symbolic,
                kg_contradiction=kg,
                lexicon_contradiction=lexicon,
            ))
        return matches

    # ------------------------------------------------------------------
    # Trọng số dùng để tính confidence — dùng tier con (1a/1b/2a/2b) khi bật
    # TEXTBOOK_USE_FINE_TIER và evidence đến từ tìm kiếm sống (có domain thật
    # trong extra["domain"]); mặc định (hoặc evidence từ kho tĩnh) dùng
    # tier_weights thô (int) như cũ để không đổi hành vi đã có.
    # ------------------------------------------------------------------
    def _confidence_weight(self, evidence: "Evidence") -> float:
        if (
            self.use_fine_tier
            and evidence.origin == "textbook_search_live"
            and evidence.extra.get("domain")
        ):
            from configs import textbook_sources
            fine = textbook_sources.fine_tier_of(evidence.extra["domain"])
            return textbook_sources.TEXTBOOK_TIER_WEIGHTS_FINE.get(fine, 0.3)
        return self.tier_weights.get(evidence.tier, 0.3)

    # ------------------------------------------------------------------
    # Bước 3: decide — B.5 trong framework doc
    #
    # CẬP NHẬT 2026-09-26 (interface BaseVerifier.decide thêm tham số claim,
    # xem base_verifier.py): CGV không có trục biến động như TSCV (kiến thức
    # SGK là kiến thức tĩnh theo thiết kế), nên claim KHÔNG được dùng ở đây —
    # chỉ nhận để đúng chữ ký chung của BaseVerifier.
    # ------------------------------------------------------------------
    def decide(self, claim: str, matches: List[MatchResult]) -> VerificationResult:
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

        # CẬP NHẬT 2026-10-02 (v1, ĐÃ GỠ — xem v2 bên dưới): thử thêm ngưỡng tin
        # cậy tối thiểu cho nhãn ENTAILMENT (= FACT_CONTRADICTION_THRESHOLD),
        # vì phát hiện qua chạy thật evaluate_domain.py --domain textbook rằng
        # 20/20 claim SAI (đổi 1 dấu/1 từ, vd "tổng"->"hiệu") vẫn bị chấm
        # CONFIRMED_TRUE với độ tin cậy 82-99.6%. ĐÃ ĐO LẠI THẬT bằng đúng bộ 50
        # claim này sau khi thêm ngưỡng: coverage sụp 96%->30% (34/50 claim rơi
        # vào INSUFFICIENT_EVIDENCE) nhưng recall trên claim SAI vẫn y nguyên 0%
        # (confusion matrix [[5,0],[10,0]]) — CHỨNG MINH đây không phải vấn đề
        # hiệu chỉnh ngưỡng: NLI tổng quát có thể sai với độ tin cậy CAO (≥85%)
        # trên cặp câu gần giống hệt nhau, nên nâng ngưỡng chỉ lọc bớt MỌI
        # trường hợp (cả đúng lẫn sai) chứ không phân biệt được gì — khớp đúng
        # hiện tượng đã biết trong literature: Glockner, Shwartz & Goldberg,
        # "Breaking NLI Systems with Sentences that Require Simple Lexical
        # Inferences", ACL 2018 (https://aclanthology.org/P18-2103/); Naik et
        # al., "Stress Test Evaluation for Natural Language Inference", COLING
        # 2018 (https://aclanthology.org/C18-1198/). Do đó v2: GỠ ngưỡng này
        # (quay lại luật cũ — bất kỳ nhãn ENTAILMENT nào cũng đủ, không đòi điểm
        # tối thiểu; hằng số TEXTBOOK_ENTAILMENT_MIN_SCORE vẫn giữ trong
        # configs/config.py để lưu lại lịch sử thử nghiệm, không xoá).
        #
        # Thay vào đó: thêm 1 tín hiệu TRỰC GIAO với NLI — kiểm tra tương đương
        # ký hiệu (SymPy/CAS) cho claim có phương trình tường minh, tính sẵn ở
        # match() và lưu trong MatchResult.symbolic_contradiction (xem
        # formula_equivalence.py). Đây là CHỨNG MINH đại số (quan hệ đúng/sai
        # xác định), không phải xác suất NLI có thể nhầm — nên dùng làm override
        # ƯU TIÊN CAO NHẤT, trước cả nhánh ENTAILMENT. Cách tiếp cận kết hợp
        # kiểm chứng ký hiệu + ngữ nghĩa cho nội dung Toán này cùng tinh thần với
        # Xia et al., "Autoformalize Mathematical Statements by Symbolic
        # Equivalence and Semantic Consistency", NeurIPS 2024
        # (https://arxiv.org/abs/2410.20936).
        #
        # GIỚI HẠN THẬT (xem thêm formula_equivalence.py, mục "GIỚI HẠN THẬT"):
        # chỉ bắt được claim có dấu "=" tường minh (đo thật: 12/40 claim trong
        # textbook_eval.json, 8/8 claim sai trong số đó bị bắt đúng, 0 false
        # positive trên cả 40 claim) — claim dạng văn xuôi đổi từ trái nghĩa (vd
        # "cộng"->"nhân", "đồng biến"->"nghịch biến", tb_012/024/028/040) KHÔNG
        # được xử lý ở đây, vẫn là vấn đề mở theo đúng literature đã trích — CẦN
        # chạy lại evaluate_domain.py --domain textbook để đo accuracy/recall
        # thật sau thay đổi này, không chỉ đọc code là đủ.
        symbolic_contra = [
            m for m in matches
            if m.evidence.tier in (1, 2) and m.symbolic_contradiction is True
        ]
        # CẬP NHẬT 2026-10-04 (Lớp 2 — xem textbook_kg.py): claim phân loại/ký
        # hiệu đổi giá trị (đồ thị đường thẳng<->parabol, ký hiệu R<->Q...) —
        # CHỨNG MINH bằng đối chiếu triple, không phải xác suất NLI, nên cùng
        # mức ưu tiên với Lớp 1 (symbolic), chỉ dưới 1 bậc vì Lớp 1 có SymPy
        # chứng minh đại số chặt hơn còn đây chỉ so chuỗi đã chuẩn hoá.
        kg_contra = [
            m for m in matches
            if m.evidence.tier in (1, 2) and m.kg_contradiction is True
        ]
        # CẬP NHẬT 2026-10-04 (Lớp 3 — xem lexicon_contrast.py): claim đổi 1
        # từ trái nghĩa đã biết hoặc thiếu cụm hệ số đã biết — tín hiệu từ
        # điển tay, kém chắc chắn hơn Lớp 1/2 (phụ thuộc từ điển đã curate đủ
        # chưa) nên xếp ưu tiên thứ 3, trước cả nhánh CONTRADICTION của NLI.
        lexicon_contra = [
            m for m in matches
            if m.evidence.tier in (1, 2) and m.lexicon_contradiction is True
        ]
        tier1_entail = [m for m in matches if m.evidence.tier == 1 and m.nli_label == "ENTAILMENT"]
        tier2_entail = [m for m in matches if m.evidence.tier == 2 and m.nli_label == "ENTAILMENT"]
        strong_contra = [
            m for m in matches
            if m.evidence.tier in (1, 2) and m.nli_label == "CONTRADICTION"
            and m.nli_score >= self.contradiction_threshold
        ]

        top_tier1_entail = max(tier1_entail, key=lambda m: m.relevance_score) if tier1_entail else None

        # Nếu đã có ít nhất 1 nguồn Tier 1/2 xác nhận công thức TƯƠNG ĐƯƠNG ĐẠI SỐ
        # (symbolic_contradiction is False) và NLI ENTAILMENT với độ khớp cao,
        # và không có mâu thuẫn hình học/từ vựng, thì công thức đó là ĐÚNG.
        has_symbolic_confirmation = any(
            m.evidence.tier in (1, 2)
            and m.symbolic_contradiction is False
            and m.nli_label == "ENTAILMENT"
            and m.relevance_score >= 0.70
            and m.lexicon_contradiction is not True
            for m in matches
        )

        def _is_effective_contra(m: MatchResult) -> bool:
            if top_tier1_entail is None:
                return True
            # Nếu nguồn Tier 1 ENTAILMENT khớp rất mạnh (sim >= 0.85) và độ tương đồng
            # của nó CAO HƠN nguồn mâu thuẫn -> khẳng định khớp đúng một định lý chuẩn,
            # các mệnh đề đối lập/lân cận (vd đồng biến vs nghịch biến) không được phép phủ quyết.
            if top_tier1_entail.relevance_score >= 0.85 and top_tier1_entail.relevance_score > m.relevance_score:
                return False
            return m.relevance_score >= (top_tier1_entail.relevance_score - 0.08)

        effective_symbolic_contra = [
            m for m in symbolic_contra
            if not has_symbolic_confirmation
            and _is_effective_contra(m)
        ]
        effective_kg_contra = [
            m for m in kg_contra
            if _is_effective_contra(m)
        ]
        effective_lexicon_contra = [
            m for m in lexicon_contra
            if _is_effective_contra(m)
        ]

        override_layer: Optional[str] = None  # "symbolic" | "kg" | "lexicon" | None
        if effective_symbolic_contra:
            verdict, best, override_layer = "CONFIRMED_FALSE", max(effective_symbolic_contra, key=lambda m: m.relevance_score), "symbolic"
        elif effective_kg_contra:
            verdict, best, override_layer = "CONFIRMED_FALSE", max(effective_kg_contra, key=lambda m: m.relevance_score), "kg"
        elif effective_lexicon_contra:
            verdict, best, override_layer = "CONFIRMED_FALSE", max(effective_lexicon_contra, key=lambda m: m.relevance_score), "lexicon"
        elif len(tier1_entail) >= self.tier1_min_match:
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

        selected_matches = []
        if verdict == "CONFIRMED_TRUE":
            # Khi đã xác nhận đúng theo SGK chuẩn, độ chắc chắn dựa trên NLI score và trọng số Tier 1
            # (không bị kéo tụt xuống bởi cosine similarity tìm kiếm từ khóa RAG)
            w = self._confidence_weight(best.evidence)
            confidence = min(99.0, max(90.0, round(best.nli_score * 100.0, 1))) * w
            selected_matches = [m for m in matches if m.evidence.tier in (1, 2) and m.nli_label == "ENTAILMENT"]
        elif verdict == "CONFIRMED_FALSE":
            w = self._confidence_weight(best.evidence)
            confidence = 100.0 * w * best.relevance_score
            if override_layer is not None:
                ceiling = {
                    "symbolic": self.override_ceiling_symbolic, 
                    "kg": self.override_ceiling_kg, 
                    "lexicon": self.override_ceiling_lexicon
                }[override_layer]
                confidence = min(99.0, max(confidence, ceiling))
            selected_matches = [best]
        else:
            confidence = 0.0
            if self.cov_backend is not None:
                verdict, confidence, best = self._run_chain_of_verification(claim, matches, best)
                selected_matches = [best]

        tb_name = best.evidence.extra.get("textbook_name", "?")
        explanation = (
            f"Nguồn khớp mạnh nhất: '{tb_name}' (tier {best.evidence.tier}), "
            f"similarity={best.relevance_score:.2f}, nhãn NLI={best.nli_label}."
        )
        if override_layer == "symbolic":
            explanation += (
                " [Ghi đè bởi Lớp 1 — kiểm tra tương đương ký hiệu (SymPy): công "
                "thức trong claim KHÔNG tương đương đại số với công thức trong nguồn.]"
            )
            eq_ev = extract_equation(best.evidence.text)
            eq_cl = extract_equation(claim)
            if eq_ev and eq_cl:
                explanation += (
                    f" [Đính chính SGK Toán THPT: Công thức trong câu ('{eq_cl[0]} = {eq_cl[1]}') "
                    f"không tương đương với công thức chuẩn trong {tb_name}: '{eq_ev[0]} = {eq_ev[1]}'.]"
                )
            else:
                explanation += f' [Đính chính SGK Toán THPT: Theo {tb_name}: "{best.evidence.text}"]'
        elif override_layer == "kg":
            explanation += (
                " [Ghi đè bởi Lớp 2 — đối chiếu Knowledge Graph: claim nêu giá trị "
                "phân loại/ký hiệu KHÁC với nguồn cho cùng 1 khái niệm.]"
            )
            from nlp_engine.textbook_kg import extract_kg_triple
            tr_ev = extract_kg_triple(best.evidence.text)
            tr_cl = extract_kg_triple(claim)
            if tr_ev and tr_cl:
                explanation += (
                    f" [Đính chính SGK Toán THPT: Giá trị/ký hiệu nêu trong câu ('{tr_cl[2]}') "
                    f"sai khác với quy chuẩn trong {tb_name}: '{tr_ev[2]}'.]"
                )
            else:
                explanation += f' [Đính chính SGK Toán THPT: Theo {tb_name}: "{best.evidence.text}"]'
        elif override_layer == "lexicon":
            explanation += (
                " [Ghi đè bởi Lớp 3 — tra lexicon đồng/trái nghĩa: claim đổi 1 từ/cụm "
                "từ trái nghĩa đã biết, hoặc thiếu 1 cụm hệ số đã biết, so với nguồn.]"
            )
            explanation += f' [Đính chính SGK Toán THPT: Phát biểu chuẩn theo {tb_name}: "{best.evidence.text}"]'
        elif verdict == "CONFIRMED_FALSE":
            explanation += f' [Đính chính SGK Toán THPT: Phát biểu chuẩn theo {tb_name}: "{best.evidence.text}"]'

        return VerificationResult(
            verdict=verdict,
            confidence_percent=round(confidence, 1),
            matches_used=selected_matches or [best],
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    # Lớp 4 (dự phòng, xác suất) — Chain-of-Verification. CHỈ được gọi từ
    # decide() khi verdict đã rơi xuống INSUFFICIENT_EVIDENCE (Lớp 1/2/3 đều
    # không xác định được) VÀ self.cov_backend đã được cấu hình tường minh.
    # Xem GIỚI HẠN THẬT trong chain_of_verification.py — CHƯA test với LLM
    # thật, chỉ xác nhận đúng cấu trúc gọi/parse.
    # ------------------------------------------------------------------
    def _run_chain_of_verification(self, claim: str, matches: List[MatchResult], fallback_best: MatchResult):
        from nlp_engine.chain_of_verification import chain_of_verification

        best = max(matches, key=lambda m: m.relevance_score)
        try:
            result = chain_of_verification(
                claim_text=claim,
                evidence_text=best.evidence.text,
                backend=self.cov_backend,
                secondary_backend=self.cov_secondary_backend,
            )
        except Exception as exc:
            logger.warning("Lớp 4 (CoVe) lỗi (%s) — giữ INSUFFICIENT_EVIDENCE như không có lớp này.", exc)
            return "INSUFFICIENT_EVIDENCE", 0.0, fallback_best

        if result.verdict == "SUPPORTED":
            return "CONFIRMED_TRUE", result.confidence_percent, best
        if result.verdict == "REFUTED":
            return "CONFIRMED_FALSE", result.confidence_percent, best
        return "INSUFFICIENT_EVIDENCE", 0.0, fallback_best

    # ------------------------------------------------------------------
    # Atomic Claim Decomposition (Hình 1 trong "Kiến trúc CGV Đa Lớp") —
    # chạy TRƯỚC retrieve/match/decide, theo đúng tinh thần SAFE (Wei et al.,
    # "Long-form factuality in large language models", Google DeepMind/
    # Stanford 2024, arxiv 2403.18802): 1 claim phức hợp (nhiều ý nối bằng
    # "và"/","...) được tách thành các mệnh đề nguyên tử ĐỘC LẬP, mỗi mệnh đề
    # chạy lại TOÀN BỘ pipeline 4-lớp hiện có (retrieve -> match -> decide)
    # NHƯ CŨ, rồi gộp lại — KHÔNG thêm logic quyết định mới ở từng mệnh đề,
    # chỉ thêm 1 bước TÁCH trước và 1 bước GỘP sau.
    #
    # Tái dùng claim_extractor.py (BaseClaimExtractor/RuleBasedClaimExtractor/
    # LLMClaimExtractor đã CÓ SẴN trong repo — xem _decompose() bên dưới)
    # thay vì viết lại, vì module đó đã implement đúng pattern này.
    #
    # AN TOÀN/KHÔNG ĐỔI HÀNH VI MẶC ĐỊNH: self.claim_decomposer mặc định None
    # (xem __init__) -> verify() override dưới đây gọi super().verify() ngay
    # dòng đầu, TUYỆT ĐỐI giống BaseVerifier.verify() gốc — cả 50 claim trong
    # benchmark hiện tại (textbook_eval.json) đều là câu đơn, không có "và"/
    # nhiều mệnh đề, nên dù có bật claim_decomposer thì _decompose() cũng chỉ
    # trả về đúng 1 câu -> verify() vẫn fallback về super().verify() không
    # tách/gộp gì thêm. Tính năng này CHƯA được đo trên claim phức hợp thật
    # nào (chưa có trong benchmark) — CẦN thêm claim phức hợp thật vào
    # textbook_eval.json và chạy evaluate_domain.py để đo trước khi báo cáo
    # "đã cải thiện" bất cứ điều gì liên quan tới bước này.
    # ------------------------------------------------------------------
    def _decompose(self, claim: str) -> List[str]:
        """Tách claim thành các mệnh đề nguyên tử factual bằng
        self.claim_decomposer (BaseClaimExtractor.extract_factual_only(), xem
        claim_extractor.py). Luôn trả về ÍT NHẤT [claim] nguyên vẹn khi
        decomposer lỗi hoặc không tách ra được gì — lỗi ở bước tách KHÔNG
        được làm mất khả năng verify claim gốc như trước khi có bước này."""
        try:
            sub_claims = self.claim_decomposer.extract_factual_only(claim)
        except Exception as exc:
            logger.warning(
                "Tách atomic claim lỗi (%s) — giữ nguyên claim gốc, không tách.", exc
            )
            return [claim]
        texts = [c.text.strip() for c in sub_claims if c.text.strip()]
        return texts if texts else [claim]

    def _aggregate(
        self,
        sub_claims: List[str],
        sub_results: List[VerificationResult],
    ) -> VerificationResult:
        """Gộp verdict của các mệnh đề nguyên tử thành 1 verdict cho claim gốc.

        Luật (đúng tinh thần FActScore — mỗi atomic fact chấm độc lập, 1 fact
        sai là đủ để cả đoạn bị coi là có hallucination):
          - CÓ ít nhất 1 mệnh đề CONFIRMED_FALSE -> cả claim gốc CONFIRMED_FALSE
            (lấy confidence của mệnh đề sai có confidence CAO NHẤT, vì đó là
            mệnh đề sai mà hệ thống TIN CHẮC nhất).
          - TẤT CẢ mệnh đề đều CONFIRMED_TRUE -> CONFIRMED_TRUE (lấy confidence
            THẤP NHẤT trong số đó — "mắt xích yếu nhất" quyết định độ tin cậy
            tổng, không lấy trung bình để tránh 1 mệnh đề chắc chắn cao che mất
            1 mệnh đề khác chỉ vừa đủ ngưỡng).
          - TẤT CẢ mệnh đề đều OUT_OF_SCOPE -> OUT_OF_SCOPE.
          - Còn lại (có INSUFFICIENT_EVIDENCE/OUT_OF_SCOPE lẫn vào, không có
            mệnh đề nào CONFIRMED_FALSE) -> INSUFFICIENT_EVIDENCE (chưa đủ căn
            cứ để khẳng định TẤT CẢ đều đúng)."""
        all_matches: List[MatchResult] = []
        for r in sub_results:
            all_matches.extend(r.matches_used)

        detail = "Đã tách claim thành {} mệnh đề nguyên tử:\n".format(len(sub_claims)) + "\n".join(
            f"  [{i + 1}] \"{sc}\" -> {r.verdict} ({r.confidence_percent}%)"
            for i, (sc, r) in enumerate(zip(sub_claims, sub_results))
        )

        false_results = [r for r in sub_results if r.verdict == "CONFIRMED_FALSE"]
        if false_results:
            worst = max(false_results, key=lambda r: r.confidence_percent)
            return VerificationResult(
                verdict="CONFIRMED_FALSE",
                confidence_percent=worst.confidence_percent,
                matches_used=all_matches,
                explanation=(
                    f"{detail}\n-> CONFIRMED_FALSE vì có mệnh đề nguyên tử SAI "
                    f"(atomic claim sai kéo cả claim gốc sai — xem SAFE, Wei et "
                    f"al. 2024)."
                ),
            )

        if all(r.verdict == "CONFIRMED_TRUE" for r in sub_results):
            weakest = min(sub_results, key=lambda r: r.confidence_percent)
            return VerificationResult(
                verdict="CONFIRMED_TRUE",
                confidence_percent=weakest.confidence_percent,
                matches_used=all_matches,
                explanation=(
                    f"{detail}\n-> CONFIRMED_TRUE vì TẤT CẢ mệnh đề nguyên tử đều "
                    f"đúng (confidence lấy mức THẤP NHẤT trong số đó)."
                ),
            )

        if all(r.verdict == "OUT_OF_SCOPE" for r in sub_results):
            return VerificationResult(
                verdict="OUT_OF_SCOPE",
                confidence_percent=0.0,
                matches_used=all_matches,
                explanation=f"{detail}\n-> OUT_OF_SCOPE vì không mệnh đề nào tìm được nguồn liên quan.",
            )

        return VerificationResult(
            verdict="INSUFFICIENT_EVIDENCE",
            confidence_percent=0.0,
            matches_used=all_matches,
            explanation=(
                f"{detail}\n-> INSUFFICIENT_EVIDENCE vì không có mệnh đề SAI nào "
                f"nhưng cũng chưa đủ căn cứ xác nhận TẤT CẢ đều đúng."
            ),
        )

    def verify(self, claim: str, expand: bool = False) -> VerificationResult:
        """Override BaseVerifier.verify():
        1. Ưu tiên Lớp 0: Live Computational Proof Engine (SymPy CAS) nếu claim chứa bài toán giải số học
           cụ thể (tính tích phân, đạo hàm tại điểm, giới hạn, giải phương trình bậc hai).
        2. Nếu không thuộc bài toán giải số học, tiếp tục quy trình Atomic Claim Decomposition
           hoặc tra cứu kho ngữ liệu SGK chuẩn (CGV 4 lớp)."""
        if getattr(self, "computational_engine", None):
            comp_res = self.computational_engine.verify_claim(claim)
            if comp_res is not None:
                ev = Evidence(
                    text=comp_res["proof"],
                    source_url=None,
                    tier=1,
                    origin="sympy_computational_proof",
                    extra={"subject": "Toán", "grade": "12", "type": comp_res["type"]}
                )
                m = MatchResult(
                    evidence=ev,
                    nli_label="ENTAILMENT" if comp_res["verdict"] == "CONFIRMED_TRUE" else "CONTRADICTION",
                    nli_score=0.99,
                    relevance_score=1.0,
                    symbolic_contradiction=(comp_res["verdict"] == "CONFIRMED_FALSE")
                )
                return VerificationResult(
                    verdict=comp_res["verdict"],
                    confidence_percent=comp_res["confidence_percent"],
                    matches_used=[m],
                    explanation=comp_res["explanation"],
                    domain=self.domain,
                    details=comp_res
                )

        if self.claim_decomposer is None:
            return super().verify(claim, expand=expand)

        sub_claims = self._decompose(claim)
        if len(sub_claims) <= 1:
            return super().verify(claim, expand=expand)

        sub_results = [super(TextbookVerifier, self).verify(sc, expand=expand) for sc in sub_claims]
        result = self._aggregate(sub_claims, sub_results)
        result.domain = self.domain
        return result
