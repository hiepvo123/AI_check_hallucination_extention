"""
Base Verifier Interface
========================
Interface chung cho các Verifier theo domain (News / Textbook / ...).
Mỗi domain implement thuật toán và ngưỡng riêng (xem framework doc:
TSCV cho tin tức, CGV cho kiến thức textbook) — module này KHÔNG chứa
logic quyết định, chỉ định nghĩa hợp đồng chung để domain_router.py
có thể gọi verifier.verify(claim) mà không cần biết chi tiết bên trong.

CẬP NHẬT (2026-09-26, trục Temporal Validity — mục 10 trong
ke-hoach-ky-thuat-extension-kiem-chung.md): thêm 2 thay đổi để NewsVerifier
có thể phân biệt "nguồn cũ đã bị thay thế (superseded)" với "nguồn thực sự
mâu thuẫn", đúng cơ chế đã thiết kế trong temporal_validity_prototype.py
(dựa trên Allein et al., EACL 2023; Kasai et al. "RealTime QA", NeurIPS
2023; Strong & Vlachos "TSVer", EMNLP 2025):
  1. Evidence có thêm trường published_at (Optional[datetime]) — None khi
     không trích được ngày đăng (KHÔNG suy đoán ngày khi không chắc).
  2. decide() nhận thêm tham số claim (trước đây chỉ nhận matches) — cần
     biết nội dung claim để phân loại "ổn định" hay "biến động"
     (nlp_engine/temporal_validity.py::classify_volatility()) TRƯỚC khi
     quyết định luật đồng thuận nào áp dụng. TextbookVerifier không dùng
     tham số này (CGV không có trục biến động như TSCV) nhưng vẫn phải nhận
     đủ tham số để giữ đúng 1 interface chung cho cả 2 domain.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class Evidence:
    """Một bằng chứng (nguồn) đã thu thập được cho 1 claim."""
    text: str
    source_url: Optional[str]   # None với textbook nếu không có link online
    tier: int                    # 1 = cao nhất (chính phủ / SGK Bộ GD&ĐT)
    origin: str                  # "news_search" | "textbook_corpus" | "fever" | ...
    domain_name: Optional[str] = None      # domain của nguồn, vd "vnexpress.net"
    extra: dict = field(default_factory=dict)  # subject/grade/textbook_name... (dùng cho CGV)
    # CẬP NHẬT 2026-09-26 (Temporal Validity): ngày đăng bài, nếu trích được.
    # None nghĩa là KHÔNG trích được ngày (không phải "không có ngày") — xem
    # news_verifier.py::_extract_published_at() để biết các cách trích (ưu
    # tiên field ngày do chính search backend trả về, sau đó mới thử heuristic
    # URL/title). Evidence có published_at=None được GIỮ NGUYÊN trong mọi
    # bước lọc theo thời gian (không đủ căn cứ để coi là cũ) — chỉ ẢNH HƯỞNG
    # tới claim được xếp loại "biến động" (volatile), không đổi gì hành vi
    # với claim "ổn định" (stable, đa số các trường hợp hiện tại).
    published_at: Optional[datetime] = None


@dataclass
class MatchResult:
    """Kết quả NLI giữa 1 evidence và claim."""
    evidence: Evidence
    nli_label: str        # "CONTRADICTION" | "ENTAILMENT" | "NEUTRAL"
    nli_score: float      # xác suất của nhãn đó, [0, 1]
    relevance_score: float = 0.0  # cosine similarity hoặc max NLI prob — dùng để lọc nguồn không liên quan
    # CẬP NHẬT 2026-10-02 (CGV, xem textbook_verifier.py + formula_equivalence.py):
    # tín hiệu BỔ SUNG, trực giao với NLI — kết quả kiểm tra tương đương ký hiệu
    # (SymPy/CAS) giữa evidence.text và claim, CHỈ áp dụng khi cả 2 vế đều trích
    # được 1 phương trình tường minh (có dấu "="). None nghĩa là KHÔNG xác định
    # được (claim dạng văn xuôi không có "=", hoặc SymPy parse thất bại) — KHÔNG
    # được coi là "tương đương" hay "không tương đương", phải bỏ qua và để NLI
    # quyết định như cũ. True = đã CHỨNG MINH được 2 vế KHÔNG tương đương (mâu
    # thuẫn đại số chắc chắn, không phải xác suất) — dùng làm override ưu tiên
    # cao nhất trong TextbookVerifier.decide(). False = đã chứng minh tương
    # đương — không override gì (NLI vẫn quyết định verdict như bình thường).
    # Mặc định None (NewsVerifier không dùng trường này, không ảnh hưởng TSCV).
    symbolic_contradiction: Optional[bool] = None
    # CẬP NHẬT 2026-10-04 (Lớp 2 — xem textbook_kg.py): kết quả đối chiếu
    # triple (concept, relation, value) giữa evidence và claim — CHỈ áp dụng
    # khi cả 2 bên đều khớp 1 trong 3 relation trigger đã biết (ký hiệu, đồ
    # thị, hằng số). None = không trích được/không cùng concept — nhường cho
    # NLI/lớp khác. True = cùng concept+relation nhưng value khác -> mâu
    # thuẫn đã chứng minh (không phải xác suất). False = value giống nhau.
    kg_contradiction: Optional[bool] = None
    # CẬP NHẬT 2026-10-04 (Lớp 3 — xem lexicon_contrast.py): kết quả tra từ
    # khác biệt giữa evidence và claim trong từ điển đồng/trái nghĩa tiếng
    # Việt đặc thù Toán cấp 3 (vd "tổng"/"hiệu", "đồng biến"/"nghịch biến"),
    # hoặc phát hiện thiếu cụm hệ số đã biết (vd "một phần ba"). None = không
    # tìm thấy cặp từ nào khớp từ điển — nhường cho NLI/lớp khác. True = cặp
    # TRÁI NGHĨA -> mâu thuẫn. False = cặp ĐỒNG NGHĨA -> không có vấn đề.
    lexicon_contradiction: Optional[bool] = None
    # CẬP NHẬT (Case Study Law): Kết quả đối soát quy phạm và mức phạt pháp lý
    # True = mâu thuẫn mức phạt/thời hạn tù; False = khớp chính xác quy phạm.
    legal_contradiction: Optional[bool] = None
    # CẬP NHẬT (Contextual Constraint & CDSI - CLIFF EMNLP 2021 / WWW 2023):
    # Kết quả kiểm tra cắt ghép điều kiện, chỉ số mức độ méo mó CDSI và so sánh song song.
    scope_omission: Optional[dict] = None


@dataclass
class VerificationResult:
    verdict: str                      # xem VALID_VERDICTS bên dưới
    confidence_percent: float
    matches_used: List[MatchResult]
    explanation: str
    domain: str = ""
    details: Optional[dict] = None


VALID_VERDICTS = {
    "CONFIRMED_TRUE",
    "CONFIRMED_FALSE",
    "CONTESTED",              # chỉ dùng ở TSCV (tin tức) — nguồn mâu thuẫn nhau
    "INSUFFICIENT_EVIDENCE",
    "OUT_OF_SCOPE",            # chỉ dùng ở CGV (textbook) — ngoài phạm vi kho đã số hoá
}


class BaseVerifier(ABC):
    """Mọi Verifier theo domain phải implement 3 bước: retrieve -> match -> decide."""

    domain: str = "base"

    @abstractmethod
    def retrieve_evidence(self, claim: str, expand: bool = False) -> List[Evidence]:
        """Bước 1: đi tìm bằng chứng (search API sống, hoặc tra kho tĩnh).

        expand=False (mặc định): hành vi y hệt trước đây — giữ nguyên 100% cho
        /check-text-v2 và /check-claims, không có gì thay đổi.
        expand=True: dùng cho /check-more (2026-09-18, xem verify_v2_router.py) —
        mỗi Verifier tự quyết định "mở rộng" nghĩa là gì (tăng top_k, bỏ cache,
        thêm nguồn dự phòng...), miễn vẫn trả về List[Evidence] như cũ."""
        raise NotImplementedError

    @abstractmethod
    def match(self, claim: str, evidence: List[Evidence]) -> List[MatchResult]:
        """Bước 2: chạy NLI(evidence, claim) cho từng nguồn, lọc nguồn không liên quan."""
        raise NotImplementedError

    @abstractmethod
    def decide(self, claim: str, matches: List[MatchResult]) -> VerificationResult:
        """Bước 3 (Judge): tổng hợp bằng chứng đã có thành 1 verdict + % chắc chắn.
        KHÔNG được tự suy luận thêm ngoài các matches đã truyền vào — đúng tinh thần
        tách rời 'đi tìm bằng chứng' và 'phán quyết cuối' của CiteAudit.

        Tham số claim (thêm 2026-09-26): CHỈ dùng để NewsVerifier phân loại
        "ổn định"/"biến động" (temporal_validity.classify_volatility()) trước
        khi chọn luật đồng thuận — KHÔNG được dùng để tự suy luận nội dung
        ngoài các matches (vẫn giữ đúng nguyên tắc trên). TextbookVerifier
        nhận tham số này nhưng không dùng (CGV không có trục biến động)."""
        raise NotImplementedError

    def verify(self, claim: str, expand: bool = False) -> VerificationResult:
        """Chạy đủ 3 bước. Đây là entrypoint mà domain_router.py sẽ gọi.

        expand=False mặc định — mọi lời gọi verify(claim) đã có trong code
        (/check-text-v2, /check-claims) KHÔNG cần sửa gì, hành vi giữ nguyên
        100%. expand=True chỉ được /check-more truyền vào tường minh."""
        evidence = self.retrieve_evidence(claim, expand=expand)
        matches = self.match(claim, evidence)
        result = self.decide(claim, matches)
        result.domain = self.domain
        # Hướng B (2026-10-14): hiệu chỉnh bằng LoRA/FL — mặc định TẮT, chỉ hạ confidence,
        # xem nlp_engine/fl_calibration.py. Khi tắt trả về đúng `result` cũ.
        from nlp_engine.fl_calibration import apply_calibration
        result = apply_calibration(claim, result)
        assert result.verdict in VALID_VERDICTS, f"Verdict không hợp lệ: {result.verdict}"
        return result
