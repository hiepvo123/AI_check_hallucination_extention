"""
Base Verifier Interface
========================
Interface chung cho các Verifier theo domain (News / Textbook / ...).
Mỗi domain implement thuật toán và ngưỡng riêng (xem framework doc:
TSCV cho tin tức, CGV cho kiến thức textbook) — module này KHÔNG chứa
logic quyết định, chỉ định nghĩa hợp đồng chung để domain_router.py
có thể gọi verifier.verify(claim) mà không cần biết chi tiết bên trong.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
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


@dataclass
class MatchResult:
    """Kết quả NLI giữa 1 evidence và claim."""
    evidence: Evidence
    nli_label: str        # "CONTRADICTION" | "ENTAILMENT" | "NEUTRAL"
    nli_score: float      # xác suất của nhãn đó, [0, 1]
    relevance_score: float = 0.0  # cosine similarity hoặc max NLI prob — dùng để lọc nguồn không liên quan


@dataclass
class VerificationResult:
    verdict: str                      # xem VALID_VERDICTS bên dưới
    confidence_percent: float
    matches_used: List[MatchResult]
    explanation: str
    domain: str = ""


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
    def decide(self, matches: List[MatchResult]) -> VerificationResult:
        """Bước 3 (Judge): tổng hợp bằng chứng đã có thành 1 verdict + % chắc chắn.
        KHÔNG được tự suy luận thêm ngoài các matches đã truyền vào — đúng tinh thần
        tách rời 'đi tìm bằng chứng' và 'phán quyết cuối' của CiteAudit."""
        raise NotImplementedError

    def verify(self, claim: str, expand: bool = False) -> VerificationResult:
        """Chạy đủ 3 bước. Đây là entrypoint mà domain_router.py sẽ gọi.

        expand=False mặc định — mọi lời gọi verify(claim) đã có trong code
        (/check-text-v2, /check-claims) KHÔNG cần sửa gì, hành vi giữ nguyên
        100%. expand=True chỉ được /check-more truyền vào tường minh."""
        evidence = self.retrieve_evidence(claim, expand=expand)
        matches = self.match(claim, evidence)
        result = self.decide(matches)
        result.domain = self.domain
        assert result.verdict in VALID_VERDICTS, f"Verdict không hợp lệ: {result.verdict}"
        return result
