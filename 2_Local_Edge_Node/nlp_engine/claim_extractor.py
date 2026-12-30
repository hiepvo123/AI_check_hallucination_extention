"""
nlp_engine/claim_extractor.py

Bước "trích xuất claim" (Claim Extraction) — chạy TRƯỚC domain_router.classify().
Nhiệm vụ: nhận vào đoạn text người dùng bôi đen, trả về danh sách các atomic
claim độc lập, đã lọc bỏ câu chủ quan, đã resolve (hoặc gắn cờ) tham chiếu đại từ.

Thiết kế: 2 strategy tách biệt rõ ràng, cùng 1 interface (BaseClaimExtractor),
dùng factory get_claim_extractor() để chọn theo config — đúng pattern giống
search_backends.py (MockSearchBackend / GoogleCustomSearchBackend) đã có trong repo.

  - RuleBasedClaimExtractor : v1, 100% local, không gọi model sinh nào.
  - LLMClaimExtractor       : v2, kiểu SAFE (Wei et al., NeurIPS 2024) / FActScore
                              (Min et al.) — dùng 1 LLM để tách + viết lại claim
                              tự đứng + resolve đại từ. Có thể chạy qua Ollama
                              local (không rời máy) hoặc qua API ngoài (rời máy —
                              cần cập nhật Scope/Threat Model nếu dùng).
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

logger = logging.getLogger("claim_extractor")


# ---------------------------------------------------------------------------
# 1. Kiểu dữ liệu dùng chung
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    text: str                      # câu claim, lý tưởng là tự đứng được (không còn đại từ mơ hồ)
    is_factual: bool                # False = đã bị loại vì là ý kiến/câu hỏi/chủ quan
    standalone: bool                 # True = đã tự đứng được; False = vẫn còn phụ thuộc ngữ cảnh câu trước
    source_sentence_idx: int         # vị trí câu gốc trong đoạn văn (để trace lại / debug)
    original_sentence: str           # câu gốc, chưa chỉnh sửa, để đối chiếu khi cần
    extraction_method: str = "rule_based"   # "rule_based" | "llm"
    warnings: List[str] = field(default_factory=list)


class BaseClaimExtractor(ABC):
    """Interface chung — domain_router/verify_v2_router chỉ gọi extract(), không
    cần biết bên trong dùng rule-based hay LLM."""

    @abstractmethod
    def extract(self, text: str) -> List[Claim]:
        ...

    def extract_factual_only(self, text: str) -> List[Claim]:
        """Tiện ích: chỉ trả về các claim factual, bỏ qua câu chủ quan/ý kiến."""
        return [c for c in self.extract(text) if c.is_factual]


# ---------------------------------------------------------------------------
# 2. RuleBasedClaimExtractor (v1 — mặc định, an toàn, 100% local)
# ---------------------------------------------------------------------------

# Danh sách từ/cụm từ báo hiệu câu chủ quan, ý kiến, khuyến nghị (không phải
# factual claim cần kiểm chứng). Danh sách này CẦN được mở rộng dần qua quá
# trình test thật — ghi trong Limitations là một heuristic ban đầu, chưa phải
# một bộ đầy đủ hay học từ dữ liệu.
SUBJECTIVE_MARKERS = [
    "tôi nghĩ", "tôi cho rằng", "theo tôi", "theo quan điểm", "có lẽ",
    "dường như", "có vẻ", "hình như", "nên", "cần phải", "không nên",
    "thật tuyệt", "thật tệ", "rất hay", "rất tốt", "rất tồi", "quá tệ",
    "theo ý kiến", "cá nhân tôi", "tôi tin rằng", "chắc chắn là",
]

# Đại từ/cụm từ đầu câu thường báo hiệu cần tham chiếu về câu trước (không
# tự đứng được). Không có "danh sách đầy đủ" cho tiếng Việt — đây là heuristic
# ban đầu, sẽ bỏ sót nhiều trường hợp, ghi rõ trong Limitations.
LEADING_REFERENCE_MARKERS = [
    "nó", "điều này", "việc này", "ông ấy", "bà ấy", "họ", "đó",
    "cái đó", "người này", "điều đó", "sự việc này",
]

# Vài từ viết tắt tiếng Việt hay gây tách câu sai (dấu "." không phải hết câu)
_ABBREVIATIONS = {"ts.", "ths.", "gs.", "pgs.", "tp.", "q.", "vd.", "v.v.", "tr."}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ])")


def _naive_sentence_split(text: str) -> List[str]:
    """Fallback không cần thư viện ngoài. Ưu tiên dùng underthesea.sent_tokenize
    nếu có cài (chính xác hơn nhiều với tiếng Việt), đây chỉ là phương án dự phòng."""
    text = text.strip()
    if not text:
        return []
    raw_parts = _SENTENCE_SPLIT_RE.split(text)
    sentences: List[str] = []
    buffer = ""
    for part in raw_parts:
        buffer = f"{buffer} {part}".strip() if buffer else part
        tail = buffer.strip().split()[-1].lower() if buffer.strip() else ""
        if tail in _ABBREVIATIONS:
            continue  # câu chưa thực sự kết thúc, gộp tiếp vào buffer
        sentences.append(buffer.strip())
        buffer = ""
    if buffer.strip():
        sentences.append(buffer.strip())
    return [s for s in sentences if s]


def _sentence_split(text: str) -> List[str]:
    """Phân rã văn bản phức hợp thành các câu đơn vị hoặc dòng bảng biểu / danh sách
    (CoVe / SAFE Atomic Decomposition - Dhuliawala et al., ACL 2024 / Wei et al., NeurIPS 2024).
    """
    if not text or not text.strip():
        return []
        
    # Nếu văn bản chứa dấu xuống dòng liệt kê dạng bảng biểu hoặc bullet list (ví dụ bảng giá xăng, gạch đầu dòng)
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) > 1 and any(line.startswith(("-", "•", "*", "|")) or ":" in line for line in lines):
        split_units = []
        for line in lines:
            # Loại bỏ bullet ký tự đầu dòng
            clean_line = re.sub(r"^[-•*|\s]+", "", line).strip()
            # Bỏ viền bảng markdown nếu có
            clean_line = clean_line.strip("|").strip()
            if len(clean_line.split()) >= 2:
                split_units.append(clean_line)
        if len(split_units) > 1:
            return split_units

    try:
        from underthesea import sent_tokenize  # type: ignore
        sentences = sent_tokenize(text)
        if sentences:
            return sentences
    except ImportError:
        logger.info("underthesea chưa được cài — dùng fallback regex sentence splitter.")
    except Exception as exc:
        logger.warning("underthesea.sent_tokenize lỗi (%s) — dùng fallback regex.", exc)
    return _naive_sentence_split(text)


def _is_subjective(sentence: str) -> bool:
    s = sentence.strip().lower()
    if not s:
        return True
    if s.endswith("?"):
        return True  # câu hỏi, không phải claim
    if len(s.split()) < 3:
        return True  # quá ngắn, khả năng là mảnh câu/tiêu đề, không đủ ngữ nghĩa
    return any(marker in s for marker in SUBJECTIVE_MARKERS)


def _has_leading_reference(sentence: str) -> bool:
    s = sentence.strip().lower()
    first_words = " ".join(s.split()[:3])
    return any(first_words.startswith(marker) for marker in LEADING_REFERENCE_MARKERS)


class RuleBasedClaimExtractor(BaseClaimExtractor):
    """
    v1 — MVP. Không gọi model sinh nào, chạy 100% local, không có vấn đề Scope.

    Chiến lược (có chủ đích giữ ĐƠN GIẢN và giải thích được, đúng tinh thần
    domain_router.py v1 đã có trong repo):
      1. Tách câu (underthesea nếu có, fallback regex).
      2. Lọc câu chủ quan/câu hỏi/quá ngắn bằng rule -> is_factual=False.
      3. Với câu còn lại: nếu bắt đầu bằng đại từ/cụm từ tham chiếu mơ hồ,
         KHÔNG tự đoán thực thể (rủi ro bịa sai) — thay vào đó GỘP với câu
         trước đó thành 1 claim 2-câu, đánh dấu standalone=False để người
         đọc / UI biết đó là suy đoán, không phải tách hoàn hảo.
    """

    def extract(self, text: str) -> List[Claim]:
        sentences = _sentence_split(text)
        claims: List[Claim] = []
        prev_sentence: Optional[str] = None

        for idx, sentence in enumerate(sentences):
            if _is_subjective(sentence):
                claims.append(Claim(
                    text=sentence,
                    is_factual=False,
                    standalone=True,
                    source_sentence_idx=idx,
                    original_sentence=sentence,
                    extraction_method="rule_based",
                    warnings=["loại vì rơi vào danh sách marker chủ quan/câu hỏi/quá ngắn"],
                ))
                prev_sentence = sentence
                continue

            if _has_leading_reference(sentence) and prev_sentence is not None:
                merged = f"{prev_sentence} {sentence}"
                claims.append(Claim(
                    text=merged,
                    is_factual=True,
                    standalone=False,
                    source_sentence_idx=idx,
                    original_sentence=sentence,
                    extraction_method="rule_based",
                    warnings=[
                        "câu bắt đầu bằng đại từ/cụm từ tham chiếu mơ hồ — "
                        "đã gộp với câu trước thay vì tự đoán thực thể, để tránh bịa sai."
                    ],
                ))
            else:
                claims.append(Claim(
                    text=sentence,
                    is_factual=True,
                    standalone=True,
                    source_sentence_idx=idx,
                    original_sentence=sentence,
                    extraction_method="rule_based",
                ))
            prev_sentence = sentence

        return claims


# ---------------------------------------------------------------------------
# 3. LLMClaimExtractor (v2 — kiểu SAFE/FActScore, chất lượng cao hơn)
# ---------------------------------------------------------------------------

class LLMBackend(Protocol):
    """Interface tối thiểu mà bất kỳ backend LLM nào (Ollama local, API ngoài...)
    cần implement để dùng được với LLMClaimExtractor."""

    def generate(self, prompt: str) -> str:
        ...


_DECOMPOSITION_PROMPT = """Bạn là một công cụ tách văn bản thành các "atomic claim" (phát biểu factual độc lập, tối giản).

QUY TẮC BẮT BUỘC:
1. Chỉ tách các câu FACTUAL (có thể kiểm chứng đúng/sai bằng bằng chứng bên ngoài). Bỏ hoàn toàn câu ý kiến, khuyến nghị, cảm thán, câu hỏi.
2. Mỗi atomic claim phải là MỘT CÂU HOÀN CHỈNH, TỰ ĐỨNG ĐƯỢC — không dùng đại từ/cụm từ mơ hồ ("nó", "ông ấy", "điều này", "đó"...). Nếu câu gốc dùng đại từ, PHẢI thay bằng đúng thực thể mà nó ám chỉ, lấy từ ngữ cảnh trong văn bản đưa vào — không được bịa thực thể không có trong văn bản.
3. Nếu một câu chứa nhiều ý factual độc lập nối bằng "và"/"nhưng"/","..., hãy TÁCH thành các claim riêng biệt.
4. TUYỆT ĐỐI không thêm thông tin, số liệu, hay suy diễn không có trong văn bản gốc.
5. Nếu văn bản không có claim factual nào, trả về mảng rỗng [].

Chỉ trả về DUY NHẤT một JSON array hợp lệ, không kèm giải thích, không kèm markdown code fence. Mỗi phần tử có đúng 2 field:
[{{"text": "<atomic claim, câu hoàn chỉnh tự đứng được>", "is_factual": true}}]

Văn bản cần xử lý:
\"\"\"{input_text}\"\"\"
"""


class LLMClaimExtractor(BaseClaimExtractor):
    """
    v2 — kiểu SAFE (Wei et al., NeurIPS 2024) / FActScore (Min et al.):
    dùng 1 lời gọi LLM để tách + viết lại claim tự đứng + resolve đại từ.

    QUAN TRỌNG về Scope/zero-trust: nếu `backend` là một API ngoài (OpenAI,
    Anthropic, ...), nội dung câu trả lời của người dùng SẼ RỜI MÁY ở bước này
    — đây là thay đổi kiến trúc thật, giống hệt vấn đề đã ghi nhận với
    GoogleCustomSearchBackend, CẦN được cập nhật vào chương Scope/Threat Model.
    Nếu dùng OllamaLLMBackend (model chạy local qua Ollama), không có vấn đề
    này vì không có gì rời máy.

    An toàn: nếu backend lỗi/timeout/trả về JSON không hợp lệ, TỰ ĐỘNG fallback
    về RuleBasedClaimExtractor thay vì crash hoặc trả về rỗng — đúng tinh thần
    "không bao giờ lỗi, chỉ kém chất lượng hơn" của MockSearchBackend.
    """

    def __init__(self, backend: LLMBackend, fallback: Optional[BaseClaimExtractor] = None):
        self.backend = backend
        self.fallback = fallback or RuleBasedClaimExtractor()

    def extract(self, text: str) -> List[Claim]:
        prompt = _DECOMPOSITION_PROMPT.format(input_text=text.strip())
        try:
            raw_output = self.backend.generate(prompt)
            parsed = self._parse_response(raw_output)
        except Exception as exc:
            logger.warning(
                "LLMClaimExtractor lỗi (%s) — fallback về RuleBasedClaimExtractor.", exc
            )
            return self.fallback.extract(text)

        if parsed is None:
            logger.warning(
                "LLMClaimExtractor: JSON trả về không hợp lệ — fallback về RuleBasedClaimExtractor."
            )
            return self.fallback.extract(text)

        claims: List[Claim] = []
        for idx, item in enumerate(parsed):
            claim_text = str(item.get("text", "")).strip()
            if not claim_text:
                continue
            claims.append(Claim(
                text=claim_text,
                is_factual=bool(item.get("is_factual", True)),
                standalone=True,   # LLM chịu trách nhiệm resolve đại từ, coi là tự đứng được
                source_sentence_idx=idx,
                original_sentence=claim_text,
                extraction_method="llm",
            ))
        return claims

    @staticmethod
    def _parse_response(raw: str) -> Optional[list]:
        raw = raw.strip()
        # Phòng trường hợp model vẫn trả markdown code fence dù đã nhắc trong prompt
        if raw.startswith("```"):
            raw = re.sub(r"^```(json)?", "", raw).rstrip("`").strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, list):
            return None
        return data


# ---------------------------------------------------------------------------
# 4. (Tuỳ chọn) Xác thực claim do LLM tách ra bằng chính NLI model đã có sẵn
#    trong hệ thống — chặn trường hợp LLM "bịa" claim không có trong văn bản
#    gốc. Dùng lại detector.py, không cần model mới.
# ---------------------------------------------------------------------------

def validate_claims_against_source(
    claims: List[Claim],
    source_text: str,
    nli_predict_fn,
    reject_on_contradiction: bool = True,
) -> List[Claim]:
    """
    nli_predict_fn: hàm có sẵn trong detector.py, dạng
        nli_predict_fn(premise: str, hypothesis: str) -> tuple[str, float]
        trả về (nhãn, score) với nhãn in {"ENTAILMENT","NEUTRAL","CONTRADICTION"}.

    Dùng premise = source_text gốc, hypothesis = claim đã tách, để kiểm tra
    claim có thực sự được văn bản gốc ủng hộ (ENTAILMENT/NEUTRAL) hay bị
    CONTRADICTION (dấu hiệu LLM bịa/diễn giải sai) — nếu CONTRADICTION thì
    loại claim đó, đánh dấu warning thay vì đưa tiếp vào pipeline verify.
    """
    validated: List[Claim] = []
    for claim in claims:
        if not claim.is_factual:
            validated.append(claim)
            continue
        label, score = nli_predict_fn(source_text, claim.text)
        if reject_on_contradiction and label == "CONTRADICTION":
            claim.warnings.append(
                f"loại: NLI phát hiện claim MÂU THUẪN với văn bản gốc "
                f"(có thể LLM đã tách/viết lại sai) — score={score:.2f}"
            )
            claim.is_factual = False
        validated.append(claim)
    return validated


# ---------------------------------------------------------------------------
# 5. Factory — chọn extractor theo config, đúng pattern search_backends.py
# ---------------------------------------------------------------------------

def get_claim_extractor(mode: str = "rule_based", llm_backend: Optional[LLMBackend] = None) -> BaseClaimExtractor:
    """
    mode:
      - "rule_based" (mặc định, an toàn, 100% local) — không cần llm_backend.
      - "llm"        — cần truyền llm_backend (ví dụ OllamaLLMBackend()).
                       Nếu llm_backend=None, tự rơi về rule_based kèm cảnh báo
                       thay vì lỗi, để không bao giờ crash hệ thống.
    """
    if mode == "llm":
        if llm_backend is None:
            logger.warning(
                "CLAIM_EXTRACTION_MODE='llm' nhưng không có llm_backend được cấu hình "
                "— dùng RuleBasedClaimExtractor thay thế."
            )
            return RuleBasedClaimExtractor()
        return LLMClaimExtractor(backend=llm_backend)
    return RuleBasedClaimExtractor()
