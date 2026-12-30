"""
LỚP 4 (dự phòng, xác suất) — Chain-of-Verification cho CGV (2026-10-04)
=================================================================
Xem Hình 2 trong "Kiến trúc CGV Đa Lớp" (project doc
claude/kien-truc-cgv-da-lop-2026-10-03.md). Đây là lớp DUY NHẤT xác suất
trong 4 lớp — chỉ nên chạy khi Lớp 1 (SymPy), Lớp 2 (Knowledge Graph) và Lớp
3 (lexicon đồng/trái nghĩa) đều trả về None (không chứng minh/đối chiếu được
gì chắc chắn). Thay vì để NLI đọc nguyên câu claim 1 lượt (dễ bị lệch bởi
overlap từ vựng — xem Glockner 2018/Naik 2018 đã trích ở textbook_verifier.py),
sinh ra vài câu hỏi kiểm chứng CỤ THỂ cho claim, trả lời riêng từng câu dựa
trên evidence, rồi mới tổng hợp.

CĂN CỨ:
  - Dhuliawala, S., Komeili, M., Xu, J., Raileanu, R., Li, X., Celikyilmaz, A.,
    & Weston, J. (2023). "Chain-of-Verification Reduces Hallucination in
    Large Language Models." Meta AI. https://arxiv.org/abs/2309.11495

QUAN TRỌNG — vì sao secondary_backend (nếu có) KHÔNG được coi là bằng chứng:
McCoy, Pavlick & Linzen, "Right for the Wrong Reasons: Diagnosing Syntactic
Heuristics in Natural Language Inference" (HANS), ACL 2019
(https://aclanthology.org/P19-1334/) cho thấy NHIỀU kiến trúc NLI khác nhau
(kể cả BERT) đều mắc CÙNG 1 kiểu lỗi hệ thống (lexical-overlap heuristic) vì
nguyên nhân nằm ở DỮ LIỆU/MỤC TIÊU huấn luyện, không phải idiosyncrasy riêng
của 1 model — nên 2 model NLI/LLM đồng thuận SAI giống nhau đúng ở case cần
bắt là chuyện thật có thể xảy ra, không phải chuyện hiếm. Vì vậy
secondary_backend CHỈ được quyền HẠ confidence khi bất đồng, KHÔNG BAO GIỜ
được dùng để nâng confidence hay đổi verdict thành chắc chắn hơn.

CHỈ CHẠY KHI có backend LLM được truyền tường minh vào TextbookVerifier (tham
số cov_backend, mặc định None trong __init__) — KHÔNG có backend thì lớp này
hoàn toàn bị bỏ qua, decide() rơi về đúng logic NLI hiện tại, giữ đúng tinh
thần "không bao giờ crash/đổi hành vi mặc định" đã có trong
search_backends.py/claim_extractor.py của repo.

GIỚI HẠN THẬT — ĐỌC TRƯỚC KHI TIN TƯỞNG MODULE NÀY: module này CHƯA được test
với bất kỳ model LLM thật nào (sandbox hiện tại không có Ollama/API key cấu
hình) — test đi kèm (test_chain_of_verification.py) CHỈ xác nhận đúng cấu
trúc gọi/parse JSON/xử lý lỗi bằng backend giả lập, KHÔNG xác nhận chất lượng
câu hỏi hay độ chính xác câu trả lời thật. TUYỆT ĐỐI không báo cáo lớp này
"đã cải thiện accuracy" trước khi tự chạy thật với 1 LLM thật (Ollama hoặc
API) rồi đo lại bằng evaluate_domain.py.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Tuple

logger = logging.getLogger("chain_of_verification")


class LLMBackend(Protocol):
    """Cùng interface tối thiểu với claim_extractor.py::LLMBackend — bất kỳ
    OllamaLLMBackend/RemoteAPILLMBackend (llm_backends.py) đều dùng được."""

    def generate(self, prompt: str) -> str:
        ...


@dataclass
class ChainOfVerificationResult:
    verdict: str  # "SUPPORTED" | "REFUTED" | "UNCERTAIN"
    confidence_percent: float
    questions: List[str] = field(default_factory=list)
    answers: List[str] = field(default_factory=list)
    note: Optional[str] = None


_QUESTION_PROMPT = """Bạn đang kiểm chứng 1 claim Toán học. Hãy sinh tối đa {max_q} câu hỏi \
kiểm chứng NGẮN, CỤ THỂ, mỗi câu hỏi chỉ hỏi về MỘT chi tiết số liệu/thuật ngữ/dấu trong claim \
(vd "Hệ số trước x^2 trong claim có đúng là 1 không?", "Dấu trước căn có đúng là dấu + không?"). \
KHÔNG tự trả lời câu hỏi, KHÔNG thêm giải thích. Chỉ trả về DUY NHẤT 1 JSON array các chuỗi câu hỏi, \
không kèm markdown code fence.

Claim cần kiểm chứng:
\"\"\"{claim}\"\"\"
"""

_ANSWER_PROMPT = """Dựa DUY NHẤT vào đoạn văn bản nguồn dưới đây (không dùng kiến thức khác), \
hãy trả lời câu hỏi kiểm chứng. Nếu văn bản nguồn không đủ thông tin để trả lời, trả "UNCERTAIN".

Văn bản nguồn:
\"\"\"{evidence}\"\"\"

Câu hỏi kiểm chứng:
\"\"\"{question}\"\"\"

Chỉ trả về DUY NHẤT 1 JSON object dạng {{"answer": "SUPPORTED"|"REFUTED"|"UNCERTAIN", "reason": "<1 câu giải thích ngắn>"}}, \
không kèm markdown code fence.
"""


def _parse_json(raw: str, expect: type):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(json)?", "", raw).rstrip("`").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, expect) else None


def generate_verification_questions(claim_text: str, backend: LLMBackend, max_questions: int = 3) -> List[str]:
    """Sinh câu hỏi kiểm chứng con cho claim. Trả [] (rỗng, an toàn) nếu
    backend lỗi/timeout/trả JSON không hợp lệ — KHÔNG crash pipeline."""
    prompt = _QUESTION_PROMPT.format(claim=claim_text.strip(), max_q=max_questions)
    try:
        raw = backend.generate(prompt)
    except Exception as exc:
        logger.warning("CoVe: sinh câu hỏi kiểm chứng lỗi (%s) — trả rỗng.", exc)
        return []
    parsed = _parse_json(raw, list)
    if not parsed:
        logger.warning("CoVe: backend trả JSON không hợp lệ khi sinh câu hỏi — trả rỗng.")
        return []
    return [str(q).strip() for q in parsed if str(q).strip()][:max_questions]


def answer_verification_question(question: str, evidence_text: str, backend: LLMBackend) -> Tuple[str, str]:
    """Trả (answer, reason). answer luôn thuộc {"SUPPORTED","REFUTED","UNCERTAIN"}
    — không bao giờ trả giá trị khác, lỗi/parse fail đều rơi về UNCERTAIN
    (an toàn hơn đoán bừa)."""
    prompt = _ANSWER_PROMPT.format(question=question.strip(), evidence=evidence_text.strip())
    try:
        raw = backend.generate(prompt)
    except Exception as exc:
        logger.warning("CoVe: trả lời câu hỏi lỗi (%s) — UNCERTAIN.", exc)
        return "UNCERTAIN", f"lỗi gọi LLM: {exc}"
    parsed = _parse_json(raw, dict)
    if not parsed or "answer" not in parsed:
        return "UNCERTAIN", "backend trả JSON không hợp lệ"
    answer = str(parsed.get("answer", "UNCERTAIN")).strip().upper()
    if answer not in ("SUPPORTED", "REFUTED", "UNCERTAIN"):
        answer = "UNCERTAIN"
    return answer, str(parsed.get("reason", "")).strip()


def chain_of_verification(
    claim_text: str,
    evidence_text: str,
    backend: LLMBackend,
    secondary_backend: Optional[LLMBackend] = None,
    max_questions: int = 3,
) -> ChainOfVerificationResult:
    """Lớp 4 đầy đủ: sinh câu hỏi -> trả lời từng câu dựa evidence -> tổng hợp.
    REFUTED nếu BẤT KỲ câu hỏi nào bị trả lời REFUTED (1 chi tiết sai là đủ
    để claim sai). SUPPORTED chỉ khi TẤT CẢ câu hỏi đều SUPPORTED. Còn lại
    (không sinh được câu hỏi, hoặc có câu UNCERTAIN mà không có REFUTED nào)
    -> UNCERTAIN."""
    questions = generate_verification_questions(claim_text, backend, max_questions=max_questions)
    if not questions:
        return ChainOfVerificationResult(
            verdict="UNCERTAIN", confidence_percent=0.0,
            note="không sinh được câu hỏi kiểm chứng nào — backend lỗi hoặc claim quá đơn giản",
        )

    answers: List[str] = []
    for q in questions:
        ans, _reason = answer_verification_question(q, evidence_text, backend)
        answers.append(ans)
        if ans == "REFUTED":
            return ChainOfVerificationResult(
                verdict="REFUTED", confidence_percent=70.0, questions=questions, answers=answers,
                note="CHƯA validate với LLM thật — xem GIỚI HẠN THẬT đầu file",
            )

    if all(a == "SUPPORTED" for a in answers):
        confidence = 60.0
        note = "CHƯA validate với LLM thật — xem GIỚI HẠN THẬT đầu file"
        if secondary_backend is not None:
            # CHỈ dùng để hạ confidence khi bất đồng — KHÔNG BAO GIỜ nâng
            # confidence hay đổi verdict (xem lý do McCoy et al. 2019 ở đầu file).
            try:
                raw2 = secondary_backend.generate(
                    _ANSWER_PROMPT.format(question=questions[0], evidence=evidence_text.strip())
                )
                parsed2 = _parse_json(raw2, dict)
                ans2 = str(parsed2.get("answer", "UNCERTAIN")).upper() if parsed2 else "UNCERTAIN"
                if ans2 != "SUPPORTED":
                    confidence = 30.0
                    note += " — model phụ bất đồng, đã hạ confidence (không đổi verdict)."
            except Exception as exc:
                logger.warning("CoVe: secondary_backend lỗi (%s) — bỏ qua, giữ confidence gốc.", exc)
        return ChainOfVerificationResult(
            verdict="SUPPORTED", confidence_percent=confidence, questions=questions, answers=answers, note=note,
        )

    return ChainOfVerificationResult(
        verdict="UNCERTAIN", confidence_percent=0.0, questions=questions, answers=answers,
        note="có câu hỏi UNCERTAIN, không câu nào REFUTED — chưa đủ căn cứ kết luận",
    )
