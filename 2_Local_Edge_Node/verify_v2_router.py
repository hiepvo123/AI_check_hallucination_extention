"""
Verify V2 Router — /check-text-v2, /check-claims, /check-more, /add-textbook-passage
=========================================================================
Router FastAPI RIÊNG, include vào local_agent.py bằng app.include_router().
Không sửa hành vi của /check-text, /submit-feedback, /add-fact, /stats,
/health đã có — extension cũ vẫn chạy y nguyên nếu chưa muốn đổi content.js.

Luồng /check-text-v2 (coi cả đoạn bôi đen là 1 claim duy nhất):
  1. domain_router.classify(response) -> "news" | "textbook" | "other"
  2. "news"/"textbook" -> gọi đúng Verifier (TSCV / CGV, xem framework doc)
  3. "other" -> dùng lại pipeline RAG cũ (AtomicFactRetriever + HallucinationDetector)
     y hệt logic trong /check-text, để domain lạ không bị mất tính năng cũ.
  4. Log vào chat_logs (thêm domain, num_sources_checked, confidence_percent).

Luồng /check-claims (MỚI — endpoint riêng, KHÔNG đụng /check-text-v2):
  0. claim_extractor.extract_factual_only(response) -> tách đoạn bôi đen thành
     nhiều atomic claim, loại câu chủ quan/câu hỏi trước (xem nlp_engine/claim_extractor.py).
  1..4. Mỗi claim chạy đúng luồng như /check-text-v2 ở trên, kết quả trả về là
     MỘT DANH SÁCH verdict/claim thay vì 1 object duy nhất.

Cập nhật 2026-09-18 (fix 2 hạn chế đã ghi trong tài liệu đánh giá cấu trúc):
  - `_verify_other_domain()`: khi domain "other" không có atomic fact nào trong
    kho để đối chiếu, pipeline cũ tự tin kết luận CONFIRMED_FALSE chỉ dựa vào
    NLI(prompt, claim) — đây là nguồn false positive đã ghi nhận cụ thể (vd
    "Thủ đô Pháp là Paris" báo sai 91% trong test-run-2026-09-11.md). Giờ áp
    ngưỡng nghiêm ngặt hơn hẳn (OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD,
    configs/config.py) cho đúng trường hợp KHÔNG có bằng chứng đối chiếu — HÀNH
    VI THAY ĐỔI CÓ CHỦ ĐÍCH cho các claim có score nằm giữa 2 ngưỡng (trước đây
    CONFIRMED_FALSE, giờ INSUFFICIENT_EVIDENCE), không phải regression.
  - `/check-more`: trước đây là stub (chạy lại verify() với config tĩnh, gần
    như luôn ra lại đúng kết quả cũ). Giờ verify(expand=True) mở rộng THẬT —
    xem docstring của endpoint bên dưới + base_verifier.py/news_verifier.py/
    textbook_verifier.py.
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import sqlite3
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from configs.config import (
    DB_FILE, RETRIEVAL_TOP_K, FACT_CONTRADICTION_THRESHOLD,
    OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD,
)

DB_PATH = os.path.join(os.path.dirname(__file__), DB_FILE)

router = APIRouter()


class ChatLogV2(BaseModel):
    prompt: str
    response: str


class AddTextbookPassage(BaseModel):
    text: str
    subject: str
    grade: str
    textbook_name: str
    publisher: str = ""
    tier: int = 1
    source_doc: str = ""


def _matches_to_sources(matches) -> list:
    """Chuẩn hoá matches_used thành list dict để trả về JSON cho extension —
    có link thật với tin tức, không có link với textbook (đúng thiết kế)."""
    out = []
    for m in matches:
        out.append({
            "text": m.evidence.text[:200],
            "url": m.evidence.source_url,
            "tier": m.evidence.tier,
            "nli_label": m.nli_label,
            "nli_score": round(m.nli_score, 3),
            "textbook_name": m.evidence.extra.get("textbook_name") if m.evidence.extra else None,
            # "textbook_corpus" (kho tĩnh đã seed) | "news_search" | "textbook_search_live" (backup sống)
            "origin": m.evidence.origin,
        })
    return out


def _log_v2(prompt, response, domain, verdict, confidence, num_sources, augmented_prompt=""):
    log_id = str(uuid.uuid4())
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    is_fake = verdict in ("CONFIRMED_FALSE",)  # giữ tương thích cột ai_predicted_fake cũ (BOOLEAN)

    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        INSERT INTO chat_logs
          (log_id, prompt, response, ai_predicted_fake, contradiction_score,
           nli_label, augmented_prompt, user_feedback, timestamp,
           domain, num_sources_checked, confidence_percent)
        VALUES (?, ?, ?, ?, ?, ?, ?, "pending", ?, ?, ?, ?)
    ''', (log_id, prompt, response, is_fake, confidence / 100.0,
          verdict, augmented_prompt, timestamp, domain, num_sources, confidence))
    conn.commit()
    conn.close()
    return log_id


def _verify_other_domain(prompt: str, claim_text: str) -> dict:
    """Nhánh RAG cũ dùng khi domain='other' (không phải news/textbook).

    Factor ra từ thân /check-text-v2 để /check-claims dùng lại được nguyên vẹn,
    thay vì copy-paste logic hai lần.

    Cập nhật 2026-09-18 — sửa lỗ hổng false positive đã ghi nhận (Phần 1 mục 2 /
    Phần 5.2 mục 2 trong tài liệu đánh giá cấu trúc, ví dụ cụ thể: "Thủ đô Pháp
    là Paris" báo sai 91% trong test-run-2026-09-11.md): nhánh có atomic fact
    trong kho (if retrieved_facts) GIỮ NGUYÊN 100% — vẫn nghiêm ngặt sẵn
    (ngưỡng FACT_CONTRADICTION_THRESHOLD=0.85). Chỉ nhánh KHÔNG có fact nào để
    đối chiếu (else) được sửa: trước đây dùng thẳng HALLUCINATION_THRESHOLD=0.5
    (ngưỡng cho NLI input-conflicting, vốn để phát hiện response mâu thuẫn với
    prompt — không phải fact-checking thật) để kết luận CONFIRMED_FALSE, rất dễ
    tự tin sai khi hoàn toàn không có nguồn nào đối chiếu. Giờ áp ngưỡng nghiêm
    ngặt hơn hẳn (OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD, mặc định
    0.85 — cùng mức thận trọng với nhánh có evidence) trước khi dám kết luận SAI
    khi không có bằng chứng gì; ở giữa 2 ngưỡng thì trả INSUFFICIENT_EVIDENCE
    thay vì báo sai — đúng tinh thần "thà nói chưa đủ căn cứ còn hơn báo sai"
    mà CGV đã áp dụng cho OUT_OF_SCOPE."""
    from nlp_engine.detector import HallucinationDetector
    from nlp_engine.retriever import AtomicFactRetriever

    detector = HallucinationDetector()
    retriever = AtomicFactRetriever(DB_PATH)

    retrieved_facts = retriever.retrieve(claim_text, top_k=RETRIEVAL_TOP_K)
    candidates_checked = []
    if retrieved_facts:
        fact_results = detector.detect_batch([(t, claim_text) for t, _ in retrieved_facts])
        contradiction_scores = [r["score"] for r in fact_results if r["label"] == "CONTRADICTION"]
        entailment_found = any(r["label"] == "ENTAILMENT" for r in fact_results)
        if entailment_found:
            score, verdict = 0.1, "CONFIRMED_TRUE"
        elif contradiction_scores and max(contradiction_scores) >= FACT_CONTRADICTION_THRESHOLD:
            score, verdict = max(contradiction_scores), "CONFIRMED_FALSE"
        else:
            score, verdict = 0.1, "INSUFFICIENT_EVIDENCE"
        for (t, _fscore), r in zip(retrieved_facts, fact_results):
            candidates_checked.append({
                "text": t,
                "nli_label": r["label"],
                "match_percent": round(r["score"] * 100.0, 1),
                "passed_threshold": r["label"] in ("ENTAILMENT", "CONTRADICTION"),
            })
        explanation = "Domain không thuộc 'news'/'textbook' — dùng pipeline RAG chung (giống /check-text-v2)."
    else:
        # KHÔNG có atomic fact nào để đối chiếu -> không phải fact-checking thật,
        # chỉ còn NLI(prompt, claim) kiểu input-conflicting. Xem docstring ở trên.
        is_fake, score, label = detector.detect(prompt, claim_text)
        if is_fake and score >= OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD:
            verdict = "CONFIRMED_FALSE"
            explanation = (
                "Domain không thuộc 'news'/'textbook', không có atomic fact nào trong kho để "
                f"đối chiếu — kết luận dựa trên NLI(prompt, claim), độ mâu thuẫn rất cao "
                f"({round(score * 100, 1)}% ≥ ngưỡng an toàn "
                f"{int(OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD * 100)}%)."
            )
        elif is_fake:
            verdict = "INSUFFICIENT_EVIDENCE"
            explanation = (
                "Domain không thuộc 'news'/'textbook', không có nguồn nào để đối chiếu. "
                f"NLI(prompt, claim) nghi ngờ mâu thuẫn ({round(score * 100, 1)}%) nhưng CHƯA đạt "
                f"ngưỡng an toàn {int(OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD * 100)}% để "
                "kết luận SAI khi không có bằng chứng — tránh false positive (xem test-run "
                "2026-09-11, case \"Thủ đô Pháp là Paris\")."
            )
            score = 0.1
        else:
            verdict = "INSUFFICIENT_EVIDENCE"
            explanation = "Domain không thuộc 'news'/'textbook' — dùng pipeline RAG chung (giống /check-text-v2)."

    return {
        "verdict": verdict,
        "confidence_percent": round(score * 100.0, 1),
        "explanation": explanation,
        "sources": [{"text": t[:200], "url": None, "tier": None} for t, _ in retrieved_facts],
        "num_sources_checked": len(retrieved_facts),
        "candidates_checked": candidates_checked,
    }


@router.post("/check-text-v2")
def check_text_v2(data: ChatLogV2):
    from nlp_engine.domain_router import classify, get_verifier

    domain = classify(data.response)
    print(f"\n🕵️  [v2] Checking (domain={domain}): {data.response[:80]}...")

    if domain in ("news", "textbook"):
        verifier = get_verifier(domain, DB_PATH)
        result = verifier.verify(data.response)

        log_id = _log_v2(
            data.prompt, data.response, domain,
            result.verdict, result.confidence_percent, len(result.matches_used),
        )

        return {
            "status": "success",
            "log_id": log_id,
            "domain": domain,
            "verdict": result.verdict,
            "confidence_percent": result.confidence_percent,
            "explanation": result.explanation,
            "sources": _matches_to_sources(result.matches_used),
            "num_sources_checked": len(result.matches_used),
            # Minh bạch hoá: TẤT CẢ ứng viên đã đối chiếu (kể cả không đạt ngưỡng) + % khớp —
            # để UI trả lời được câu "đã check nguồn nào, khớp bao nhiêu %", kể cả khi
            # verdict = OUT_OF_SCOPE / INSUFFICIENT_EVIDENCE (sources rỗng nhưng vẫn có ứng viên).
            "candidates_checked": getattr(verifier, "last_candidates", []),
        }

    # domain == "other" -> fallback y het logic /check-text cu (backward-compatible)
    other_result = _verify_other_domain(data.prompt, data.response)
    log_id = _log_v2(
        data.prompt, data.response, "other",
        other_result["verdict"], other_result["confidence_percent"], other_result["num_sources_checked"],
    )
    return {
        "status": "success",
        "log_id": log_id,
        "domain": "other",
        **other_result,
    }


def _build_claim_extraction_llm_backend():
    """Đọc config CLAIM_EXTRACTION_* để dựng LLM backend cho claim_extractor,
    nếu mode='llm'. Trả về None nếu mode='rule_based' hoặc backend không nhận
    diện được — get_claim_extractor() tự fallback về rule_based an toàn khi đó."""
    from configs import config as cfg

    if getattr(cfg, "CLAIM_EXTRACTION_MODE", "rule_based") != "llm":
        return None

    backend_name = getattr(cfg, "CLAIM_EXTRACTION_LLM_BACKEND", "ollama")
    if backend_name == "ollama":
        from nlp_engine.llm_backends import OllamaLLMBackend
        return OllamaLLMBackend(
            model=getattr(cfg, "OLLAMA_MODEL", "llama3.1:8b"),
            host=getattr(cfg, "OLLAMA_HOST", "http://localhost:11434"),
        )
    if backend_name == "remote_api":
        from nlp_engine.llm_backends import RemoteAPILLMBackend
        api_key = getattr(cfg, "REMOTE_LLM_API_KEY", "")
        if not api_key:
            print("[check-claims] REMOTE_LLM_API_KEY trống — bỏ qua, fallback rule_based.")
            return None
        return RemoteAPILLMBackend(
            api_key=api_key,
            base_url=getattr(cfg, "REMOTE_LLM_BASE_URL", "https://api.openai.com/v1"),
            model=getattr(cfg, "REMOTE_LLM_MODEL", "gpt-4o-mini"),
        )
    return None


@router.post("/check-claims")
def check_claims(data: ChatLogV2):
    """
    Bản mở rộng của /check-text-v2: tách response thành nhiều atomic claim
    TRƯỚC khi domain-classify, thay vì coi cả đoạn bôi đen là 1 claim duy nhất
    (xem nlp_engine/claim_extractor.py — RuleBasedClaimExtractor mặc định,
    LLMClaimExtractor tuỳ chọn qua config CLAIM_EXTRACTION_MODE).

    Mỗi claim chạy qua đúng luồng domain_router -> verifier.verify() như
    /check-text-v2, kết quả trả về là 1 DANH SÁCH thay vì 1 object.

    Endpoint HOÀN TOÀN MỚI — không đụng /check-text-v2 hay content.js hiện có,
    đúng nguyên tắc additive integration đã dùng cho toàn bộ router này.
    """
    from nlp_engine.claim_extractor import get_claim_extractor
    from nlp_engine.domain_router import classify, get_verifier
    from configs import config as cfg

    extractor = get_claim_extractor(
        mode=getattr(cfg, "CLAIM_EXTRACTION_MODE", "rule_based"),
        llm_backend=_build_claim_extraction_llm_backend(),
    )

    claims = extractor.extract_factual_only(data.response)
    if not claims:
        return {
            "status": "success",
            "claims": [],
            "message": "Không tìm thấy phát biểu factual nào để kiểm chứng "
                       "(toàn bộ đoạn bôi đen là ý kiến/câu hỏi/quá ngắn).",
        }

    results = []
    for claim in claims:
        domain = classify(claim.text)

        if domain in ("news", "textbook"):
            verifier = get_verifier(domain, DB_PATH)
            result = verifier.verify(claim.text)
            log_id = _log_v2(
                data.prompt, claim.text, domain,
                result.verdict, result.confidence_percent, len(result.matches_used),
            )
            results.append({
                "log_id": log_id,
                "claim_text": claim.text,
                "standalone": claim.standalone,
                "extraction_method": claim.extraction_method,
                "extraction_warnings": claim.warnings,
                "domain": domain,
                "verdict": result.verdict,
                "confidence_percent": result.confidence_percent,
                "explanation": result.explanation,
                "sources": _matches_to_sources(result.matches_used),
                "num_sources_checked": len(result.matches_used),
                "candidates_checked": getattr(verifier, "last_candidates", []),
            })
        else:
            other_result = _verify_other_domain(data.prompt, claim.text)
            log_id = _log_v2(
                data.prompt, claim.text, "other",
                other_result["verdict"], other_result["confidence_percent"],
                other_result["num_sources_checked"],
            )
            results.append({
                "log_id": log_id,
                "claim_text": claim.text,
                "standalone": claim.standalone,
                "extraction_method": claim.extraction_method,
                "extraction_warnings": claim.warnings,
                "domain": "other",
                **other_result,
            })

    return {"status": "success", "claims": results}


@router.post("/check-more")
def check_more(data: ChatLogV2):
    """Mở rộng tìm kiếm thêm nguồn — dùng khi người dùng bấm 'Kiểm tra thêm'.

    Cập nhật 2026-09-18 (trước đây là stub — chỉ chạy lại verify() với đúng
    config tĩnh, gần như luôn ra lại kết quả cũ, xem Phần 1 mục 6 / Phần 4 mục 6
    trong tài liệu đánh giá cấu trúc). Giờ verify(expand=True) mở rộng THẬT:
      - NewsVerifier: bỏ qua cache (có thể đã cache kết quả rỗng/ít), tăng gấp
        đôi top_k Tier1+2 và Tier3, thêm 1 biến thể câu hỏi rút gọn (heuristic,
        không cần LLM) — xem news_verifier.py::_live_search()/_query_variants().
      - TextbookVerifier: tăng gấp đôi top_k tra kho tĩnh, LUÔN thử thêm tìm
        kiếm sống trong nguồn giáo dục chính thống (không chỉ khi kho tĩnh rỗng
        như mặc định) rồi gộp kết quả — xem textbook_verifier.py::retrieve_evidence().
    Verdict/confidence có thể đổi so với /check-text-v2 ban đầu nếu tìm thêm
    được nguồn mới — đây là hành vi MONG MUỐN của "kiểm tra thêm", không phải
    bug. Chưa log lại vào chat_logs (chỉ /check-text-v2 và /check-claims mới
    tạo log_id — /check-more là bước xem thêm, không tạo bản ghi feedback mới)."""
    from nlp_engine.domain_router import classify, get_verifier

    domain = classify(data.response)
    if domain not in ("news", "textbook"):
        raise HTTPException(status_code=400, detail="check-more chỉ áp dụng cho domain 'news'/'textbook'.")

    verifier = get_verifier(domain, DB_PATH)
    result = verifier.verify(data.response, expand=True)
    return {
        "status": "success",
        "domain": domain,
        "verdict": result.verdict,
        "confidence_percent": result.confidence_percent,
        "explanation": result.explanation,
        "sources": _matches_to_sources(result.matches_used),
        "num_sources_checked": len(result.matches_used),
        "candidates_checked": getattr(verifier, "last_candidates", []),
        "expanded": True,
    }


@router.post("/add-textbook-passage")
def add_textbook_passage(data: AddTextbookPassage):
    from nlp_engine.textbook_verifier import TextbookPassageStore

    if len(data.text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Passage quá ngắn (tối thiểu 10 ký tự).")

    store = TextbookPassageStore(DB_PATH)
    passage_id = store.add_passage(
        text=data.text, subject=data.subject, grade=data.grade,
        textbook_name=data.textbook_name, publisher=data.publisher,
        tier=data.tier, source_doc=data.source_doc,
    )
    return {
        "status": "success",
        "passage_id": passage_id,
        "total_passages": store.count(),
    }
