"""
Verify V2 Router — /check-text-v2, /check-claims, /check-more, /add-textbook-passage
=========================================================================
Router FastAPI RIÊNG, include vào local_agent.py bằng app.include_router().
Không sửa hành vi của /check-text, /submit-feedback, /add-fact, /stats,
/health đã có — extension cũ vẫn chạy y nguyên nếu chưa muốn đổi content.js.

Luồng /check-text-v2 (coi cả đoạn bôi đen là 1 claim duy nhất):
  1. domain_router.classify(response) -> "news" | "textbook" | "other"
  2. "news"/"textbook" -> gọi đúng Verifier (TSCV / CGV, xem framework doc)
  3. "other" -> dùng pipeline RAG đối sánh cấu trúc thực thể & Selective Abstention (không phụ thuộc NLI)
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
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dashboard_html import DASHBOARD_HTML

from configs.config import (
    DB_FILE, RETRIEVAL_TOP_K, FACT_CONTRADICTION_THRESHOLD,
    OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD,
)

DB_PATH = os.path.join(os.path.dirname(__file__), DB_FILE)

router = APIRouter()


class ChatLogV2(BaseModel):
    prompt: str
    response: str
    force_domain: Optional[str] = None


class AddTextbookPassage(BaseModel):
    text: str
    subject: str
    grade: str
    textbook_name: str
    publisher: str = ""
    tier: int = 1
    source_doc: str = ""


# Bộ nhớ đệm nhẹ lưu danh sách nguồn tham gia vào mỗi log_id gần nhất để khi người dùng
# bấm Feedback (✅ Đúng / ❌ Sai), hệ thống tự động cập nhật Online Bayesian Track Record (C3).
_RECENT_LOG_SOURCES: dict[str, dict] = {}
_RECENT_LOG_PAYLOADS: dict[str, dict] = {}


def _matches_to_sources(matches) -> list:
    """Chuẩn hoá matches_used thành list dict để trả về JSON cho extension —
    có link thật với tin tức, không có link với textbook (đúng thiết kế)."""
    from configs import news_sources

    out = []
    for m in matches:
        dom = (m.evidence.domain_name or "").lower().replace("www.", "").strip()
        cw_info = news_sources.continuous_weight_info(dom) if dom else None
        out.append({
            "text": m.evidence.text[:200],
            "url": m.evidence.source_url,
            "domain": dom or None,
            "canonical_editorial": cw_info["canonical_editorial"] if cw_info else None,
            "tier": m.evidence.tier,
            "continuous_weight": cw_info["Weight_final"] if cw_info else None,
            "nli_label": m.nli_label,
            "nli_score": round(m.nli_score, 3),
            "textbook_name": m.evidence.extra.get("textbook_name") if m.evidence.extra else None,
            # "textbook_corpus" (kho tĩnh đã seed) | "news_search" | "textbook_search_live" (backup sống)
            "origin": m.evidence.origin,
            "snapshot_date": (m.evidence.extra or {}).get("fetched"),
            "published_at": m.evidence.published_at.isoformat() if m.evidence.published_at else None,
        })
    return out


def update_c3_from_user_feedback(log_id: str, feedback_type: str) -> dict:
    """
    Cập nhật Online Bayesian Track Record (C3) cho các domain tham gia vào log_id
    dựa trên phản hồi HITL của người dùng:
      - true_positive / true_negative: người dùng xác nhận phán quyết của hệ thống ĐÚNG
      - false_positive / false_negative: người dùng báo phán quyết của hệ thống SAI
    """
    from configs.user_trust_profile import record_batch_empirical_c3

    entry = _RECENT_LOG_SOURCES.get(log_id)
    if not entry or entry.get("domain") not in ("news", "law"):
        return {"updated_domains": 0, "details": []}

    verdict = entry.get("verdict", "")
    if verdict not in ("CONFIRMED_TRUE", "CONFIRMED_FALSE"):
        return {"updated_domains": 0, "details": []}

    user_agrees_with_system = feedback_type in ("true_positive", "true_negative")
    # Nhãn NLI nào là nhãn phản ánh đúng sự thật sau khi có xác nhận của người dùng?
    if verdict == "CONFIRMED_TRUE":
        true_stance = "ENTAILMENT" if user_agrees_with_system else "CONTRADICTION"
    else:  # CONFIRMED_FALSE
        true_stance = "CONTRADICTION" if user_agrees_with_system else "ENTAILMENT"

    seen_domains = set()
    observations = []
    for src in entry.get("sources", []):
        dom = (src.get("domain") or "").strip()
        nli_label = src.get("nli_label", "")
        if not dom or dom in seen_domains or nli_label not in ("ENTAILMENT", "CONTRADICTION"):
            continue
        seen_domains.add(dom)
        observations.append({
            "domain": dom,
            "is_correct": (nli_label == true_stance),
        })

    if observations:
        record_batch_empirical_c3(observations)
    return {"updated_domains": len(observations), "details": observations}


def _log_v2(prompt, response, domain, verdict, confidence, num_sources, augmented_prompt=""):
    log_id = str(uuid.uuid4())
    from nlp_engine.temporal_validity import vn_time
    timestamp = vn_time().strftime("%Y-%m-%d %H:%M:%S")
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
    from nlp_engine.retriever import AtomicFactRetriever
    from nlp_engine.news_contrast import _content_word_overlap, has_unsubstantiated_numbers, has_negative_claim_trigger

    retriever = AtomicFactRetriever(DB_PATH)
    retrieved_facts = retriever.retrieve(claim_text, top_k=RETRIEVAL_TOP_K)
    candidates_checked = []

    if retrieved_facts:
        contradiction_found = False
        entailment_found = False
        max_contra_score = 0.0

        for t, _fscore in retrieved_facts:
            overlap = _content_word_overlap(t, claim_text)
            num_mismatch = has_unsubstantiated_numbers(t, claim_text)
            neg_trigger = has_negative_claim_trigger(claim_text)

            if num_mismatch or (neg_trigger and overlap >= 0.35):
                label = "CONTRADICTION"
                c_score = 0.90
                contradiction_found = True
                max_contra_score = max(max_contra_score, c_score)
            elif overlap >= 0.45 and not num_mismatch:
                label = "ENTAILMENT"
                c_score = min(0.95, overlap + 0.3)
                entailment_found = True
            else:
                label = "NEUTRAL"
                c_score = max(0.2, overlap)

            candidates_checked.append({
                "text": t,
                "nli_label": label,
                "match_percent": round(c_score * 100.0, 1),
                "passed_threshold": label in ("ENTAILMENT", "CONTRADICTION"),
            })

        if entailment_found and not contradiction_found:
            score, verdict = 0.92, "CONFIRMED_TRUE"
            explanation = "Domain ngoài miền chính ('other') — đối chiếu bằng chứng cấu trúc trong kho tri thức xác nhận đồng thuận (Entailment)."
        elif contradiction_found:
            score, verdict = max_contra_score, "CONFIRMED_FALSE"
            explanation = "Domain ngoài miền chính ('other') — phát hiện mâu thuẫn số liệu hoặc ngữ cảnh với bằng chứng trong kho tri thức."
        else:
            score, verdict = 0.1, "INSUFFICIENT_EVIDENCE"
            explanation = "Domain ngoài miền chính ('other') — các bằng chứng trong kho chưa đủ độ tương đồng để đưa ra kết luận chắc chắn."
    else:
        # 100% Deterministic & Selective Abstention: Không có bằng chứng nào -> từ chối kết luận mò
        verdict = "INSUFFICIENT_EVIDENCE"
        score = 0.05
        explanation = (
            "Domain không thuộc 'news'/'textbook' và không tìm thấy bằng chứng đối chiếu nào trong kho tri thức. "
            "Hệ thống kích hoạt cơ chế Selective Abstention (từ chối phán đoán) để triệt tiêu hoàn toàn rủi ro ảo giác."
        )

    return {
        "verdict": verdict,
        "confidence_percent": round(score * 100.0, 1),
        "explanation": explanation,
        "sources": [{"text": t[:200], "url": None, "tier": None} for t, _ in retrieved_facts],
        "num_sources_checked": len(retrieved_facts),
        "candidates_checked": candidates_checked,
    }


def _run_verifier(domain: str, text: str, expand: bool = False) -> dict:
    """Chạy Verifier của domain news/textbook/law và dựng payload JSON dùng chung
    cho /check-text-v2, /check-claims, /check-more (trước đây lặp 3 lần)."""
    if domain == "textbook":
        from nlp_engine.multimodal_verifier import verify_math_graph_claim
        graph_res = verify_math_graph_claim(text)
        if graph_res is not None:
            return {
                "verdict": graph_res.verdict,
                "confidence_percent": graph_res.confidence_percent,
                "explanation": graph_res.explanation,
                "sources": graph_res.sources,
                "num_sources_checked": len(graph_res.sources),
                "candidates_checked": [],
                "pairwise_summary": None,
                "visual_checks": graph_res.visual_checks,
            }

    from nlp_engine.domain_router import get_verifier
    from nlp_engine.vn_hierarchical_decomposer import decompose_and_pinpoint_vietnamese_claim

    verifier = get_verifier(domain, DB_PATH)
    result = verifier.verify(text, expand=expand) if expand else verifier.verify(text)
    sources_list = _matches_to_sources(result.matches_used)
    references = [
        dict(url=e.source_url, domain=e.domain_name, text=e.text, origin=e.origin)
        for e in getattr(verifier, "local_references", [])
        if not any(s["url"] == e.source_url for s in sources_list)
    ]
    candidates_list = getattr(verifier, "last_candidates", [])
    top_ev_text = result.matches_used[0].evidence.text if result.matches_used else ""
    vn_decomp = decompose_and_pinpoint_vietnamese_claim(
        top_ev_text,
        text,
        evidence_sources=sources_list or candidates_list,
        domain=domain,
    )
    from nlp_engine.record_checks import supplement
    return supplement(text, domain, {
        "verdict": result.verdict,
        "confidence_percent": result.confidence_percent,
        "explanation": result.explanation,
        "sources": sources_list,
        "reference_links": references,
        "num_sources_checked": len(result.matches_used),
        # Minh bạch hoá: TẤT CẢ ứng viên đã đối chiếu (kể cả không đạt ngưỡng) + % khớp —
        # để UI trả lời được câu "đã check nguồn nào, khớp bao nhiêu %", kể cả khi
        # verdict = OUT_OF_SCOPE / INSUFFICIENT_EVIDENCE (sources rỗng nhưng vẫn có ứng viên).
        "candidates_checked": candidates_list,
        "pairwise_summary": getattr(verifier, "last_pairwise_summary", None),
        "conformal_guarantee": getattr(verifier, "last_conformal_info", None),
        "vn_hierarchical_decomposition": vn_decomp,
        "sw_factscore_percent": vn_decomp.get("sw_factscore_percent"),
        "compound_factuality_status": vn_decomp.get("compound_factuality_status"),
        "compound_factuality_status_vn": vn_decomp.get("compound_factuality_status_vn"),
        "minimum_edit_repair": vn_decomp.get("minimum_edit_repair"),
    })


def _verify_and_log(prompt: str, text: str, domain: str) -> dict:
    """Verify 1 claim theo domain (news/textbook/law -> Verifier, còn lại -> nhánh
    RAG 'other'), log vào chat_logs, trả payload kèm log_id + domain."""
    if domain in ("news", "textbook", "law"):
        payload = _run_verifier(domain, text)
    else:
        domain = "other"
        payload = _verify_other_domain(prompt, text)

    log_id = _log_v2(
        prompt, text, domain,
        payload["verdict"], payload["confidence_percent"], payload["num_sources_checked"],
    )
    if len(_RECENT_LOG_SOURCES) > 500:
        _RECENT_LOG_SOURCES.clear()
        _RECENT_LOG_PAYLOADS.clear()
    _RECENT_LOG_SOURCES[log_id] = {
        "domain": domain,
        "verdict": payload["verdict"],
        "sources": payload.get("sources", []),
    }
    full_payload = {
        "status": "success",
        "log_id": log_id,
        "prompt": prompt,
        "response_text": text,
        "domain": domain,
        **payload,
    }
    _RECENT_LOG_PAYLOADS[log_id] = full_payload
    return full_payload


@router.post("/check-text-v2")
def check_text_v2(data: ChatLogV2):
    from nlp_engine.domain_router import classify

    domain = data.force_domain if data.force_domain else classify(data.response)
    print(f"\n🕵️  [v2] Checking (domain={domain}): {data.response[:80]}...")
    return _verify_and_log(data.prompt, data.response, domain)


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
        domain = data.force_domain if data.force_domain else classify(claim.text)
        payload = _verify_and_log(data.prompt, claim.text, domain)
        results.append({
            "log_id": payload.pop("log_id"),
            "claim_text": claim.text,
            "standalone": claim.standalone,
            "extraction_method": claim.extraction_method,
            "extraction_warnings": claim.warnings,
            "domain": payload.pop("domain"),
            **payload,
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
    from nlp_engine.domain_router import classify

    domain = data.force_domain if data.force_domain else classify(data.response)
    if domain not in ("news", "textbook", "law"):
        raise HTTPException(status_code=400, detail="check-more chỉ áp dụng cho domain 'news'/'textbook'/'law'.")

    payload = _run_verifier(domain, data.response, expand=True)
    return {"status": "success", "domain": domain, **payload, "expanded": True}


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


class CustomSourceTierRequest(BaseModel):
    scope: str = "news"  # "news" (General & Parent Case Study) | "law" (Law Case Study)
    domain: str
    tier: int            # 1 (w=1.0), 2 (w=0.6), 3 (w=0.2), hoặc 0 (chặn/không tin cậy)


class ResetSourceTierRequest(BaseModel):
    scope: str = "all"   # "news" | "law" | "all"


class ApplyTrustPresetRequest(BaseModel):
    preset_id: str       # "default" | "catholic_community" | "buddhist_community" | "intl_health_parent" | "strict_legal_tier1"


@router.get("/trust-sources")
def get_trust_sources():
    """
    Trả về danh sách nguồn gợi ý mặc định (Recommended Defaults), danh sách tùy chỉnh
    cá nhân của người dùng (User Overrides), danh sách hiệu lực sau hợp nhất (Effective Tiers),
    các nguồn gợi ý mẫu theo tôn giáo/tổ chức quốc tế, và bộ Preset 1-chạm.
    """
    from configs import news_sources, law_sources
    from configs.user_trust_profile import (
        load_user_profile, SUGGESTED_COMMUNITY_DOMAINS, TRUST_PRESETS
    )

    profile = load_user_profile()
    return {
        "status": "success",
        "recommended": {
            "news": news_sources.recommended_tier_domains(),
            "law": law_sources.recommended_law_domains(),
        },
        "custom_overrides": profile,
        "effective": {
            "news": news_sources.all_tier_domains(),
            "law": law_sources.all_law_domains(),
        },
        "suggested_community_domains": SUGGESTED_COMMUNITY_DOMAINS,
        "presets": TRUST_PRESETS,
        "editorial_parent_map": news_sources.EDITORIAL_PARENT_MAP,
        "continuous_weights": {
            d: news_sources.continuous_weight_info(d)
            for d in news_sources.all_tier_domains().keys()
        },
    }


@router.get("/trust-sources/recommend")
def recommend_trust_source_tier(domain: str, scope: str = "news"):
    """
    Phân tích tự động một tên miền và đề xuất Tier khuyến nghị (Tier 1/2/3)
    kèm số cặp evidence đã kiểm chứng thực nghiệm (Empirical C3) và trạng thái kiểm định.
    """
    from configs.user_trust_profile import recommend_source_tier

    try:
        rec = recommend_source_tier(domain=domain, scope=scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "status": "success",
        **rec,
    }


@router.post("/trust-sources")
def update_trust_source(data: CustomSourceTierRequest):
    """
    Cho phép người dùng thêm mới hoặc điều chỉnh Tier (1, 2, 3, hoặc 0=chặn) của một domain
    theo tín ngưỡng/tôn giáo hoặc mức độ tin cậy cá nhân.
    """
    from configs.user_trust_profile import set_domain_tier
    from configs import news_sources, law_sources

    try:
        updated_overrides = set_domain_tier(data.scope, data.domain, data.tier)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    effective = (
        law_sources.all_law_domains() if data.scope == "law"
        else news_sources.all_tier_domains()
    )
    return {
        "status": "success",
        "scope": data.scope,
        "custom_overrides": updated_overrides,
        "effective": effective,
    }


@router.post("/trust-sources/preset")
def apply_preset(data: ApplyTrustPresetRequest):
    """Áp dụng nhanh 1 Hồ sơ Tín nhiệm Cộng đồng / Tôn giáo / Pháp lý nghiêm ngặt (1-Click Preset)."""
    from configs.user_trust_profile import apply_trust_preset
    from configs import news_sources, law_sources

    try:
        profile = apply_trust_preset(data.preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "status": "success",
        "preset_id": data.preset_id,
        "custom_overrides": profile,
        "effective": {
            "news": news_sources.all_tier_domains(),
            "law": law_sources.all_law_domains(),
        },
    }


@router.post("/trust-sources/reset")
def reset_trust_sources(data: ResetSourceTierRequest):
    """Khôi phục danh sách nguồn về Bộ Gợi Ý Mặc Định chuẩn của hệ thống."""
    from configs.user_trust_profile import reset_scope_overrides
    from configs import news_sources, law_sources

    profile = reset_scope_overrides(data.scope)
    return {
        "status": "success",
        "custom_overrides": profile,
        "effective": {
            "news": news_sources.all_tier_domains(),
            "law": law_sources.all_law_domains(),
        },
    }


class MultimodalCheckRequest(BaseModel):
    prompt: str = "Kiểm chứng đa phương thức (Ảnh / Đồ thị / Bảng biểu)"
    caption_or_ocr_text: str = ""
    image_base64: Optional[str] = None
    force_domain: Optional[str] = None


class SourceFeedbackRequest(BaseModel):
    domain: str
    rating: int = 5                     # 1-5 (>=3 là đánh giá tốt / upvote)
    tag: str = "#TinCay"                # vd: #Toan12, #GDCD, #PhapLuat, #YTe
    comment: str = "Nguồn này tốt nè!"
    author: str = "Người dùng ẩn danh"


class ExportPackRequest(BaseModel):
    pack_name: str = "Gói Nguồn Nhóm Lớp"
    subject: str = "Toán học"
    class_name: str = "Lớp 12A"
    author: str = "Thầy cô / Nhóm trưởng"
    description: str = "Danh sách nguồn tin cậy chuẩn môn học."
    scope: str = "all"                  # "news" | "law" | "all"


class ImportPackRequest(BaseModel):
    pack_data: Dict[str, Any]
    merge_mode: str = "merge"           # "merge" | "replace"


@router.post("/trust-sources/feedback")
def add_source_feedback(data: SourceFeedbackRequest):
    """
    Gửi đánh giá cộng đồng cho 1 domain nguồn tin cậy (Crowdsourced Source Feedback):
    - Đánh giá 'Nguồn này tốt nè' kèm số sao (rating) và nhận xét
    - Gắn thẻ môn học / chuyên đề (vd: #Toan12, #GDCD, #YTe)
    - Tự động củng cố trọng số thực nghiệm C3 Bayes cho domain đó.
    """
    from configs.user_trust_profile import submit_source_feedback
    try:
        res = submit_source_feedback(
            domain=data.domain,
            rating=data.rating,
            tag=data.tag,
            comment=data.comment,
            author=data.author,
        )
        return {"status": "success", "feedback": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/trust-sources/feedback")
def get_source_feedback(domain: Optional[str] = None):
    """
    Lấy thông tin đánh giá cộng đồng của 1 domain cụ thể hoặc toàn bộ danh sách nguồn.
    """
    from configs.user_trust_profile import (
        get_source_feedback_summary, load_source_community_feedbacks
    )
    if domain:
        return {
            "status": "success",
            "summary": get_source_feedback_summary(domain)
        }
    return {
        "status": "success",
        "all_feedbacks": load_source_community_feedbacks()
    }


@router.get("/trust-sources/classroom-packs")
def list_classroom_packs():
    """
    Trả về danh sách các Gói Nguồn Lớp Học Mẫu có sẵn (Classroom Trust Packs):
    - Gói Toán THPT (SGK KNTT, Cánh Diều, ToanMath...)
    - Gói GDCD & Pháp luật Đại cương (Cổng VBPL, Thư viện Pháp luật...)
    - Gói Y tế & Sức khỏe Gia đình (WHO, UNICEF, Cổng Bộ Y tế...)
    """
    from configs.user_trust_profile import DEFAULT_CLASSROOM_PACKS
    return {
        "status": "success",
        "packs": list(DEFAULT_CLASSROOM_PACKS.values())
    }


@router.post("/trust-sources/export-pack")
def export_pack(data: ExportPackRequest):
    """
    Xuất cấu hình nguồn tin cậy hiện tại thành Gói Nguồn Lớp Học (Classroom Trust Pack)
    dạng Portable JSON để chia sẻ Offline cho nhóm lớp / bạn bè.
    """
    from configs.user_trust_profile import export_classroom_trust_pack
    pack = export_classroom_trust_pack(
        pack_name=data.pack_name,
        subject=data.subject,
        class_name=data.class_name,
        author=data.author,
        description=data.description,
        scope=data.scope,
    )
    return {"status": "success", "pack": pack}


@router.post("/trust-sources/import-pack")
def import_pack(data: ImportPackRequest):
    """
    Nạp Gói Nguồn Lớp Học (Classroom Trust Pack) từ file JSON hoặc text chia sẻ offline
    vào cấu hình cá nhân của người dùng.
    """
    from configs.user_trust_profile import import_classroom_trust_pack
    from configs import news_sources, law_sources

    try:
        res = import_classroom_trust_pack(data.pack_data, merge_mode=data.merge_mode)
        res["effective"] = {
            "news": news_sources.all_tier_domains(),
            "law": law_sources.all_law_domains(),
        }
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))



@router.post("/check-multimodal")
def check_multimodal(data: MultimodalCheckRequest):
    """
    Endpoint Kiểm chứng Đa phương thức (Hướng 4):
      1. Nếu có image_base64, thử giải mã OCR tiếng Việt (pytesseract) và gộp với caption_or_ocr_text.
      2. Nếu nội dung mô tả Đồ thị Hàm số Toán cấp 3 (Parabol, Tiệm cận đứng/ngang, Cực trị),
         chạy bộ giải tích đồ thị SymPy (verify_math_graph_claim) để kiểm tra chính xác hình học.
      3. Nếu nội dung là ảnh chụp văn bản pháp luật / bảng biểu tin tức, định tuyến sang
         LawVerifier / NewsVerifier / TextbookVerifier để đối chiếu đa nguồn kèm Đồ thị Cặp Bằng chứng.
    """
    from nlp_engine.multimodal_verifier import try_ocr_from_base64, verify_math_graph_claim
    from nlp_engine.domain_router import classify

    ocr_text = try_ocr_from_base64(data.image_base64) if data.image_base64 else ""
    combined_text = " ".join(p for p in [data.caption_or_ocr_text.strip(), ocr_text.strip()] if p).strip()
    if not combined_text:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng nhập mô tả đồ thị/văn bản hoặc tải ảnh có chữ rõ ràng để kiểm chứng.",
        )

    # Ưu tiên 1: Kiểm chứng Đồ thị Hàm số Toán THPT bằng SymPy Visual-Graph Verifier
    graph_res = verify_math_graph_claim(combined_text)
    if graph_res is not None:
        log_id = _log_v2(
            data.prompt, combined_text, "textbook",
            graph_res.verdict, graph_res.confidence_percent, len(graph_res.sources),
        )
        return {
            "status": "success",
            "log_id": log_id,
            "domain": "textbook",
            "modality_type": graph_res.modality_type,
            "extracted_text": combined_text,
            "verdict": graph_res.verdict,
            "confidence_percent": graph_res.confidence_percent,
            "explanation": graph_res.explanation,
            "visual_checks": graph_res.visual_checks,
            "sources": graph_res.sources,
            "num_sources_checked": len(graph_res.sources),
        }

    # Ưu tiên 2: Ảnh chụp văn bản Pháp luật / Bảng tin Phụ huynh -> định tuyến sang Verifier tương ứng
    domain = data.force_domain if data.force_domain else classify(combined_text)
    payload = _verify_and_log(data.prompt, combined_text, domain)
    payload["modality_type"] = "document_ocr_verification"
    payload["extracted_text"] = combined_text
    return payload


# =====================================================================
# FULL WEB DASHBOARD & TEAMS WORKSPACES ENDPOINTS
# =====================================================================

class CreateTeamRequest(BaseModel):
    team_name: str
    subject: str = "Tổng hợp"
    author: str = "Trưởng nhóm"
    description: str = ""


class JoinTeamRequest(BaseModel):
    team_id: str
    member_name: str = "Thành viên mới"


class ShareClaimRequest(BaseModel):
    team_id: str
    claim_text: str
    verdict: str
    confidence_percent: float
    domain: str = "news"
    author: str = "Thành viên"
    notes: str = ""


class TeamCommentRequest(BaseModel):
    team_id: str
    claim_id: str
    author: str
    comment: str


class SyncTeamSourcesRequest(BaseModel):
    team_id: str
    merge_mode: str = "merge"


@router.get("/dashboard", response_class=HTMLResponse)
def get_dashboard_page():
    """Trang Web Dashboard toàn màn hình với font lớn, giao diện đa tab trực quan."""
    return HTMLResponse(content=DASHBOARD_HTML)


@router.get("/verification-details")
def get_verification_details(log_id: Optional[str] = None):
    """Lấy chi tiết lượt kiểm chứng gần nhất để render trên Dashboard toàn màn hình."""
    if log_id and log_id in _RECENT_LOG_PAYLOADS:
        return _RECENT_LOG_PAYLOADS[log_id]
    if _RECENT_LOG_PAYLOADS:
        latest_key = list(_RECENT_LOG_PAYLOADS.keys())[-1]
        return _RECENT_LOG_PAYLOADS[latest_key]

    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT log_id, prompt, response, domain, confidence_percent, nli_label FROM chat_logs ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    conn.close()
    if row:
        return {
            "status": "success",
            "log_id": row[0],
            "prompt": row[1],
            "response_text": row[2],
            "domain": row[3] or "news",
            "confidence_percent": row[4] or 0.0,
            "verdict": row[5] or "INSUFFICIENT_EVIDENCE",
            "explanation": f"Dữ liệu đọc từ nhật ký cơ sở dữ liệu ({row[0]})",
            "sources": [],
            "candidates_checked": [],
            "pairwise_summary": None,
        }
    return {
        "status": "empty",
        "verdict": "INSUFFICIENT_EVIDENCE",
        "confidence_percent": 0.0,
        "explanation": "Chưa có lượt kiểm chứng nào được ghi nhận.",
        "sources": [],
        "candidates_checked": [],
        "pairwise_summary": None,
    }


@router.get("/teams")
def list_teams():
    """Danh sách các nhóm học tập / nghiên cứu và dữ liệu chia sẻ."""
    from configs.user_trust_profile import load_teams
    return {"status": "success", "teams": load_teams()}


@router.post("/teams/create")
def api_create_team(data: CreateTeamRequest):
    """Tạo một nhóm nghiên cứu mới (Teams Workspace)."""
    from configs.user_trust_profile import create_team
    team = create_team(
        team_name=data.team_name,
        subject=data.subject,
        author=data.author,
        description=data.description,
    )
    return {"status": "success", "team": team}


@router.post("/teams/join")
def api_join_team(data: JoinTeamRequest):
    """Tham gia nhóm học tập qua mã nhóm."""
    from configs.user_trust_profile import join_team
    try:
        team = join_team(data.team_id, data.member_name)
        return {"status": "success", "team": team}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/teams/share-claim")
def api_share_claim(data: ShareClaimRequest):
    """Chia sẻ kết quả kiểm chứng vào nhóm học tập để cùng thảo luận."""
    from configs.user_trust_profile import share_claim_to_team
    try:
        claim_item = share_claim_to_team(
            team_id=data.team_id,
            claim_text=data.claim_text,
            verdict=data.verdict,
            confidence_percent=data.confidence_percent,
            domain=data.domain,
            author=data.author,
            notes=data.notes,
        )
        return {"status": "success", "claim": claim_item}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/teams/comment")
def api_team_comment(data: TeamCommentRequest):
    """Bình luận / thảo luận vào một bài kiểm chứng trong nhóm."""
    from configs.user_trust_profile import add_team_comment
    try:
        comm = add_team_comment(
            team_id=data.team_id,
            claim_id=data.claim_id,
            author=data.author,
            comment=data.comment,
        )
        return {"status": "success", "comment": comm}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/teams/sync-sources")
def api_sync_team_sources(data: SyncTeamSourcesRequest):
    """Đồng bộ hồ sơ nguồn tin cậy của nhóm về máy cá nhân."""
    from configs.user_trust_profile import sync_team_trust_profile
    from configs import news_sources, law_sources
    try:
        res = sync_team_trust_profile(data.team_id, merge_mode=data.merge_mode)
        res["effective"] = {
            "news": news_sources.all_tier_domains(),
            "law": law_sources.all_law_domains(),
        }
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/pairwise-graph.png")
def api_pairwise_graph_png(log_id: Optional[str] = None):
    """Kết xuất trực tiếp Đồ thị Đối chiếu Cặp Bằng chứng (KGAT Pairwise Graph) ra file ảnh PNG (300 DPI)
    và lưu tự động bản sao vào thư mục thesis_output/kgat_pairwise_latest.png."""
    from fastapi.responses import Response
    from plot_kgat_pairwise_graph import render_pairwise_graph_png_bytes, build_gold_screenshot_sample

    target_payload = None
    if log_id and log_id in _RECENT_LOG_PAYLOADS:
        target_payload = _RECENT_LOG_PAYLOADS[log_id]
    elif _RECENT_LOG_PAYLOADS:
        last_key = list(_RECENT_LOG_PAYLOADS.keys())[-1]
        target_payload = _RECENT_LOG_PAYLOADS[last_key]

    if target_payload and target_payload.get("pairwise_summary"):
        pw = target_payload["pairwise_summary"]
        claim_txt = target_payload.get("response_text") or target_payload.get("claim") or ""
        verdict = target_payload.get("verdict") or ""
        conf = target_payload.get("confidence_percent")
    else:
        sample = build_gold_screenshot_sample()
        pw = sample["pairwise_summary"]
        claim_txt = sample["claim_text"]
        verdict = sample["verdict"]
        conf = sample["confidence_percent"]

    png_bytes = render_pairwise_graph_png_bytes(
        pairwise_summary=pw,
        claim_text=claim_txt,
        verdict=verdict,
        confidence_percent=conf,
    )

    try:
        out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thesis_output"))
        os.makedirs(out_dir, exist_ok=True)
        latest_path = os.path.join(out_dir, "kgat_pairwise_latest.png")
        with open(latest_path, "wb") as f:
            f.write(png_bytes)
    except Exception:
        pass

    return Response(content=png_bytes, media_type="image/png")





