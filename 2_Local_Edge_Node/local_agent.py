"""
Local Edge Node - FastAPI Verification Server (Port 8000)
=========================================================
Đề tài Luận văn: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"
Máy chủ điều phối trung tâm cho:
  - Trụ cột 1: NewsVerifier (TSCV) & LawVerifier (Case Studies: Pháp luật & Tin tức Phụ huynh)
  - Trụ cột 2: TextbookVerifier (CGV - Toán THPT Lớp 10-12 & Live Computational Proof Engine SymPy CAS)
  - Hệ sinh thái Bổ trợ: Microsoft-like Group Domain Hub (.domainpack sharing & SHA-256 verification)

Endpoints chính:
  POST /check-text-v2     → Kiểm chứng đa nguồn phân rã theo miền (v2 router)
  GET  /dashboard         → Giao diện Web Dashboard & Không gian Nhóm (Domain Hub)
  POST /submit-feedback   → Cập nhật trọng số nguồn Bayes C3 trực tuyến từ phản hồi HITL
  POST /add-fact          → Thêm sự thật nguyên tử vào kho tri thức cục bộ
  GET  /stats             → Thống kê tổng quan
  GET  /health            → Kiểm tra trạng thái máy chủ
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import threading
import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import sqlite3
import uuid
from datetime import datetime

from configs.config import (
    LOCAL_AGENT_HOST, LOCAL_AGENT_PORT,
    DB_FILE, RETRIEVAL_TOP_K,
    FACT_CONTRADICTION_THRESHOLD,
    FEEDBACK_TRIGGER_THRESHOLD,
    UNCERTAINTY_LOW_THRESHOLD,
    UNCERTAINTY_HIGH_THRESHOLD,
)
from nlp_engine.retriever import AtomicFactRetriever
from verify_v2_router import router as verify_v2_router  # /check-text-v2, /check-more, /add-textbook-passage

# ============================================================
# 1. KHỞI TẠO CÁC MODULE
# ============================================================

DB_PATH = os.path.join(os.path.dirname(__file__), DB_FILE)

# 100% Deterministic & Symbolic Architecture - loại bỏ NLI runtime khởi động nặng nề
retriever = AtomicFactRetriever(DB_PATH)

# ============================================================
# HITL: feedback counter + training auto-trigger
# ============================================================

_feedback_counter = 0
_training_lock    = threading.Lock()

def _compute_confidence_level(score: float) -> str:
    """
    Active Learning: phân loại độ chắc chắn của prediction.
    Vùng 'uncertain' = model không chắc → feedback từ user có giá trị nhất.
    """
    if UNCERTAINTY_LOW_THRESHOLD <= score <= UNCERTAINTY_HIGH_THRESHOLD:
        return "uncertain"
    elif score > UNCERTAINTY_HIGH_THRESHOLD:
        return "high_hall"
    else:
        return "high_safe"

def _trigger_training_background():
    """
    Đồng bộ hóa hồ sơ trọng số nguồn Bayes C3 & gói tri thức Domain Hub khi đạt ngưỡng phản hồi HITL.
    """
    try:
        from configs.user_trust_profile import load_empirical_c3_deltas
        deltas = load_empirical_c3_deltas()
        print(f"✅ [HITL] Đã đạt mốc phản hồi — cập nhật trực tuyến {len(deltas)} hồ sơ trọng số Bayes C3 & Domain Hub hoàn tất.")
    except Exception as exc:
        print(f"⚠️ [HITL] Lỗi đồng bộ hồ sơ Bayes C3: {exc}")

# ============================================================
# 2. KHỞI TẠO DATABASE
# ============================================================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS chat_logs (
            log_id            TEXT PRIMARY KEY,
            prompt            TEXT,
            response          TEXT,
            ai_predicted_fake BOOLEAN,
            contradiction_score REAL,
            nli_label         TEXT,
            augmented_prompt  TEXT,
            user_feedback     TEXT DEFAULT "pending",
            timestamp         DATETIME,
            domain            TEXT,
            num_sources_checked INTEGER,
            confidence_percent REAL
        )
    ''')
    # DB cũ (tạo trước khi có v2) thiếu 3 cột cuối mà _log_v2() INSERT -> thêm nếu thiếu
    # (idempotent, cùng kết quả với migrate_db.py cho bảng chat_logs).
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(chat_logs)")}
    for col, coltype in (("domain", "TEXT"),
                         ("num_sources_checked", "INTEGER"),
                         ("confidence_percent", "REAL")):
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE chat_logs ADD COLUMN {col} {coltype}")
    conn.commit()
    conn.close()
    print("✅ Local Database initialized.")

init_db()

# ============================================================
# 3. FASTAPI APP
# ============================================================

async def _refresh_news():
    from nlp_engine.news_feed import refresh
    while True:
        try:
            status = await asyncio.to_thread(refresh)
            logging.getLogger("uvicorn.error").info("RSS refresh %s", status)
        except Exception:
            logging.getLogger("uvicorn.error").exception("RSS refresh failed, retaining previous snapshot")
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app):
    enabled = os.getenv("DD_MSV_RSS_REFRESH", "1") == "1"
    task = asyncio.create_task(_refresh_news()) if enabled else None
    try:
        yield
    finally:
        if task:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(
    lifespan=lifespan,
    title="Domain-Decomposed Multi-Source Verification Node (DD-MSV)",
    description="Edge Verification Node for LLM Hallucination Detection",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_private_network_access_headers(request: Request, call_next):
    """Hỗ trợ Chrome Private Network Access (CORS-RFC1918 / PNA) khi gọi từ HTTPS (chatgpt.com, gemini.google.com) về localhost/127.0.0.1."""
    if request.method == "OPTIONS":
        resp = Response(status_code=200)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "*"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp

    response = await call_next(request)
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

app.include_router(verify_v2_router)  # them /check-text-v2, /check-more, /add-textbook-passage

# ============================================================
# 4. SCHEMAS
# ============================================================

class ChatLog(BaseModel):
    prompt: str
    response: str

class Feedback(BaseModel):
    log_id: str
    feedback: str  # 'true_positive' | 'false_positive'

class NewFact(BaseModel):
    fact_text: str
    source: str = "user"

# ============================================================
# 5. ENDPOINTS
# ============================================================

@app.post("/check-text")
def check_hallucination(data: ChatLog):
    """
    Pipeline kiểm tra Hallucination v1 (backward-compatible).
    Đã được đồng bộ với _verify_other_domain để đảm bảo cùng chuẩn ngưỡng an toàn.
    """
    from verify_v2_router import _verify_other_domain, _log_v2
    print(f"\n🕵️  Checking: {data.response[:80]}...")
    
    res = _verify_other_domain(data.prompt, data.response)
    is_fake = res["verdict"] == "CONFIRMED_FALSE"
    score = res["confidence_percent"] / 100.0
    confidence_level = _compute_confidence_level(score)

    augmented_prompt = ""
    retrieved_facts = retriever.retrieve(data.response, top_k=RETRIEVAL_TOP_K)
    if retrieved_facts and (is_fake or confidence_level == "uncertain"):
        augmented_prompt = retriever.build_augmented_prompt(
            original_prompt=data.prompt,
            query=data.response,
            top_k=RETRIEVAL_TOP_K
        )

    log_id = _log_v2(
        data.prompt, data.response, "other",
        res["verdict"], res["confidence_percent"], res["num_sources_checked"],
        augmented_prompt=augmented_prompt
    )

    return {
        "status": "success",
        "log_id": log_id,
        "is_hallucination": is_fake,
        "contradiction_score": score,
        "nli_label": res["verdict"],
        "confidence_level": confidence_level,
        "message": "⚠️ Hallucination detected!" if is_fake else "✅ Response appears safe.",
        "rag_facts": [{"text": t, "score": s} for t, s in retrieved_facts],
        "augmented_prompt": augmented_prompt if augmented_prompt else None,
        "explanation": res["explanation"]
    }


@app.post("/submit-feedback")
def submit_feedback(data: Feedback):
    """
    HITL: User xác nhận kết quả NLI đúng hay sai.

    4 loại feedback (tương ứng 4 ô trong confusion matrix):
      true_positive  → model nói hall, user xác nhận đúng  (TP)
      false_positive → model nói hall, user bảo sai         (FP) — correction
      true_negative  → model nói safe, user xác nhận đúng  (TN)
      false_negative → model nói safe, user bảo sai         (FN) — correction

    Correction samples (FP + FN) sẽ được oversample khi training.
    Sau FEEDBACK_TRIGGER_THRESHOLD feedbacks → tự kích hoạt FL training (background).
    """
    global _feedback_counter

    valid_labels = {"true_positive", "false_positive", "true_negative", "false_negative", "pending"}
    if data.feedback not in valid_labels:
        raise HTTPException(status_code=400, detail=f"Invalid feedback. Use: {valid_labels}")

    training_triggered = False
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "UPDATE chat_logs SET user_feedback = ? WHERE log_id = ?",
        (data.feedback, data.log_id)
    )
    conn.commit()

    if data.feedback != "pending":
        with _training_lock:
            # Tính số feedback đã tích lũy từ database (không sợ mất khi tắt server)
            total_labeled = conn.execute(
                "SELECT COUNT(*) FROM chat_logs WHERE user_feedback != 'pending'"
            ).fetchone()[0]
            # Nếu vừa cán mốc bội số của FEEDBACK_TRIGGER_THRESHOLD -> kích hoạt train
            if total_labeled > 0 and (total_labeled % FEEDBACK_TRIGGER_THRESHOLD == 0):
                training_triggered = True

        if training_triggered:
            threading.Thread(target=_trigger_training_background, daemon=True).start()

    # Tính số slot còn lại đến lần training kế tiếp
    current_buffer = total_labeled % FEEDBACK_TRIGGER_THRESHOLD if data.feedback != "pending" else 0
    remaining = (FEEDBACK_TRIGGER_THRESHOLD - current_buffer) if current_buffer != 0 else FEEDBACK_TRIGGER_THRESHOLD
    conn.close()

    # Cập nhật Online Bayesian Track Record (C3) cho các nguồn báo chí/pháp luật tham gia
    c3_update = {"updated_domains": 0, "details": []}
    if data.feedback != "pending":
        try:
            from verify_v2_router import update_c3_from_user_feedback
            c3_update = update_c3_from_user_feedback(data.log_id, data.feedback)
        except Exception as exc:
            print(f"⚠️  [C3-Update] Lỗi cập nhật C3: {exc}")

    print(f"👤 Feedback: {data.feedback} | log={data.log_id[:8]}... | "
          f"buffer={current_buffer}/{FEEDBACK_TRIGGER_THRESHOLD} | training={training_triggered} | "
          f"c3_domains={c3_update.get('updated_domains', 0)}")

    return {
        "status": "success",
        "message": "🔥 Training FL đã kích hoạt!" if training_triggered else "Feedback saved.",
        "training_triggered": training_triggered,
        "feedbacks_until_training": remaining,
        "c3_bayesian_update": c3_update,
    }


@app.get("/feedback-status")
def feedback_status():
    """Xem trạng thái feedback buffer hiện tại trực tiếp từ SQLite."""
    conn = sqlite3.connect(DB_PATH)
    corrections = conn.execute(
        "SELECT COUNT(*) FROM chat_logs WHERE user_feedback IN ('false_positive','false_negative')"
    ).fetchone()[0]
    total_labeled = conn.execute(
        "SELECT COUNT(*) FROM chat_logs WHERE user_feedback != 'pending'"
    ).fetchone()[0]
    conn.close()

    current_buffer = total_labeled % FEEDBACK_TRIGGER_THRESHOLD
    remaining = (FEEDBACK_TRIGGER_THRESHOLD - current_buffer) if current_buffer != 0 else FEEDBACK_TRIGGER_THRESHOLD

    return {
        "feedback_buffer": current_buffer,
        "threshold": FEEDBACK_TRIGGER_THRESHOLD,
        "feedbacks_until_training": remaining,
        "total_labeled": total_labeled,
        "total_corrections": corrections,
        "correction_rate": round(corrections / max(total_labeled, 1), 4),
    }


@app.post("/add-fact")
def add_atomic_fact(data: NewFact):
    """Thêm một sự thật đã xác minh vào kho RAG cục bộ."""
    if len(data.fact_text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Fact quá ngắn (tối thiểu 10 ký tự).")

    fact_id = retriever.add_fact(data.fact_text, source=data.source)
    return {
        "status": "success",
        "fact_id": fact_id,
        "total_facts": retriever.count_facts(),
        "message": f"Fact đã được thêm vào kho tri thức (ID={fact_id})."
    }


@app.get("/stats")
def get_stats():
    """Thống kê tổng quan để hiển thị trên Chrome Extension."""
    conn = sqlite3.connect(DB_PATH)
    total_logs = conn.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0]
    labeled    = conn.execute("SELECT COUNT(*) FROM chat_logs WHERE user_feedback != 'pending'").fetchone()[0]
    tp         = conn.execute("SELECT COUNT(*) FROM chat_logs WHERE user_feedback='true_positive'").fetchone()[0]
    fp         = conn.execute("SELECT COUNT(*) FROM chat_logs WHERE user_feedback='false_positive'").fetchone()[0]
    conn.close()

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None

    return {
        "total_logs": total_logs,
        "labeled": labeled,
        "pending": total_logs - labeled,
        "true_positives": tp,
        "false_positives": fp,
        "precision": precision,
        "total_facts_in_rag": retriever.count_facts(),
    }


@app.get("/health")
def health():
    return {"status": "alive", "port": LOCAL_AGENT_PORT}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


# ============================================================
# 6. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    print("🚀 Trạm kiểm soát (Local Edge Node) đang chạy tại: http://localhost:8000")
    uvicorn.run(app, host=LOCAL_AGENT_HOST, port=LOCAL_AGENT_PORT)
