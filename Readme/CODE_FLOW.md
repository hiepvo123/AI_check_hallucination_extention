# C-FedRAG: Luồng Hoạt Động Chi Tiết (Code Flow)

> **Hệ thống:** Phát hiện và tự phục hồi AI Hallucination bằng Federated Learning + LoRA  
> **Papers:** C-FedRAG (2024), FedProx (2020), ILoRA (2025), Hallucination-aware Opt. (2024)

---

## 1. Cấu Trúc Thư Mục Đầy Đủ

```
FL_basic/
│
├── 1_Frontend_Extension/          ← Lính trinh sát (Chrome Extension)
│   ├── manifest.json              # Khai báo quyền, content scripts
│   ├── content.js                 # DOM injection, UI, gọi Local API
│   └── styles.css                 # UI styling (Catppuccin dark theme)
│
├── 2_Local_Edge_Node/             ← Trạm kiểm soát (Port 8000)
│   ├── local_agent.py             # FastAPI: điều phối Detector + RAG
│   ├── local_database.db          # SQLite: chat_logs + atomic_facts
│   ├── client_training.py         # LoRA local training (FedProx + ILoRA)
│   ├── nlp_engine/
│   │   ├── __init__.py
│   │   ├── detector.py            # NLI cross-encoder hallucination detection
│   │   └── retriever.py           # RAG: vector search trong SQLite
│   └── secure_vault/
│       └── __init__.py            # AES-256 Confidential Computing simulation
│
├── 3_Global_Server/               ← Nhạc trưởng (Port 8001)
│   ├── server_brain.py            # FedProx + ILoRA QR aggregation
│   └── global_storage/            # Checkpoint global model mỗi FL round
│       └── global_v{N}.json
│
└── configs/
    └── config.py                  # Tất cả hyperparameters tập trung
```

---

## 2. Ba Luồng Hoạt Động Chính

### LUỒNG A — Real-time Hallucination Detection (Thời gian thực)

```
User dùng ChatGPT
       │
       ▼
[Chrome Extension - content.js]
  Bôi đen câu trả lời AI → click "Check Hallucination"
       │
       │  POST /check-text
       │  { prompt: "...", response: "..." }
       ▼
[local_agent.py - Port 8000]
       │
       ├──► [nlp_engine/detector.py]
       │       HallucinationDetector.detect(prompt, response)
       │       ┌─────────────────────────────────────────┐
       │       │  NLI Cross-Encoder (MiniLM2)            │
       │       │  Premise   = prompt (câu hỏi)           │
       │       │  Hypothesis = response (AI trả lời)     │
       │       │  Scores: [CONTRADICTION, ENTAILMENT,    │
       │       │           NEUTRAL]                      │
       │       │  is_fake = contradiction_score ≥ 0.5    │
       │       └─────────────────────────────────────────┘
       │       → (is_fake=True, score=0.87, label="CONTRADICTION")
       │
       ├──► [nlp_engine/retriever.py]  ← chỉ khi is_fake=True
       │       AtomicFactRetriever.retrieve(response, top_k=3)
       │       ┌─────────────────────────────────────────┐
       │       │  1. Embed query → vector 384-dim        │
       │       │     (all-MiniLM-L6-v2)                  │
       │       │  2. Cosine similarity với tất cả facts  │
       │       │     trong bảng atomic_facts (SQLite)    │
       │       │  3. Trả top-3 facts tương đồng nhất     │
       │       └─────────────────────────────────────────┘
       │       → [(fact1, 0.91), (fact2, 0.84), (fact3, 0.77)]
       │
       ├──► Build Augmented Prompt (RAG Augmentation)
       │       "Câu hỏi gốc + [Verified Facts] + Hãy sửa câu trả lời"
       │
       ├──► Lưu vào SQLite (chat_logs)
       │       log_id, prompt, response, is_fake, score, label,
       │       augmented_prompt, user_feedback="pending", timestamp
       │
       ▼
[Chrome Extension - content.js]
  Hiển thị Panel kết quả:
  • Score bar màu đỏ/cam/xanh
  • NLI Label + Contradiction Score
  • RAG Facts từ local DB
  • Augmented Prompt → user copy vào ChatGPT để AI tự sửa
  • Nút phản hồi: "Bắt chuẩn" / "Bắt sai"
```

---

### LUỒNG B — Federated Learning (Ban đêm / On-demand)

```
[client_training.py] chạy độc lập (python client_training.py)
       │
       ├── Step 1: Lấy dữ liệu đã gán nhãn từ SQLite
       │     SELECT response, user_feedback FROM chat_logs
       │     WHERE user_feedback != 'pending'
       │
       ├── Step 2: GET /get-global-weights ← từ 3_Global_Server
       │     Tải LoRA global weights (80 params) về
       │
       ├── Step 3: Khởi tạo LoRA_Module
       │     ┌────────────────────────────────────────────┐
       │     │  ILoRA QR-based Initialization             │
       │     │  raw = randn(in=10, rank=4)                │
       │     │  Q, R = qr(raw)   # Q: orthonormal basis  │
       │     │  lora_A = Q.T     # (4×10) aligned init    │
       │     │  lora_B = zeros   # (10×4) như LoRA gốc   │
       │     └────────────────────────────────────────────┘
       │
       ├── Step 4: Local Training (FedProx objective)
       │     ┌────────────────────────────────────────────┐
       │     │  For each epoch (5 epochs):                │
       │     │    For each (text, label) in data:         │
       │     │      task_loss = BCE(model(x), target)     │
       │     │      prox_loss = (mu/2)||w - w_global||²   │
       │     │      loss = task_loss + prox_loss          │
       │     │      AdamW.step()                          │
       │     │                                            │
       │     │  Proximal term (mu=0.01):                  │
       │     │  Giữ local model không trôi dạt khỏi       │
       │     │  global model → xử lý non-IID data         │
       │     └────────────────────────────────────────────┘
       │
       ├── Step 5: Extract LoRA Weights
       │     lora_A.flatten() + lora_B.flatten() → 80 floats
       │
       ├── Step 6: Mã hóa (SecureVault)
       │     AES-128-CBC+HMAC encrypt (Confidential Computing)
       │     → Server không thể đọc raw data, chỉ aggregate
       │
       └── Step 7: POST /submit-weights → 3_Global_Server
             { client_id, num_samples, weights, loss, rank }
```

---

### LUỒNG C — Global Aggregation (FedProx + ILoRA)

```
[3_Global_Server/server_brain.py - Port 8001]
       │
       │  Nhận WeightUpdate từ client
       │
       ├── Kiểm tra: client_updates >= MIN_CLIENTS (2)?
       │     → Nếu chưa đủ: return "waiting..."
       │
       └── Đủ clients → Aggregation
             ┌──────────────────────────────────────────────┐
             │  ILoRA Concatenated QR Aggregation:          │
             │                                              │
             │  1. Tách A matrix từ mỗi client:             │
             │     A1=(4×10), A2=(4×10), ...                │
             │                                              │
             │  2. Concatenate: A_cat = [A1; A2; ...]       │
             │     shape: (K*rank × in) = (8×10) nếu K=2   │
             │                                              │
             │  3. QR decomposition:                        │
             │     A_cat = Q @ R                            │
             │     Q: (8×10) orthonormal columns            │
             │                                              │
             │  4. Global A = Q[:rank, :] = Q[:4, :]        │
             │     → (4×10) orthonormal global basis        │
             │                                              │
             │  5. Global B = FedAvg(B_1...B_K):            │
             │     weighted average bình thường             │
             │                                              │
             │  Ưu điểm vs FedAvg:                          │
             │  ✓ Xử lý rank heterogeneity                  │
             │  ✓ Bảo tồn subspace information              │
             │  ✓ Ổn định hơn khi non-IID data              │
             └──────────────────────────────────────────────┘
             │
             ├── Lưu global_v{N}.json vào global_storage/
             └── Clear client_updates → chuẩn bị round tiếp
```

---

## 3. Sơ Đồ Kiến Trúc Tổng Thể

```
┌─────────────────────────────────────────────────────────────┐
│                     NGƯỜI DÙNG                              │
│                   (Laptop của bạn)                          │
│                                                             │
│  ┌──────────────────┐       ┌──────────────────────────┐   │
│  │  Chrome Browser  │       │  2_Local_Edge_Node       │   │
│  │  ──────────────  │ HTTP  │  ──────────────────────  │   │
│  │  content.js      │──────►│  local_agent.py :8000    │   │
│  │  (UI Overlay)    │◄──────│  ┌──────────────────┐   │   │
│  │                  │       │  │  nlp_engine/     │   │   │
│  │  ChatGPT/Gemini  │       │  │  detector.py     │   │   │
│  │  response text   │       │  │  retriever.py    │   │   │
│  └──────────────────┘       │  └──────────────────┘   │   │
│                             │  ┌──────────────────┐   │   │
│                             │  │  secure_vault/   │   │   │
│                             │  │  AES-256 encrypt │   │   │
│                             │  └──────────────────┘   │   │
│                             │  ┌──────────────────┐   │   │
│                             │  │  local_database  │   │   │
│                             │  │  .db (SQLite)    │   │   │
│                             │  │  chat_logs       │   │   │
│                             │  │  atomic_facts    │   │   │
│                             │  └──────────────────┘   │   │
│                             └──────────────────────────┘   │
│                                        │                   │
│                             client_training.py             │
│                             (chạy ban đêm/on-demand)       │
└────────────────────────────────────────┼────────────────────┘
                                         │ HTTP POST /submit-weights
                                         │ (encrypted LoRA weights)
                                         ▼
┌────────────────────────────────────────────────────────────┐
│               3_Global_Server :8001                        │
│               ─────────────────                            │
│  server_brain.py                                           │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  FedProx + ILoRA QR Aggregation                      │  │
│  │  → global_storage/global_v{N}.json                   │  │
│  └──────────────────────────────────────────────────────┘  │
│               ▲ (cùng machine trong demo;                  │
│                 thực tế: server riêng/cloud)                │
└────────────────────────────────────────────────────────────┘
```

---

## 4. Chi Tiết Các File Quan Trọng

### `configs/config.py`
| Biến | Giá trị | Ý nghĩa |
|------|---------|---------|
| `NLI_MODEL_NAME` | `cross-encoder/nli-MiniLM2-L6-H768` | Model NLI nhẹ, chạy CPU |
| `HALLUCINATION_THRESHOLD` | `0.5` | Ngưỡng contradiction score |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Embedding cho RAG |
| `RETRIEVAL_TOP_K` | `3` | Số facts trả về khi RAG |
| `LORA_RANK` | `4` | Rank của ma trận A, B |
| `FED_PROX_MU` | `0.01` | Hệ số proximal term |
| `MIN_CLIENTS_TO_AGGREGATE` | `2` | Số client tối thiểu cho 1 round |
| `USE_QR_AGGREGATION` | `True` | Bật ILoRA QR aggregation |

---

### `nlp_engine/detector.py` — HallucinationDetector
```
detect(prompt, response)
  → NLI scores [contradiction, entailment, neutral]
  → softmax normalization
  → contradiction_score ≥ threshold → is_hallucination = True
  
detect_batch(pairs)
  → Batch inference cho nhiều cặp (hiệu quả hơn)
  
_heuristic_fallback(response)
  → Dùng khi chưa cài sentence-transformers
  → Đếm từ nghi ngờ: "chắc chắn", "100%", "definitely"...
```

### `nlp_engine/retriever.py` — AtomicFactRetriever
```
add_fact(text, source)
  → embed(text) → 384-dim vector
  → INSERT INTO atomic_facts (text, embedding_bytes)

retrieve(query, top_k=3)
  → embed(query) → query_vector
  → cosine_similarity(query_vec, each_fact_vec)
  → sort desc → top-k results

build_augmented_prompt(prompt, query)
  → retrieve(query) → format facts block
  → "[SYSTEM NOTE - Factual Context]" + facts + "Please revise..."
```

### `2_Local_Edge_Node/local_agent.py` — API Endpoints
| Endpoint | Method | Chức năng |
|----------|--------|-----------|
| `/check-text` | POST | Detect + RAG + Log |
| `/submit-feedback` | POST | User label → FL data |
| `/add-fact` | POST | Thêm fact vào RAG kho |
| `/stats` | GET | Precision, recall, counts |
| `/health` | GET | Server alive check |

### `client_training.py` — LoRA_Module
```python
# ILoRA QR Init (thay vì random):
raw = randn(in_features, rank)
Q, _ = qr(raw)
lora_A = Q.T  # orthonormal basis, aligned với clients khác

# FedProx Local Loss:
loss = BCE(predict, target) + (mu/2) * ||lora_weights - global_weights||²
```

### `3_Global_Server/server_brain.py` — Aggregation
```python
# ILoRA Concatenated QR:
A_cat = vstack([A1, A2, ..., AK])   # (K*rank, in_features)
Q, R  = qr(A_cat, mode='reduced')   # Q: orthonormal
global_A = Q[:rank, :]              # Global basis
global_B = fedavg(B_1...B_K)        # Weighted average
```

---

## 5. Hướng Dẫn Chạy

### Bước 1: Cài Dependencies
```bash
pip install fastapi uvicorn sentence-transformers torch numpy requests cryptography
```

### Bước 2: Khởi động Global Server
```bash
cd 3_Global_Server
python server_brain.py
# → http://localhost:8001
```

### Bước 3: Khởi động Local Agent
```bash
cd 2_Local_Edge_Node
python local_agent.py
# → http://localhost:8000
```

### Bước 4: Thêm Atomic Facts vào RAG
```bash
# Ví dụ thêm facts qua API:
curl -X POST http://localhost:8000/add-fact \
  -H "Content-Type: application/json" \
  -d '{"fact_text": "Hà Nội là thủ đô của Việt Nam từ năm 1010.", "source": "history_book"}'
```

### Bước 5: Cài Chrome Extension
1. Mở `chrome://extensions`
2. Developer mode → ON
3. "Load unpacked" → chọn thư mục `1_Frontend_Extension/`
4. Vào ChatGPT → bôi đen câu trả lời → bấm nút đỏ "Check Hallucination"

### Bước 6: Chạy FL Training (sau khi có đủ feedback)
```bash
cd 2_Local_Edge_Node
python client_training.py
```

---

## 6. Mapping Research Papers → Code

| Paper | Đóng góp chính | Implement trong |
|-------|---------------|-----------------|
| **C-FedRAG** (Addison, 2024) | Federated RAG + Confidential Computing | `retriever.py`, `secure_vault/`, `local_agent.py /check-text` |
| **FedProx** (Li, 2020) | Proximal term chống non-IID drift | `client_training.py:local_train()` proximal loss |
| **ILoRA** (Zhou, 2025) | QR init + QR aggregation + AdamW | `client_training.py:LoRA_Module.__init__()`, `server_brain.py:ilora_qr_aggregation()` |
| **Hallucination-aware** (Liu, 2024) | 3 loại hallucination, NLI detection | `detector.py`, types: Input/Fact/Context-conflicting |

---

## 7. Data Flow qua SQLite

```
chat_logs table:
  log_id (UUID) ← trả về cho Chrome Extension
  prompt        ← câu hỏi người dùng
  response      ← câu trả lời AI cần check
  ai_predicted_fake (BOOL) ← output của NLI detector
  contradiction_score (REAL) ← xác suất mâu thuẫn [0,1]
  nli_label (TEXT) ← CONTRADICTION / NEUTRAL / ENTAILMENT
  augmented_prompt (TEXT) ← RAG-augmented prompt để sửa AI
  user_feedback (TEXT) ← pending / true_positive / false_positive
  timestamp

atomic_facts table:
  fact_id (INT)   ← auto increment
  fact_text (TEXT) ← nội dung sự thật đã xác minh
  embedding (BLOB) ← float32 numpy bytes (384-dim)
  source (TEXT)   ← nguồn: manual / user / bulk / ...
  created_at
```

**Vòng lặp dữ liệu:**
```
ChatGPT response
    → chat_logs (pending)
    → User feedback → chat_logs (true_positive / false_positive)
    → client_training.py đọc labeled rows
    → LoRA fine-tune cục bộ
    → Gửi weights → Global Server aggregation
    → Global model tốt hơn → detector chính xác hơn → 🔄
```
