# C-FedRAG — Project Summary
> **Luận văn tốt nghiệp**: Hệ thống phát hiện Hallucination trong AI sử dụng Federated Learning + LoRA + RAG  
> **Cập nhật lần cuối**: 2026-05-23 (thêm FEVER seed, Email notifier)

---

## Mục lục
1. [Tổng quan hệ thống](#1-tổng-quan-hệ-thống)
2. [Kiến trúc 3 tầng](#2-kiến-trúc-3-tầng)
3. [Các file và vai trò](#3-các-file-và-vai-trò)
4. [Luồng hoạt động (Flow)](#4-luồng-hoạt-động-flow)
5. [Thuật toán & Papers](#5-thuật-toán--papers)
6. [Cấu hình hệ thống](#6-cấu-hình-hệ-thống)
7. [Cách chạy](#7-cách-chạy)
8. [Chứng minh AI cải thiện theo thời gian](#8-chứng-minh-ai-cải-thiện-theo-thời-gian)
9. [Những gì đã được xây dựng](#9-những-gì-đã-được-xây-dựng)

---

## 1. Tổng quan hệ thống

**C-FedRAG** (Confidential Federated Retrieval-Augmented Generation) là hệ thống:

- **Phát hiện hallucination** trong câu trả lời của ChatGPT/AI theo thời gian thực
- **Học cải thiện** qua phản hồi của người dùng (HITL — Human-in-the-Loop)
- **Bảo vệ dữ liệu** bằng Federated Learning — dữ liệu không rời khỏi máy người dùng
- **Gợi ý sửa chữa** bằng RAG — cung cấp Augmented Prompt để AI tự sửa câu trả lời

### Vấn đề giải quyết
> LLM (ChatGPT, Gemini, v.v.) thường **bịa đặt thông tin** (hallucinate) — trả lời sai sự thật một cách tự tin. Hệ thống này tự động phát hiện và giúp người dùng nhận ra + sửa các câu trả lời sai.

---

## 2. Kiến trúc 3 tầng

```
┌─────────────────────────────────────────────────────────────┐
│  TẦNG 1: Chrome Extension (Frontend)                        │
│  • Chạy trên trình duyệt người dùng                         │
│  • Inject UI panel vào trang ChatGPT                        │
│  • Gửi text bôi đen → Local API để kiểm tra                 │
│  • Hiển thị kết quả + Augmented Prompt + Feedback buttons   │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP (localhost:8000)
┌────────────────────────▼────────────────────────────────────┐
│  TẦNG 2: Local Edge Node (local_agent.py — FastAPI)         │
│  • NLI Detection: cross-encoder/nli-MiniLM2-L6-H768         │
│  • RAG Retrieval: sentence-transformers/all-MiniLM-L6-v2    │
│  • SQLite Database: lưu logs + atomic facts                  │
│  • HITL: nhận feedback → trigger FL training khi đủ 10      │
│  • SecureVault: mã hóa weights trước khi gửi lên server     │
└────────────────────────┬────────────────────────────────────┘
                         │ HTTP (localhost:8001)
┌────────────────────────▼────────────────────────────────────┐
│  TẦNG 3: Global Server (server_brain.py — FastAPI)          │
│  • Thu thập LoRA weights từ nhiều client                    │
│  • FedProx + ILoRA QR Aggregation                           │
│  • Phân phát global model cho round tiếp theo               │
│  • Lưu checkpoint global_v{round}.json                      │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Các file và vai trò

### 📁 `1_Frontend_Extension/`
| File | Vai trò |
|------|---------|
| `content.js` | Script chính inject vào trang web. Tạo UI panel, bắt sự kiện bôi đen, gọi API, hiển thị kết quả, nhận feedback |
| `styles.css` | CSS cho panel, score bar, feedback buttons, toast notifications |
| `manifest.json` | Chrome Extension config — permissions, content script injection |

### 📁 `2_Local_Edge_Node/`
| File | Vai trò |
|------|---------|
| `local_agent.py` | **FastAPI server** (port 8000). Endpoints: `/check-text`, `/submit-feedback`, `/add-fact`, `/stats`, `/health` |
| `client_training.py` | **FL Client**: Lấy data → Build training set (oversample corrections) → FedProx training → Gửi weights lên server |
| `nlp_engine/detector.py` | **NLI Detector**: Dùng cross-encoder MiniLM2 để classify CONTRADICTION/ENTAILMENT/NEUTRAL |
| `nlp_engine/retriever.py` | **RAG Retriever**: Embed facts bằng sentence-transformers, cosine similarity search, build augmented prompt |
| `secure_vault/__init__.py` | **Confidential Computing simulation**: AES encrypt/decrypt LoRA weights |

### 📁 `3_Global_Server/`
| File | Vai trò |
|------|---------|
| `server_brain.py` | **FedProx + ILoRA Server** (port 8001). Nhận weights, aggregation, lưu global model. **Tích hợp Email notification** |
| `email_notifier.py` | **Gmail SMTP notifier** — gửi email khi nhận weights / aggregation xong. Config qua `client_config.txt` |
| `telegram_notifier.py` | *(Phương án thay thế)* Telegram Bot notifier — không dùng mặc định |
| `global_storage/global_v*.json` | Checkpoint của global model sau mỗi FL round |

### 📁 `seed_data/`
| File | Vai trò |
|------|---------|
| `seed_facts.py` | Nạp **~275 atomic facts thủ công** vào RAG (8 domain — backup offline) |
| `seed_from_fever.py` | ⭐ **FEVER dataset** (Thorne et al., NAACL 2018) — tải 300 SUPPORTS claims đã xác minh. Cite được trong thesis |
| `seed_from_wikipedia.py` | *(Phương án thay thế)* Wikipedia REST API — ít uy tín hơn FEVER |
| `seed_training_logs.py` | Nạp 40 labeled samples vào SQLite để FL training có data ngay từ đầu |

### 📁 `configs/`
| File | Vai trò |
|------|---------|
| `config.py` | Tất cả hyperparameters. **Tự đọc `client_config.txt`** để override SERVER_URL và CLIENT_ID |

### 📄 Files gốc (root)
| File | Vai trò |
|------|---------|
| `client_config.txt` | **Bạn bè chỉ sửa file này** — điền SERVER_URL (ngrok/LAN) và CLIENT_ID |
| `pack_for_friends.py` | Đóng gói zip cho bạn bè (kèm `client_config.txt`) |
| `build_exe.bat` | Build `C_FedRAG_LocalAgent.exe` bằng PyInstaller để bạn bè không cần cài Python |
| `HUONG_DAN_NGROK.md` | Hướng dẫn coordinator setup ngrok để nhận weights từ bạn bè qua internet |

### 📁 `thesis_output/` *(mới)*
| File | Vai trò |
|------|---------|
| `generate_report.py` | Tạo biểu đồ thesis (5 charts) + text report chứng minh model cải thiện |
| `charts/cfedrag_thesis_report.png` | Output chart (sau khi chạy) |
| `THESIS_REPORT.txt` | Báo cáo số liệu chi tiết (sau khi chạy) |

---

## 4. Luồng hoạt động (Flow)

### 4.1 Phát hiện Hallucination (Realtime)
```
User bôi đen câu trả lời AI
        ↓
Chrome Extension gửi POST /check-text
  { prompt: "...", response: "..." }
        ↓
Local Agent — Stage 1: RAG Retrieval
  → Embed response → cosine similarity → top-3 facts từ DB
        ↓
Local Agent — Stage 2: NLI Detection
  Nếu có facts: NLI(fact, response) → Fact-conflicting check
  Nếu không:   NLI(prompt, response) → Input-conflicting check
        ↓
Trả về kết quả:
  { is_hallucination, contradiction_score, nli_label,
    confidence_level, rag_facts, augmented_prompt }
        ↓
Chrome Extension hiển thị:
  - Score bar (% mâu thuẫn)
  - ✅ SAFE hoặc ⚠️ HALLUCINATION DETECTED
  - Nếu hallucination OR uncertain (35–65%):
      → Verified facts từ DB
      → Augmented Prompt để paste vào ChatGPT
  - Feedback buttons: ✅ Đúng / ❌ Sai
```

### 4.2 Augmented Prompt (Tính năng RAG)
```
Khi phát hiện hallucination hoặc model uncertain:
  original_prompt + verified facts → Augmented Prompt

Ví dụ:
  "What is the speed of light?"

  [SYSTEM NOTE - Factual Context from Verified Local Database]
    [1] The speed of light in a vacuum is approximately 299,792,458 m/s (relevance: 0.94)
    [2] Einstein's formula E = mc² uses c as the speed of light (relevance: 0.82)

  Please revise your previous answer to align with the above verified facts.

→ User copy paste vào ChatGPT → AI tự sửa câu trả lời
```

### 4.3 HITL Federated Learning (Background Training)
```
User nhấn feedback (✅/❌)
        ↓
SQLite cập nhật: user_feedback = 'true_positive' | 'false_positive' | ...
        ↓
feedback_counter tăng
        ↓
Sau 10 feedbacks → Auto-trigger FL training (background thread)
        ↓
client_training.py:
  1. Fetch labeled data từ SQLite
  2. Oversample correction samples (×3):
     - false_positive: model nói hall nhưng sai → học lại
     - false_negative: model bỏ qua hall → học lại
  3. Tải global weights từ server
  4. FedProx local training (5 epochs, AdamW):
     loss = BCE_loss + (μ/2) × ||w - w_global||²
  5. Mã hóa weights → Gửi lên Global Server
        ↓
Global Server:
  Nếu đủ MIN_CLIENTS (2):
    ILoRA Concatenated QR Aggregation:
    A_cat = [A1; A2; ...], QR(A_cat.T) → global_A = Q[:, :rank].T
    global_B = FedAvg(B1, B2, ...)
  → Lưu global_v{n}.json
  → Client round tiếp tải model mới
```

---

## 5. Thuật toán & Papers

### 5.1 NLI Hallucination Detection
**Ref**: Liu et al. (2024) — Hallucination-aware Optimization

Ba loại hallucination:
- **Fact-conflicting**: Response mâu thuẫn với sự thật đã biết → `NLI(fact, response)`
- **Input-conflicting**: Response mâu thuẫn với câu hỏi → `NLI(prompt, response)` (fallback)
- **Context-conflicting**: Mâu thuẫn trong ngữ cảnh (future work)

### 5.2 RAG — Retrieval-Augmented Generation
**Ref**: Addison et al. (2024) — C-FedRAG

```
Atomic Facts DB ← seed_facts.py (100+ facts, 6 domains)
      ↓ embed (all-MiniLM-L6-v2, 384-dim)
      ↓ store as BLOB in SQLite
      
At query time:
  cosine_sim(embed(response), embed(fact)) → top-k facts
  → Build augmented prompt with verified context
```

### 5.3 LoRA — Low-Rank Adaptation
**Ref**: Hu et al. (2021, ICLR 2022)

```
W = W_0 + (α/r) × B @ A
  W_0: frozen pretrained weights
  A: (r × d_in), B: (d_out × r) — chỉ train A và B
  r = 4, α = 32  →  scale = 8.0
```

### 5.4 ILoRA — QR Initialization
**Ref**: Zhou et al. (2025)

```
Thay vì init A ~ N(0, 0.01):
  raw = randn(d_in, r)
  Q, _ = QR(raw)   # Q: (d_in, r) orthonormal
  init_A = Q.T     # (r, d_in) — row orthonormal
→ Tất cả clients bắt đầu từ orthonormal subspace chung
→ Giảm Initialization-Induced Instability trong FL
```

### 5.5 FedProx — Federated Proximal Optimization
**Ref**: Li et al. (2020, MLSys)

```
Objective: h_k(w) = F_k(w) + (μ/2) × ||w - w_global||²
  F_k(w): local task loss (BCEWithLogitsLoss)
  Proximal term: kéo w về phía w_global
  μ = 0.01 (FED_PROX_MU)
→ Giải quyết client drift trong non-IID data
```

### 5.6 ILoRA Concatenated QR Aggregation
**Ref**: Zhou et al. (2025)

```
A_cat = stack([A_1, A_2, ..., A_K]) ← (K×r, d_in)
Q, R = QR(A_cat.T)                  ← Q: (d_in, K×r) orthonormal
global_A = Q[:, :r].T               ← (r, d_in) row-orthonormal
global_B = Σ (n_k/N) × B_k          ← FedAvg cho B
→ Bảo tồn information + giữ orthogonal subspace alignment
```

### 5.7 HITL Active Learning
**Ref**: Settles (2009) — Active Learning Literature Survey

```
Uncertainty sampling: model "không chắc" (score 35–65%) 
  → feedback có giá trị cao nhất
  → badge cam: "⚡ Model không chắc — feedback của bạn rất có giá trị!"

Correction oversampling:
  - FP (false alarm) + FN (missed hall) → ×3 trong training set
  → Model học tập trung vào các lỗi đang mắc phải
```

---

## 6. Cấu hình hệ thống

| Parameter | Giá trị | Ý nghĩa |
|-----------|---------|---------|
| `NLI_MODEL_NAME` | `cross-encoder/nli-MiniLM2-L6-H768` | Model NLI chạy trên CPU |
| `HALLUCINATION_THRESHOLD` | `0.5` | Ngưỡng phân loại hallucination (fallback) |
| `FACT_CONTRADICTION_THRESHOLD` | `0.85` | Ngưỡng khi có RAG facts (stricter) |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence embedding 384-dim |
| `RETRIEVAL_TOP_K` | `3` | Số facts lấy từ RAG |
| `LORA_RANK` | `4` | Rank của LoRA matrices |
| `LORA_ALPHA` | `32` | LoRA scaling: alpha/rank = 8 |
| `LOCAL_EPOCHS` | `5` | Số epoch train cục bộ |
| `LOCAL_LR` | `1e-3` | Learning rate (AdamW) |
| `FED_PROX_MU` | `0.01` | Hệ số proximal term |
| `FEEDBACK_TRIGGER_THRESHOLD` | `10` | Số feedback để trigger training |
| `UNCERTAINTY_LOW_THRESHOLD` | `0.35` | Dưới → "high_safe" |
| `UNCERTAINTY_HIGH_THRESHOLD` | `0.65` | Trên → "high_hall" |
| `OVERSAMPLE_CORRECTION_FACTOR` | `3` | Lặp correction samples ×3 |
| `MIN_CLIENTS_TO_AGGREGATE` | `2` | Số client tối thiểu để aggregation |

---

## 7. Cách chạy

### Lần đầu setup
```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Khởi động Local Edge Node
cd 2_Local_Edge_Node
python local_agent.py          # Chạy ở port 8000

# 3. Khởi động Global Server
cd 3_Global_Server
python server_brain.py         # Chạy ở port 8001

# 4. Nạp dữ liệu ban đầu
python seed_data/seed_facts.py         # 100+ atomic facts vào RAG
python seed_data/seed_training_logs.py # 40 labeled samples cho FL

# 5. Load Chrome Extension
# Chrome → Extensions → Load unpacked → chọn thư mục 1_Frontend_Extension/
```

### Sử dụng hàng ngày
1. Mở ChatGPT → bôi đen câu trả lời → nhấn **🕵️ Check Hallucination**
2. Xem kết quả NLI + score
3. Nếu có RAG section → Copy Augmented Prompt → paste vào ChatGPT
4. Nhấn **✅ Đúng** hoặc **❌ Sai** để cung cấp feedback
5. Sau 10 feedbacks → FL training tự động chạy nền

### Tạo báo cáo thesis
```bash
python thesis_output/generate_report.py
# Output:
#   thesis_output/charts/cfedrag_thesis_report.png
#   thesis_output/THESIS_REPORT.txt
```

---

## 8. Chứng minh AI cải thiện theo thời gian

Hệ thống chứng minh sự cải thiện qua 5 metrics:

| Metric | Xu hướng | Ý nghĩa |
|--------|----------|---------|
| **Training Loss** | ↓ Giảm | Model học được patterns từ feedback |
| **Precision** | ↑ Tăng | Ít false alarms hơn theo thời gian |
| **Accuracy** | ↑ Tăng | Phát hiện đúng cả hall lẫn safe |
| **Correction Rate** | ↓ Giảm | Model mắc ít lỗi hơn |
| **LoRA Weight Norm** | ↑ Tăng | Model tích lũy kiến thức qua rounds |

### Cơ chế tự cải thiện
```
Round 0: Precision ≈ 60%  (model mới, chưa có feedback)
   ↓ 10 feedbacks, FP/FN được oversample ×3
Round 1: Precision ≈ 70%  (model học từ correction samples)
   ↓ 10 feedbacks tiếp
Round 2: Precision ≈ 78%
   ↓ ...
Round N: Precision → ~90%  (hội tụ)
```

---

## 9. Những gì đã được xây dựng

### ✅ Hoàn thành

| Module | Mô tả |
|--------|-------|
| Chrome Extension UI | Panel inject vào ChatGPT, score bar, feedback buttons, toast |
| NLI Detector | Cross-encoder MiniLM2 — 3 labels: CONTRA/ENTAIL/NEUTRAL |
| RAG Retriever | SQLite + sentence-transformers, cosine similarity, augmented prompt |
| Hallucination Detection Pipeline | 2-stage: Fact-conflicting → Input-conflicting fallback |
| HITL Feedback System | 4 types (TP/FP/TN/FN), confusion matrix tracking |
| Active Learning | Uncertainty badge, correction oversampling ×3 |
| Augmented Prompt | Tự động tạo prompt với verified facts để user paste vào ChatGPT |
| **Augmented Prompt cho Uncertain** | ✨ *Mới* — Hiện prompt cả khi score 35-65% (model không chắc) |
| FedProx Client Training | Proximal term, AdamW, 5 epochs, oversampling |
| ILoRA QR Aggregation | Concatenated QR, row-orthonormal global_A |
| QR-based Initialization | Orthonormal init cho LoRA A matrices |
| SecureVault | AES-256 simulation cho Confidential Computing |
| Auto FL Trigger | Background thread sau mỗi FEEDBACK_TRIGGER_THRESHOLD feedbacks |
| Seed Data | 100+ atomic facts (6 domains) + 40 labeled training samples |
| Global Storage | Checkpoint mỗi FL round (global_v{n}.json) |
| **Thesis Report Generator** | ✨ *Mới* — 5 charts + text report chứng minh model cải thiện |
| **Expanded Seed Database** | ✨ *Mới* — 275 facts / 8 domains (tăng từ 105/6 domains): thêm Vietnam + Math |
| **client_config.txt** | ✨ *Mới* — Bạn bè chỉ sửa file txt này, không cần đụng code Python |
| **Ngrok Coordinator Flow** | ✨ *Mới* — Hướng dẫn expose Global Server qua ngrok để nhận FL weights qua internet |
| **build_exe.bat** | ✨ *Mới* — Script build .exe (PyInstaller) để bạn bè double-click mà không cần Python |
| **Email Notification** | ✨ *Mới* — Gmail SMTP tự động báo khi nhận weights + khi có model mới cho cả nhóm |
| **FEVER Seed Script** | ✨ *Mới* — Load 300 facts từ FEVER benchmark (Thorne et al., 2018), citable trong thesis |

---

## 10. RAG Knowledge Base — Nguồn dữ liệu

### Thứ tự ưu tiên khi seed database

| Bước | Script | Nguồn | Số lượng | Cite trong thesis |
|------|--------|--------|----------|------------------|
| 1 | `seed_facts.py` | Thủ công (8 domain) | ~275 facts | Không cần |
| 2 | `seed_from_fever.py` | **FEVER dataset** (Thorne et al., 2018) | 300 claims | ✅ Có paper |

**Recommended workflow:**
```bash
# Chạy seed_facts.py trước (offline, luôn hoạt động)
python seed_data/seed_facts.py

# Sau đó mở rộng với FEVER (cần internet)
python seed_data/seed_from_fever.py
# Tổng cộng: ~575 facts trong RAG
```

**Thesis citation cho FEVER:**
> Thorne, J., Vlachos, A., Christodoulopoulos, C., & Mittal, A. (2018).
> *FEVER: a Large-scale Dataset for Fact Extraction and VERification.*
> NAACL-HLT 2018. https://fever.ai

---

## 11. Multi-Client FL — Quy trình coordinator

### Setup trước khi gửi cho bạn bè
```
1. Chạy seed data (cả seed_facts.py + seed_from_fever.py)
2. Điền client_config.txt: EMAIL_SENDER, EMAIL_APP_PASSWORD, EMAIL_RECIPIENTS
3. Chạy server_brain.py → test email notification
4. Mở ngrok: ngrok http 8001 → copy URL
5. Gửi URL cho bạn bè qua email/chat
6. Pack zip: python pack_for_friends.py → gửi C_FedRAG_Client.zip
```

### Bạn bè nhận được email khi nào
| Sự kiện | Email đến ai |
|---------|-------------|
| Server khởi động | Coordinator |
| Mỗi lần nhận weights từ 1 client | Coordinator |
| FL Round aggregation xong | **Tất cả** (EMAIL_RECIPIENTS) |

### Files hướng dẫn
| File | Dành cho |
|------|---------|
| `HUONG_DAN_CAI_DAT.md` | Bạn bè — cài đặt client |
| `HUONG_DAN_NGROK.md` | Coordinator — expose server qua internet |
| `HUONG_DAN_EMAIL.md` | Coordinator — setup Gmail notification |

---

### 🔮 Có thể mở rộng (Future Work)

| Feature | Mô tả |
|---------|-------|
| Differential Privacy | Thêm Gaussian noise vào weights trước khi gửi |
| Multi-client simulation | Chạy nhiều client thật sự trên nhiều máy |
| Context-conflicting detection | Kiểm tra mâu thuẫn trong ngữ cảnh multi-turn |
| Sentence embedding thay text dummy | Dùng embedding thực cho training input |
| Dashboard web | Giao diện quản lý FL rounds, facts, metrics |
| Export training data | CSV/JSON để visualize trong thesis |

---

*Generated by C-FedRAG Project — Luận văn tốt nghiệp 2026*
