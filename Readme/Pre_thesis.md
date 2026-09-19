# LUẬN VĂN TỐT NGHIỆP: C-FEDRAG TRÊN THIẾT BỊ BIÊN (EDGE DEVICES)
**Đề tài:** Hệ thống phát hiện và tự phục hồi ảo tưởng AI (Hallucination) dựa trên Federated Learning và LoRA trong môi trường bảo mật.

---

## PHẦN 1: CẤU TRÚC THƯ MỤC DỰ ÁN (PROJECT STRUCTURE)
Hệ thống được module hóa để tách biệt giữa việc "Tác nghiệp (Inference)", "Lưu trữ (RAG)" và "Huấn luyện (FL)".

```text
C_FedRAG_Thesis/
│
├── 1_Frontend_Extension/         # Lính trinh sát (Chrome Extension)
│   ├── manifest.json             # Khai báo quyền & Content Scripts
│   ├── content.js                # DOM Injection: Quét ChatGPT & Overlay UI
│   └── styles.css                # CSS cho bảng thông báo và nút phản hồi
│
├── 2_Local_Edge_Node/            # Trạm kiểm soát (Local Client - Port 8000)
│   ├── local_agent.py            # FastAPI chính: Nhận text & trả kết quả RAG
│   ├── local_database.db         # SQLite: Lưu trữ Log & Vector Embeddings
│   ├── client_training.py        # Module huấn luyện LoRA cục bộ
│   ├── nlp_engine/               # Não bộ AI cục bộ
│   │   ├── detector.py           # Model mDeBERTa/NLI để bắt lỗi Hallucination
│   │   └── retriever.py          # Logic RAG: Tìm kiếm sự thật trong SQLite
│   └── secure_vault/             # Mô phỏng môi trường bảo mật (Confidential Computing)
│
├── 3_Global_Server/              # Nhạc trưởng (Orchestrator - Port 8001)
│   ├── server_brain.py           # FastAPI: Thực hiện FedAvg cộng gộp trọng số
│   └── global_storage/           # Lưu trữ các bản phiên bản Model Global (V1, V2...)
│
└── configs/                      # Cấu hình tham số (Learning Rate, Rank, mu...)
```
---
## Phần 2: RESEARCH METHODS

2.1. Parameter-Efficient Fine-Tuning (PEFT) với LoRA
- Lý thuyết: Dựa trên phương pháp của Microsoft (Hu et al., 2021). Thay vì cập nhật toàn bộ tham số $W$, ta chỉ huấn luyện hai ma trận hạng thấp (low-rank) $A$ và $B$.
- Ứng dụng: Giảm tải trọng tính toán trên laptop bạn bè xuống 10,000 lần. Cho phép thiết bị biên tự học từ dữ liệu cá nhân mà không cần GPU khủng.

2.2. Federated Learning
- Lý thuyết: Áp dụng thuật toán FedAvg hoặc FedProx.
- Ứng dụng: Bảo vệ quyền riêng tư tuyệt đối. Dữ liệu chat nhạy cảm không bao giờ rời khỏi thiết bị. Chỉ có "kinh nghiệm" (trọng số ma trận LoRA) được trao đổi qua lại giữa Node và Server.

2.3. Confidential Federated RAG (C-FedRAG)
- Lý thuyết: Dựa trên nghiên cứu của NVIDIA (2024) về việc Scale hệ thống RAG mà không cần tập trung dữ liệu.
- Ứng dụng: * Retrieval: Dùng SQLite làm VectorDB cục bộ để lấy ra các "Atomic Facts" (Sự thật nguyên tử).
- Augmentation: Khi phát hiện ảo tưởng, hệ thống tự động "tiêm" sự thật chuẩn từ máy người dùng vào prompt để ChatGPT sửa lại câu trả lời.
- Confidentiality: Mô phỏng môi trường Confidential Computing để đảm bảo ngay cả "Nhạc trưởng" (Server) cũng không thể nhìn thấy nội dung mà các Node đang trao đổi.

2.4. Natural Language Inference (NLI) Cross-Encoding
- Lý thuyết: Phương pháp NLI biến Hallucination thành bài toán kiểm định mâu thuẫn giữa "Tiền đề" (Câu hỏi) và "Giả thuyết" (AI trả lời).
- Ứng dụng: Sử dụng mô hình mDeBERTa-v3 để chấm điểm mức độ mâu thuẫn ngữ nghĩa theo thời gian thực (Real-time Detection).

---
## Phần 3: System flow

- Thu thập (User-in-the-loop): Người dùng dùng Chrome Extension khi nhận được câu trả lời của AI (chatgbt or gemini) và dán nhãn "Right / Wrong".
- Lưu trữ (RAG Store): Dữ liệu chuẩn được mã hóa và lưu vào VectorDB trong local_database.db.
- Huấn luyện (LoRA Training): Ban đêm, máy tự lấy dữ liệu ra train ma trận $A$ và $B$.
- Hợp nhất (Global Aggregation): Các Node gửi ma trận $A, B$ lên Server tổng. Server cộng trung bình và tạo ra "Bộ não bắt lỗi" thế hệ mới gửi về cho toàn bộ mạng lưới.