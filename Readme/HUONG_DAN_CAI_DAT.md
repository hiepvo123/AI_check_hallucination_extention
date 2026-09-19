# Hướng Dẫn Cài Đặt C-FedRAG Client

> Hệ thống phát hiện AI Hallucination bằng Federated Learning + NLI + RAG  
> Dành cho **bạn bè tham gia nhóm nghiên cứu** — bạn chỉ cần cài phần **Client**.

---

## Tổng quan — Bạn cần làm gì?

```
Mình (coordinator)                    Bạn (client)
──────────────────                    ────────────
Chạy Global Server                    Cài Local Agent + Chrome Extension
Gửi link SERVER_URL qua email   →     Điền vào client_config.txt
                                      Dùng ChatGPT bình thường
                                      Bấm feedback khi AI sai/đúng
                                          ↓ (tự động sau 10 feedbacks)
                                      Weights gửi về server mình
Mình nhận email thông báo       ←
Aggregation xong → email cho cả nhóm →  Bạn nhận email: "Model mới sẵn sàng"
```

> Server tổng (Global Server) do **mình chạy riêng** — bạn không cần cài.

---

## Có 2 cách cài — chọn 1

| | Cách A — File .exe *(dễ hơn)* | Cách B — Python *(linh hoạt hơn)* |
|---|---|---|
| Yêu cầu | Không cần cài gì thêm | Cần cài Python 3.10+ |
| Mình gửi gì | `.exe` + `client_config.txt` + Extension | `.zip` + hướng dẫn |
| Bạn làm gì | Sửa txt → double-click exe | Giải nén → pip install → chạy lệnh |
| File nặng? | ⚠️ ~500MB–1GB | ✅ ~5MB (tải model lần đầu) |

> Nếu mình gửi file `.exe` → làm theo **Cách A** (Bước 4 → 5A → 7 → 8).  
> Nếu mình gửi file `.zip` → làm theo **Cách B** (Bước 1 → 2 → 3 → 4 → 5B → 6 → 7 → 8).

---

## Yêu cầu máy

| | Tối thiểu | Khuyến nghị |
|---|---|---|
| OS | Windows 10/11, macOS 12+, Ubuntu 20+ | Windows 11 |
| RAM | 4 GB | 8 GB |
| Dung lượng | 2 GB trống | 4 GB trống |
| Python | 3.10 trở lên | 3.11 |
| Browser | Google Chrome | Google Chrome |
| Mạng | Có internet | Có internet |

---

## BƯỚC 1 — Cài Python

> Bỏ qua nếu bạn đã có Python 3.10+.  
> Kiểm tra bằng cách mở CMD → gõ `python --version`

1. Tải Python tại: **https://www.python.org/downloads/**
2. Khi cài, **tick vào ô "Add Python to PATH"** (bắt buộc!)
3. Nhấn Install Now → chờ cài xong
4. Mở CMD kiểm tra lại:
   ```
   python --version
   ```
   Phải thấy `Python 3.10.x` trở lên mới được.

---

## BƯỚC 2 — Nhận file từ mình

Mình sẽ gửi cho bạn qua email **1 file zip** tên `C_FedRAG_Client.zip`.

Giải nén ra máy, bạn sẽ thấy cấu trúc thư mục:

```
C_FedRAG_Client/
├── 1_Frontend_Extension/        ← Chrome Extension (cài vào Chrome)
├── 2_Local_Edge_Node/           ← Local Agent (chương trình chính)
│   ├── local_agent.py
│   ├── client_training.py       ← tự chạy ngầm sau 10 feedbacks
│   ├── nlp_engine/
│   └── secure_vault/
├── configs/
│   └── config.py                ← KHÔNG cần sửa
├── seed_data/
│   ├── seed_facts.py            ← dữ liệu ban đầu (~275 facts)
│   └── seed_training_logs.py   ← dữ liệu training ban đầu
├── client_config.txt            ← ⚠️ CHỈ CẦN SỬA FILE NÀY
└── requirements.txt
```

---

## BƯỚC 3 — Cài thư viện Python

Mở **CMD** (Windows: `Win + R` → gõ `cmd` → Enter).

Điều hướng vào thư mục vừa giải nén:
```
cd C:\Users\TenBan\Downloads\C_FedRAG_Client
```
*(Thay đường dẫn cho đúng với máy bạn)*

Rồi chạy:
```
pip install -r requirements.txt
```

Lần đầu cài sẽ mất **3–5 phút** vì phải tải model AI về (~300MB–1GB). Chờ đến khi thấy dòng `Successfully installed...` là xong.

> **Nếu báo lỗi `pip not found`:** thử `python -m pip install -r requirements.txt`  
> **Nếu báo lỗi timeout:** kiểm tra internet rồi chạy lại

---

## BƯỚC 4 — Sửa file cấu hình

Mở file **`client_config.txt`** bằng **Notepad** (click phải → Open with → Notepad).

Sửa **2 dòng** sau — không cần đụng bất kỳ file `.py` nào:

```
SERVER_URL=https://abc123.ngrok-free.app
CLIENT_ID=client_ten_cua_ban
```

| Dòng | Điền gì | Ví dụ |
|------|---------|-------|
| `SERVER_URL=` | Link mình gửi qua email | `https://abc123.ngrok-free.app` |
| `CLIENT_ID=` | Tên bạn (chữ thường, không dấu, không khoảng trắng) | `client_minh_anh` |

Lưu file lại (`Ctrl + S`).

> **Lưu ý:** Link SERVER_URL có thể thay đổi mỗi buổi — mình sẽ gửi lại qua email.  
> Mỗi lần link thay đổi, bạn chỉ cần sửa dòng `SERVER_URL=` rồi restart Local Agent.

---

## BƯỚC 5 — Chạy Local Agent

### Cách A — Dùng file .exe (mình gửi .exe)

Chỉ cần **double-click** vào file `C_FedRAG_LocalAgent.exe`.

Cửa sổ CMD tự mở ra. Nếu thấy màn hình như dưới là thành công ✅.

---

### Cách B — Dùng Python (mình gửi .zip)

Mở **CMD mới**, điều hướng vào thư mục `2_Local_Edge_Node`:

```
cd C:\Users\TenBan\Downloads\C_FedRAG_Client\2_Local_Edge_Node
python local_agent.py
```

---

Dù Cách A hay B, sau khi chạy đều thấy màn hình như thế này là **thành công** ✅:

```
✅ Local Database initialized.
[Detector] Loading NLI model: cross-encoder/nli-MiniLM2-L6-H768 ...
[Retriever] Loading embedding model: all-MiniLM-L6-v2 ...
🚀 Trạm kiểm soát đang chạy tại: http://localhost:8000
```

> Lần đầu sẽ **tự tải model AI** về máy (~300MB). Chờ khoảng 1–3 phút, bình thường.  
> Từ lần 2 trở đi khởi động chỉ mất vài giây.

**Quan trọng: Để nguyên cửa sổ CMD này — ĐỪNG đóng khi đang dùng.**

---

## BƯỚC 6 — Load dữ liệu ban đầu *(chỉ Cách B — dùng Python)*

> **Cách A (.exe):** Bỏ qua bước này — mình đã load sẵn dữ liệu trước khi gửi.

Mở thêm **1 cửa sổ CMD mới** (để không đóng Local Agent), rồi chạy:

```
cd C:\Users\TenBan\Downloads\C_FedRAG_Client

python seed_data/seed_facts.py
```

Chờ đến khi thấy:
```
============================================================
Done! Total facts loaded: 275/275
RAG knowledge base: 275 facts total
============================================================
```

Sau đó chạy tiếp:
```
python seed_data/seed_training_logs.py
```

> **Tại sao cần bước này?**  
> Đây là "kho tri thức ban đầu" — 275 sự thật đã xác minh trong 8 lĩnh vực (khoa học, lập trình, lịch sử, y học, AI/ML, kinh tế, Việt Nam, toán học). Hệ thống dùng kho này để phát hiện khi ChatGPT nói sai.

---

## BƯỚC 7 — Cài Chrome Extension

1. Mở Chrome → vào địa chỉ: **`chrome://extensions`**
2. Bật **Developer mode** (góc trên bên phải — gạt sang ON)
3. Nhấn nút **"Load unpacked"** xuất hiện ở góc trên bên trái
4. Chọn thư mục **`1_Frontend_Extension`** trong C_FedRAG_Client
5. Extension xuất hiện trong danh sách là xong ✅

---

## BƯỚC 8 — Test thử (quan trọng, làm ngay sau cài)

1. Mở **ChatGPT** tại chatgpt.com
2. Hỏi một câu, ví dụ: *"Who created Python programming language and when?"*
3. Sau khi ChatGPT trả lời, **bôi đen** toàn bộ câu trả lời
4. Nhấn nút **"🕵️ Check Hallucination"** ở góc dưới phải màn hình
5. Panel kết quả hiện ra trong vài giây — bạn sẽ thấy:
   - **Score** (0–100%): mức độ mâu thuẫn với kho tri thức
   - **Nhãn**: ✅ SAFE hoặc ⚠️ HALLUCINATION DETECTED
   - **Verified facts**: các sự thật từ kho dữ liệu liên quan
   - *(Nếu phát hiện sai)* **Augmented Prompt**: câu hỏi đã kèm facts để paste lại vào ChatGPT

---

## BƯỚC 9 — Dùng hàng ngày & đóng góp Federated Learning

Chỉ cần **dùng ChatGPT bình thường** + **bấm feedback**:

```
Dùng ChatGPT như bình thường
        ↓
Bôi đen câu trả lời → Check Hallucination
        ↓
Thấy kết quả → Bấm:
  ✅ Đúng   — nếu hệ thống nhận xét chính xác
  ❌ Sai    — nếu hệ thống nhận xét sai
        ↓
Sau mỗi 10 lần feedback → hệ thống tự học và gửi về server (chạy ngầm, bạn không cần làm gì)
        ↓
Mình nhận thông báo qua email: "Nhận weights từ client_ten_ban"
Sau khi đủ người → mình gửi email cho cả nhóm: "Model mới sẵn sàng"
```

**Bạn sẽ nhận email từ mình khi:**
- FL round hoàn tất → model mới được cập nhật
- Lần dùng tiếp theo, app tự tải model mới về — không cần làm gì thêm

---

## Câu hỏi thường gặp

**Q: Phải để Local Agent chạy cả ngày không?**  
A: Không. Chỉ cần bật khi đang dùng Chrome Extension để check. Tắt máy hoặc đóng CMD là tắt được.

**Q: Dữ liệu chat của mình có bị gửi đi không?**  
A: Không. Chỉ có **LoRA weights** — là ma trận số học thuần túy, không chứa nội dung gì — mới được gửi lên server, và được mã hóa AES-256 trước khi gửi.

**Q: Mình bấm feedback sai thì sao?**  
A: Không sao — hệ thống có cơ chế xử lý nhiễu. Cứ bấm theo cảm nhận thật của bạn là tốt nhất.

**Q: Máy yếu, RAM 4GB có chạy được không?**  
A: Được. Model NLI chỉ khoảng 70MB, chạy CPU hoàn toàn. Mỗi lần check mất 1–3 giây.

**Q: Extension không thấy nút "Check Hallucination"?**  
A: Kiểm tra Local Agent có đang chạy không (cửa sổ CMD còn mở không). Nếu có → thử F5 lại trang ChatGPT.

**Q: Lỗi `ModuleNotFoundError: No module named 'xxx'`**  
A: Chạy lại `pip install -r requirements.txt` trong thư mục C_FedRAG_Client.

**Q: Port 8000 bị chiếm / lỗi `Address already in use`**  
A: Mở Task Manager → tìm process đang dùng port 8000 → End task. Hoặc nhắn mình để đổi port.

**Q: Nhận email thông báo kiểu gì?**  
A: Email từ mình với tiêu đề `[C-FedRAG] ✅ FL Round #X xong — Model mới sẵn sàng!`. Nếu không thấy thì kiểm tra thư mục Spam.

---

## Liên hệ hỗ trợ

Nhắn mình qua **email** hoặc **chat nhóm** nếu gặp lỗi. Gửi kèm:
- Ảnh chụp màn hình Terminal/CMD (chỗ có chữ đỏ)
- Kết quả lệnh `python --version`
- Tên hệ điều hành (Windows 10/11, macOS, Ubuntu)

---

*C-FedRAG Thesis Project — Confidential Federated RAG on Edge Devices*  
*Luận văn tốt nghiệp 2026*
