# Hướng Dẫn Setup Email Notification — Coordinator

> Chỉ **bạn** (coordinator — người chạy Global Server) cần làm hướng dẫn này.  
> Bạn bè **không cần** làm gì — họ chỉ cần email để nhận thông báo.

---

## Tại sao dùng Email?

```
Máy bạn (server_brain.py)
  Khi nhận weights từ client_A  →  📧 Email cho BẠN
  Khi aggregation xong          →  📧 Email cho BẠN + TẤT CẢ BẠN BÈ
                                    "FL Round #3 xong! Model mới sẵn sàng."
```

Bạn bè chỉ cần cung cấp địa chỉ email — không cần cài thêm gì.

---

## BƯỚC 1 — Bật 2-Step Verification trên Gmail (nếu chưa)

1. Vào **https://myaccount.google.com/security**
2. Tìm mục **"2-Step Verification"** → Bật lên

---

## BƯỚC 2 — Tạo App Password

1. Vào **https://myaccount.google.com/apppasswords**
2. Chọn **"Select app"** → chọn **"Mail"**
3. Chọn **"Select device"** → chọn **"Other (custom name)"** → nhập **"CFedRAG"**
4. Nhấn **Generate**
5. Bạn nhận được 16 ký tự dạng: `xxxx xxxx xxxx xxxx`
6. **Copy ngay** (Google chỉ hiện 1 lần)

---

## BƯỚC 3 — Điền vào client_config.txt (máy bạn)

Mở `client_config.txt`, tìm phần Email và điền:

```
EMAIL_SENDER=tenban@gmail.com
EMAIL_APP_PASSWORD=xxxxxxxxxxxxxxxx    ← 16 ký tự, bỏ dấu cách
EMAIL_RECIPIENTS=tenban@gmail.com,friend1@gmail.com,friend2@gmail.com
```

**Lưu ý:**
- `EMAIL_SENDER` = Gmail của bạn (gửi email)
- `EMAIL_APP_PASSWORD` = App Password vừa tạo (KHÔNG phải mật khẩu Gmail thường)
- `EMAIL_RECIPIENTS` = tất cả người nhận thông báo, ngăn cách bằng dấu phẩy

---

## BƯỚC 4 — Khởi động lại Global Server

```bash
cd 3_Global_Server
python server_brain.py
```

Nếu config đúng, bạn thấy dòng:
```
[Email] Notifier enabled → tenban@gmail.com → ['tenban@gmail.com', 'friend1@gmail.com']
```

---

## Các email được gửi tự động

| Sự kiện | Gửi cho ai | Nội dung |
|---------|-----------|---------|
| Server khởi động | Coordinator | "Server đã bật tại port 8001" |
| Nhận weights từ 1 client | Coordinator | Client ID, loss, progress N/M |
| Đủ clients → aggregation xong | **Tất cả** (EMAIL_RECIPIENTS) | Round #, danh sách clients, model mới |

---

## Câu hỏi thường gặp

**Q: "App Password" khác gì mật khẩu Gmail bình thường?**  
A: App Password là mật khẩu phụ 16 ký tự, chỉ dùng cho app cụ thể. Google yêu cầu điều này thay vì mật khẩu chính vì lý do bảo mật. Bạn có thể thu hồi bất cứ lúc nào mà không ảnh hưởng mật khẩu Gmail.

**Q: Email có bị chậm không?**  
A: Thường dưới 30 giây. Không phải real-time như Telegram, nhưng đủ dùng cho FL rounds.

**Q: Không muốn dùng Gmail?**  
A: Outlook/Hotmail cũng dùng SMTP được, nhưng cần đổi host trong `email_notifier.py`:  
`smtp.gmail.com` → `smtp-mail.outlook.com`, port 587 thay vì 465.

**Q: Bạn bè nhận email "từ ai"?**  
A: Từ `C-FedRAG Server <tenban@gmail.com>` — rõ ràng, không bị spam.

---

*C-FedRAG Thesis Project*
