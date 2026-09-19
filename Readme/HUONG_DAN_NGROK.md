# Hướng Dẫn Dùng Ngrok — Coordinator (Bạn chủ)

> Chỉ **bạn** (người chạy Global Server) cần làm hướng dẫn này.  
> Bạn bè của bạn chỉ cần sửa `client_config.txt` với URL bạn gửi cho họ.

---

## Tại sao cần ngrok?

```
Máy bạn:                              Máy bạn bè:
server_brain.py                       C_FedRAG client
   :8001  ◄────── ngrok tunnel ──────── gửi weights về
          https://abc123.ngrok-free.app
```

Không cần cùng mạng LAN. Bạn bè ở bất kỳ đâu cũng gửi weights về được.

---

## BƯỚC 1 — Tạo tài khoản ngrok (1 lần duy nhất)

1. Vào **https://ngrok.com** → Sign Up (miễn phí)
2. Sau khi đăng ký, vào Dashboard → lấy **Authtoken**

---

## BƯỚC 2 — Cài ngrok

**Windows:**
```
winget install ngrok
```
hoặc tải trực tiếp tại https://ngrok.com/download

---

## BƯỚC 3 — Kết nối authtoken (1 lần duy nhất)

```bash
ngrok config add-authtoken <TOKEN_CUA_BAN>
```

---

## BƯỚC 4 — Quy trình mỗi buổi demo/thu thập

### Terminal 1 — Khởi động Global Server
```bash
cd 3_Global_Server
python server_brain.py
# Server chạy tại :8001
```

### Terminal 2 — Mở ngrok tunnel
```bash
ngrok http 8001
```

Màn hình ngrok hiện:
```
Forwarding  https://abc123.ngrok-free.app -> http://localhost:8001
```

→ **Copy URL `https://abc123.ngrok-free.app` này gửi cho bạn bè qua chat nhóm.**

### Bạn bè làm gì?
Họ mở file `client_config.txt` và sửa:
```
SERVER_URL=https://abc123.ngrok-free.app
CLIENT_ID=client_ten_cua_ho
```
Rồi restart `local_agent.py` (hoặc `.exe`). Sau 10 feedbacks, weights tự động gửi về server của bạn.

---

## BƯỚC 5 — Kiểm tra có nhận được weights không

Xem log Terminal 1 (server_brain.py). Khi bạn bè gửi weights sẽ thấy:
```
[FL] Received weights from client_minh_anh (round 1)
[FL] Waiting for 1 more client(s) before aggregation...
[FL] Aggregating round 1 from 2 clients → global_v1.json saved
```

---

## Lưu ý

| | |
|---|---|
| **URL ngrok thay đổi mỗi lần restart** (free tier) | Mỗi buổi gửi lại URL mới cho nhóm |
| **Ngrok free** giới hạn 1 tunnel | Đủ cho demo thesis |
| **Ngrok Pro** có URL cố định | Không cần thiết cho thesis |
| **Nếu cùng mạng LAN** | Dùng IP trực tiếp `http://192.168.x.x:8001` không cần ngrok |

---

*C-FedRAG Thesis Project*
