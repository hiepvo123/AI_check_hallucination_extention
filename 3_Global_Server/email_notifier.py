"""
Email Notifier — Thông báo FL events qua Gmail
===============================================
Gửi email khi:
  - Nhận weights từ 1 client (chỉ báo cho coordinator)
  - Aggregation xong → model mới (báo cho tất cả bạn bè)

Dùng smtplib có sẵn trong Python — không cần cài thêm gì.

Setup Gmail App Password (5 phút, làm 1 lần):
  1. Vào https://myaccount.google.com/security
  2. Bật "2-Step Verification" nếu chưa bật
  3. Vào https://myaccount.google.com/apppasswords
  4. Chọn app: "Mail" → device: "Other" → đặt tên "CFedRAG" → Generate
  5. Copy 16 ký tự (dạng: xxxx xxxx xxxx xxxx)
  6. Điền vào client_config.txt trên máy coordinator:
       EMAIL_SENDER=yourname@gmail.com
       EMAIL_APP_PASSWORD=xxxxxxxxxxxxxxxx   (bỏ dấu cách)
       EMAIL_RECIPIENTS=yourname@gmail.com,friend1@gmail.com,friend2@gmail.com

Nếu không điền → module tự tắt, không ảnh hưởng FL.
"""

import smtplib
import sys, os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from configs.config import _cfg as _config

_SENDER     = _config.get("EMAIL_SENDER", "").strip()
_APP_PASS   = _config.get("EMAIL_APP_PASSWORD", "").replace(" ", "").strip()
_RECIPIENTS = [r.strip() for r in _config.get("EMAIL_RECIPIENTS", "").split(",") if r.strip()]
_ENABLED    = bool(_SENDER and _APP_PASS and _RECIPIENTS)

if _ENABLED:
    print(f"[Email] Notifier enabled → {_SENDER} → {_RECIPIENTS}")
else:
    print("[Email] Notifier disabled (no email config in client_config.txt)")


def _send(subject: str, body: str, recipients: list[str] = None):
    """Gửi email qua Gmail SMTP. Silent fail nếu không config."""
    if not _ENABLED:
        return
    targets = recipients or _RECIPIENTS
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = f"C-FedRAG Server <{_SENDER}>"
        msg["To"]      = ", ".join(targets)
        msg.attach(MIMEText(body, "plain", "utf-8"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
            smtp.login(_SENDER, _APP_PASS)
            smtp.sendmail(_SENDER, targets, msg.as_string())
    except Exception as e:
        print(f"[Email] WARNING: Could not send email: {e}")


# ============================================================
# Public API — gọi từ server_brain.py
# ============================================================

def notify_weights_received(client_id: str, num_samples: int,
                             loss: float, current: int, needed: int):
    """Gửi cho coordinator khi nhận weights từ 1 client."""
    status = "Đủ clients — đang aggregation!" if current >= needed else f"Chờ thêm {needed - current} client(s)..."
    _send(
        subject=f"[C-FedRAG] Nhận weights từ {client_id}",
        body=(
            f"C-FedRAG Global Server — {datetime.now().strftime('%H:%M:%S %d/%m/%Y')}\n"
            f"{'='*50}\n\n"
            f"Client   : {client_id}\n"
            f"Samples  : {num_samples}\n"
            f"Loss     : {loss:.4f}\n"
            f"Progress : {current}/{needed} clients\n"
            f"Status   : {status}\n"
        ),
        recipients=[_SENDER],  # chỉ báo coordinator
    )


def notify_aggregation_done(fl_round: int, num_clients: int,
                             total_samples: int, avg_loss: float,
                             global_norm: float, client_ids: list[str]):
    """Gửi cho TẤT CẢ bạn bè khi có global model mới."""
    clients_str = "\n".join(f"  - {c}" for c in client_ids)
    _send(
        subject=f"[C-FedRAG] ✅ FL Round #{fl_round} xong — Model mới sẵn sàng!",
        body=(
            f"C-FedRAG Global Server — {datetime.now().strftime('%H:%M:%S %d/%m/%Y')}\n"
            f"{'='*50}\n\n"
            f"FL Round #{fl_round} hoàn tất!\n\n"
            f"Clients tham gia:\n{clients_str}\n\n"
            f"Thống kê:\n"
            f"  Tổng samples : {total_samples}\n"
            f"  Avg loss     : {avg_loss:.4f}\n"
            f"  Global norm  : {global_norm:.4f}\n\n"
            f"Model mới: global_v{fl_round}.json\n"
            f"Lần dùng tiếp theo, app của bạn tự tải model mới về.\n\n"
            f"---\nC-FedRAG Thesis Project"
        ),
        recipients=_RECIPIENTS,  # gửi cho tất cả
    )


def notify_server_start(port: int):
    """Gửi cho coordinator khi Global Server khởi động."""
    _send(
        subject="[C-FedRAG] Server đã bật",
        body=(
            f"Global Server đang chạy tại port {port}\n"
            f"Thời gian: {datetime.now().strftime('%H:%M:%S %d/%m/%Y')}\n"
            f"Sẵn sàng nhận weights từ clients!"
        ),
        recipients=[_SENDER],
    )
