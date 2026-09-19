"""
nlp_engine/llm_backends.py

Các backend LLM dùng cho LLMClaimExtractor (claim_extractor.py). Tách riêng
file này khỏi claim_extractor.py để giữ đúng tinh thần search_backends.py:
logic tách claim (WHAT) tách biệt khỏi nơi lấy LLM (HOW/WHERE).

  - OllamaLLMBackend      : gọi model chạy LOCAL qua Ollama (http://localhost:11434).
                            KHÔNG có dữ liệu nào rời máy — không đụng vấn đề
                            Scope/zero-trust. Đây là lựa chọn MẶC ĐỊNH nên dùng.
  - RemoteAPILLMBackend   : gọi API ngoài (OpenAI-compatible / Anthropic-style).
                            Nội dung claim SẼ RỜI MÁY — cần cập nhật Scope/Threat
                            Model nếu bật chế độ này. Chỉ nên dùng khi máy không
                            đủ tài nguyên chạy Ollama hoặc cần chất lượng cao hơn.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass

logger = logging.getLogger("llm_backends")


@dataclass
class OllamaLLMBackend:
    """
    Gọi model local qua Ollama (https://ollama.com) — nếu bạn đã cài Ollama
    trên máy (thư mục ~/.ollama tồn tại), đây là lựa chọn rất hợp để chạy
    hoàn toàn local, không vi phạm luận điểm "zero-trust, không dữ liệu rời
    máy" của Scope hiện tại — khác hẳn GoogleCustomSearchBackend.

    Cài đặt trước khi dùng (chạy trên máy thật, không phải sandbox này):
        ollama pull llama3.1:8b        # hoặc qwen2.5:7b, gemma2:9b...
        ollama serve                   # thường tự chạy sẵn khi cài Ollama

    Model 7-8B đủ dùng cho việc này (chỉ tách câu + viết lại, không cần suy
    luận phức tạp) và chạy được trên máy thông thường, không bắt buộc GPU mạnh.
    """

    model: str = "llama3.1:8b"
    host: str = "http://localhost:11434"
    timeout_seconds: float = 30.0

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},  # deterministic — cần cho tách claim, không cần sáng tạo
        }
        req = urllib.request.Request(
            url=f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Không gọi được Ollama tại {self.host} — kiểm tra đã chạy "
                f"`ollama serve` và đã `ollama pull {self.model}` chưa. Lỗi gốc: {exc}"
            ) from exc
        return body.get("response", "")


@dataclass
class RemoteAPILLMBackend:
    """
    Backend gọi API ngoài kiểu OpenAI-compatible (dùng được với OpenAI, hoặc
    bất kỳ endpoint nào theo cùng chuẩn /chat/completions).

    CẢNH BÁO SCOPE: dùng backend này nghĩa là nội dung claim (từ câu trả lời
    người dùng đang đọc) sẽ được gửi ra ngoài internet tới API này. Giống hệt
    vấn đề đã ghi nhận với GoogleCustomSearchBackend trong search_backends.py
    — cần nói rõ trong chương Scope/Threat Model nếu bật chế độ này, và KHÔNG
    nên là mặc định.
    """

    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 30.0

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Gọi API LLM ngoài thất bại: {exc}") from exc
        return body["choices"][0]["message"]["content"]
