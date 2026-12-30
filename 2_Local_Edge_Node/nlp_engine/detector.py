"""
Hallucination Detector - NLI Cross-Encoder
==========================================
Lý thuyết: Natural Language Inference (NLI) biến bài toán Hallucination thành
kiểm định mâu thuẫn: nếu Response (hypothesis) MÂU THUẪN với Prompt (premise)
→ AI đang bịa đặt.

Model: cross-encoder/nli-MiniLM2-L6-H768
- Chạy tốt trên CPU (laptop không GPU)
- 3 nhãn: CONTRADICTION / NEUTRAL / ENTAILMENT
- Paper tham khảo: Hallucination-aware Optimization (Liu et al., 2024)

Ba loại hallucination được detect:
  1. Input-conflicting  – Response mâu thuẫn trực tiếp với câu hỏi
  2. Fact-conflicting   – Response chứa thông tin sai về thực tế
  3. Context-conflicting – Response mâu thuẫn với ngữ cảnh trước đó
"""

from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from typing import Tuple
import numpy as np

# Lazy import để không crash khi chưa cài thư viện
_model = None
_tokenizer = None
_lora_model = None


def _load_model():
    global _model, _tokenizer
    if _model is not None:
        return

    try:
        from sentence_transformers.cross_encoder import CrossEncoder
        from configs.config import NLI_MODEL_NAME
        print(f"[Detector] Loading NLI model: {NLI_MODEL_NAME} ...")
        # num_labels=3 → CONTRADICTION(0), ENTAILMENT(1), NEUTRAL(2)
        try:
            _model = CrossEncoder(NLI_MODEL_NAME, num_labels=3, local_files_only=True)
        except Exception:
            _model = CrossEncoder(NLI_MODEL_NAME, num_labels=3)
        print("[Detector] NLI model loaded successfully.")
    except Exception:
        print("[Detector] WARNING: NLI model unavailable or offline. Using fallback heuristic.")
        _model = "fallback"


class HallucinationDetector:
    """
    Singleton detector. Gọi detect(prompt, response) để nhận điểm mâu thuẫn.

    Returns:
        is_hallucination (bool): True nếu vượt ngưỡng HALLUCINATION_THRESHOLD
        contradiction_score (float): Xác suất mâu thuẫn [0, 1]
        label (str): 'CONTRADICTION' | 'NEUTRAL' | 'ENTAILMENT'
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        _load_model()
        from configs.config import HALLUCINATION_THRESHOLD
        self.threshold = HALLUCINATION_THRESHOLD
        self._initialized = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, prompt: str, response: str) -> Tuple[bool, float, str]:
        """
        Args:
            prompt   : Câu hỏi / ngữ cảnh gốc (Premise)
            response : Câu trả lời của AI cần kiểm tra (Hypothesis)

        Returns:
            (is_hallucination, contradiction_score, label)
        """
        if _model == "fallback":
            return self._heuristic_fallback(response)

        # NLI inference: [premise, hypothesis]
        scores = _model.predict([[prompt, response]])  # shape (1, 3)
        probs = self._softmax(scores[0])

        # Thứ tự nhãn phụ thuộc model; MiniLM2 dùng: 0=CONTRADICTION, 1=ENTAILMENT, 2=NEUTRAL
        contradiction_score = float(probs[0])
        entailment_score    = float(probs[1])
        neutral_score       = float(probs[2])

        # --- TÍCH HỢP LORA TỪ CLIENT TRAINING ---
        try:
            global _lora_model
            if getattr(self, '_lora_loaded', False) is False:
                self.reload_lora_weights()

            if getattr(self, '_lora_trained', False) and _lora_model is not None:
                from nlp_engine.retriever import _get_embedding
                import torch
                emb = _get_embedding(response)
                x = torch.tensor(emb, dtype=torch.float32)
                with torch.no_grad():
                    logits = _lora_model(x)
                lora_prob = torch.sigmoid(logits[0]).item()
                
                # Ensemble: Kết hợp NLI score gốc (70%) và LoRA score (30%)
                contradiction_score = 0.7 * contradiction_score + 0.3 * lora_prob
        except Exception as e:
            print("[Detector] Lỗi khi inject LORA:", e)
        # ----------------------------------------
        label = max(
            [("CONTRADICTION", contradiction_score),
             ("ENTAILMENT",    entailment_score),
             ("NEUTRAL",       neutral_score)],
            key=lambda x: x[1]
        )[0]

        is_hallucination = contradiction_score >= self.threshold
        return is_hallucination, round(contradiction_score, 4), label

    def reload_lora_weights(self):
        """Tải lại LoRA weights từ Server."""
        global _lora_model
        import sys, os
        if os.path.join(os.path.dirname(__file__), '..') not in sys.path:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        try:
            from client_training import LoRA_Module
            import requests
            import numpy as np
            from configs.config import GLOBAL_SERVER_URL
            
            if _lora_model is None:
                _lora_model = LoRA_Module()
                
            resp = requests.get(f"{GLOBAL_SERVER_URL}/get-global-weights", timeout=2)
            if resp.status_code == 200:
                data = resp.json()
                weights = data.get("global_weights")
                if weights and np.sum(np.abs(weights)) > 0:
                    _lora_model.set_lora_weights(np.array(weights))
                    # Chỉ đánh dấu "đã train" khi server có weights thật (sau >=1 round
                    # aggregation). Trước đó LoRA chỉ là phép chiếu ngẫu nhiên cố định
                    # (pretrained_W seed 42) -> output KHÔNG mang thông tin gì.
                    self._lora_trained = True
                    print("\n[Detector] LORA weights updated successfully from server.")
            self._lora_loaded = True
        except Exception as e:
            # Quan trọng: Đặt _lora_loaded = True để không retry liên tục gây timeout 2s mỗi claim khi server 8001 chưa bật
            self._lora_loaded = True
            self._lora_trained = False

    def lora_probability(self, text: str):
        """P(hallucination) do LoRA (học từ feedback người dùng qua FL) dự đoán cho
        `text`, trong [0, 1]. Trả None nếu LoRA CHƯA được train (server chưa có
        weights thật) hoặc có lỗi — caller phải coi None là "không có ý kiến"
        chứ không phải 0.5. Dùng bởi nlp_engine/fl_calibration.py."""
        if _model == "fallback":
            return None
        if getattr(self, '_lora_loaded', False) is False:
            self.reload_lora_weights()
        if not getattr(self, '_lora_trained', False) or _lora_model is None:
            return None
        try:
            from nlp_engine.retriever import _get_embedding
            import torch
            x = torch.tensor(_get_embedding(text), dtype=torch.float32)
            with torch.no_grad():
                return float(torch.sigmoid(_lora_model(x)[0]).item())
        except Exception as e:
            print("[Detector] Lỗi lora_probability:", e)
            return None

    def detect_batch(self, pairs: list[Tuple[str, str]]) -> list[dict]:
        """Detect nhiều cặp prompt-response cùng lúc (batch inference)."""
        if _model == "fallback":
            return [
                {"is_hallucination": h, "score": s, "label": l}
                for h, s, l in [self._heuristic_fallback(r) for _, r in pairs]
            ]

        scores_batch = _model.predict([[p, r] for p, r in pairs])
        
        # Load lora nếu chưa load
        if getattr(self, '_lora_loaded', False) is False:
            self.reload_lora_weights()
            
        results = []
        for (p, r), scores in zip(pairs, scores_batch):
            probs = self._softmax(scores)
            contradiction_score = float(probs[0])
            
            # --- TÍCH HỢP LORA CHO BATCH ---
            if getattr(self, '_lora_trained', False) and _lora_model is not None:
                try:
                    from nlp_engine.retriever import _get_embedding
                    import torch
                    emb = _get_embedding(r)
                    x = torch.tensor(emb, dtype=torch.float32)
                    with torch.no_grad():
                        logits = _lora_model(x)
                    lora_prob = torch.sigmoid(logits[0]).item()
                    contradiction_score = 0.7 * contradiction_score + 0.3 * lora_prob
                except Exception as e:
                    pass
            
            label, top_score = max(
                [("CONTRADICTION", contradiction_score),
                 ("ENTAILMENT",    float(probs[1])),
                 ("NEUTRAL",       float(probs[2]))],
                key=lambda x: x[1]
            )

            results.append({
                # BUGFIX (2026-09-18): "score" phai la xac suat cua nhan THANG
                # (label), khong phai luon luon contradiction_score. Truoc day,
                # khi label == "ENTAILMENT" hoac "NEUTRAL", ham nay van tra ve
                # contradiction_score (thuong RAT THAP trong cac truong hop do)
                # lam "score" -> NewsVerifier.match()/TextbookVerifier.match()
                # loai bo nham cac evidence THUC RA rat lien quan (entailment
                # cao) vi score bi bao cao sai lech xuong duoi nguong
                # relevance_threshold (0.6). "is_hallucination" van giu nguyen
                # gan voi contradiction_score rieng (dung dung y nghia goc:
                # "day co phai la mau thuan hay khong"), va contradiction_score
                # duoc tra kem theo de ai can dung rieng van con.
                "is_hallucination": contradiction_score >= self.threshold,
                "score": round(top_score, 4),
                "label": label,
                "contradiction_score": round(contradiction_score, 4),
            })
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _softmax(logits) -> np.ndarray:
        e = np.exp(logits - np.max(logits))
        return e / e.sum()

    @staticmethod
    def _heuristic_fallback(response: str) -> Tuple[bool, float, str]:
        """Heuristic đơn giản khi chưa cài sentence-transformers."""
        SUSPECT_PHRASES = [
            "chắc chắn", "tuyệt đối", "không bao giờ", "luôn luôn",
            "100%", "definitely", "absolutely", "always", "never",
        ]
        text_lower = response.lower()
        hits = sum(1 for p in SUSPECT_PHRASES if p in text_lower)
        score = min(hits * 0.25, 0.99)
        is_fake = score >= 0.5
        return is_fake, round(score, 4), "CONTRADICTION" if is_fake else "NEUTRAL"
