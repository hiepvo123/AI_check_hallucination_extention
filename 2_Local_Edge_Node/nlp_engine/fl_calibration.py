"""
FL Calibration — nối LoRA/Federated Learning vào verdict của Verifier news/textbook
===================================================================================
Hướng B: feedback người dùng (HITL) -> train LoRA qua FL -> LoRA dùng để HIỆU CHỈNH
độ tin cậy của verdict do NewsVerifier/TextbookVerifier đưa ra.

NGUYÊN TẮC THIẾT KẾ (bảo thủ, để không phá số liệu eval hiện có):
  1. MẶC ĐỊNH TẮT (FL_CALIBRATION_ENABLED=false) -> apply_calibration() trả về đúng
     object đầu vào, không đổi gì.
  2. CHỈ HẠ, KHÔNG BAO GIỜ NÂNG: LoRA chỉ được làm giảm confidence hoặc chuyển verdict
     quyết định (CONFIRMED_TRUE/FALSE) sang INSUFFICIENT_EVIDENCE. Không bao giờ đảo
     TRUE<->FALSE và không nâng INSUFFICIENT/CONTESTED/OUT_OF_SCOPE thành kết luận.
     (Cùng nguyên tắc với secondary_backend của chain_of_verification.py.)
  3. Chỉ hoạt động khi LoRA ĐÃ được train thật (server có weights khác 0). Trước đó
     detector.lora_probability() trả None -> không làm gì.
  4. Các lớp chứng minh (symbolic/KG/lexicon) vẫn là nguồn phán quyết chính; LoRA chỉ là
     "tín hiệu thứ cấp học từ feedback".

GIỚI HẠN THẬT (phải ghi trong thesis):
  - LoRA hiện nhận embedding của claim (384 chiều), KHÔNG nhận evidence. Nó học
    "loại claim này người dùng hay bảo là sai/đúng", không phải "claim này mâu thuẫn
    với nguồn". Là prior theo kiểu claim, có thể thiên lệch bề mặt.
  - Dữ liệu feedback ít -> chưa chứng minh được có ý nghĩa thống kê. Cần thí nghiệm
    có/không FL trên tập held-out trước khi kết luận nó cải thiện.
"""

from __future__ import annotations
import dataclasses
from typing import Callable, Optional

from nlp_engine.base_verifier import VerificationResult

# Chỉ các verdict "quyết định" mới bị hiệu chỉnh.
_DECISIVE = ("CONFIRMED_TRUE", "CONFIRMED_FALSE")


def _default_prob_fn(text: str) -> Optional[float]:
    from nlp_engine.detector import HallucinationDetector
    return HallucinationDetector().lora_probability(text)


def apply_calibration(
    claim: str,
    result: VerificationResult,
    prob_fn: Optional[Callable[[str], Optional[float]]] = None,
    enabled: Optional[bool] = None,
) -> VerificationResult:
    """Trả về VerificationResult đã hiệu chỉnh (object mới) hoặc đúng `result` ban đầu
    nếu tắt / LoRA chưa train / LoRA đồng ý với verdict.

    prob_fn, enabled: chỉ để unit test tiêm giả lập; production dùng mặc định
    (config + HallucinationDetector.lora_probability)."""
    from configs import config as cfg

    if enabled is None:
        enabled = cfg.FL_CALIBRATION_ENABLED
    if not enabled or result.verdict not in _DECISIVE:
        return result

    p_hall = (prob_fn or _default_prob_fn)(claim)
    if p_hall is None:
        return result

    disagree = (
        (result.verdict == "CONFIRMED_FALSE" and p_hall <= cfg.FL_CALIBRATION_LOW)
        or (result.verdict == "CONFIRMED_TRUE" and p_hall >= cfg.FL_CALIBRATION_HIGH)
    )
    if not disagree:
        return result

    new_conf = round(result.confidence_percent * cfg.FL_CALIBRATION_PENALTY, 1)
    new_verdict = result.verdict
    if new_conf < cfg.FL_CALIBRATION_ABSTAIN_BELOW:
        new_verdict = "INSUFFICIENT_EVIDENCE"

    note = (
        f" [FL calibration] LoRA (học từ feedback) ước lượng P(hallucination)="
        f"{p_hall:.2f}, bất đồng với verdict {result.verdict} -> confidence "
        f"{result.confidence_percent}% → {new_conf}%"
        + (" và hạ xuống INSUFFICIENT_EVIDENCE." if new_verdict != result.verdict else ".")
    )
    return dataclasses.replace(
        result,
        verdict=new_verdict,
        confidence_percent=new_conf,
        explanation=result.explanation + note,
    )

