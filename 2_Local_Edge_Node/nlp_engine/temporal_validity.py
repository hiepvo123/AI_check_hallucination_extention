"""
Temporal Validity — trục "tính hạn dụng thông tin theo thời gian"
====================================================================
Bản PRODUCTION (2026-09-26) — nối vào news_verifier.py thật, khác với
temporal_validity_prototype.py (chỉ là bản MÔ PHỎNG minh hoạ cơ chế, không
được import bởi production code). Logic classify_volatility() ở đây là bản
port SẠCH từ prototype, giữ nguyên đúng cơ chế đã trình bày ở mục 10 của
claude/ke-hoach-ky-thuat-extension-kiem-chung.md (project Thesis).

LÝ DO NỐI VÀO PRODUCTION (2026-09-26): kiểm thử tay trên tiện ích mở rộng
thật với claim "giá vàng hôm nay" cho thấy đúng lỗi mà trục này được thiết
kế để sửa — các bài báo cũ (25/2/2026, 12/6/2026) về giá vàng bị NLI so
khớp và tính vào công thức đồng thuận y hệt bài mới, làm sai lệch confidence%
cho một claim vốn biến động theo giờ/ngày. Trước bản cập nhật này,
temporal_validity_prototype.py mới chỉ là thiết kế minh hoạ, CHƯA từng được
gọi bởi news_verifier.py thật.

Cơ sở khoa học (chi tiết đầy đủ: mục 5 của
claude/related-work-search-augmented-verification.md, project Thesis):
- Allein et al., "Implicit Temporal Reasoning for Evidence-Based
  Fact-Checking" (Findings of EACL 2023): gán timestamp cho claim/evidence
  giúp xác minh chính xác hơn (+9% Micro F1, +15% Macro F1 trên MultiFC).
- Kasai et al., "RealTime QA: What's the Answer Right Now?" (NeurIPS 2023):
  ưu tiên evidence MỚI NHẤT cho câu trả lời biến đổi theo thời gian.
- Strong & Vlachos, "TSVer: A Benchmark for Fact Verification Against
  Time-Series Evidence" (EMNLP 2025): claim có "khung thời gian hiệu lực"
  riêng, model SOTA vẫn chỉ đạt 63.57% accuracy trên bài toán này (tự nó là
  bằng chứng bài toán NÀY CÒN KHÓ, ngưỡng NEWS_VOLATILE_STALE_HOURS ở
  configs/config.py CẦN validate thực nghiệm, không phải số chắc chắn đúng).

GIỚI HẠN QUAN TRỌNG (nói rõ, không suy đoán): classify_volatility() ở đây
vẫn là heuristic từ khoá theo MẶC ĐỊNH (giống v1 domain_router trước khi có
v2/v3) — CHƯA phải model học máy.

CẬP NHẬT (2026-09-26, lần 4 — theo yêu cầu người dùng "dùng phương pháp của
các paper mình bàn, bỏ mấy cái không có căn cứ đi"): đã THÊM chế độ NLI
zero-shot entailment (`classify_volatility_nli()`), TÁI SỬ DỤNG Y HỆT cơ chế
đã dùng cho `domain_router.py` v3 — cùng 1 NLI CrossEncoder singleton
(NLI_MODEL_NAME trong detector.py), cùng phương pháp:

  Yin, W., Hay, J., & Roth, D. (2019). "Benchmarking Zero-shot Text
  Classification: Datasets, Evaluation and Entailment Approach."
  EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1404/

— coi claim là premise, mỗi nhãn (ỔN ĐỊNH / BIẾN ĐỘNG) là 1 hypothesis theo
template cố định, đo entailment probability thay vì so khớp từ khoá bề mặt.
Đây là lựa chọn THAY THẾ có căn cứ khoa học rõ ràng cho danh sách từ khoá
VOLATILE_KEYWORDS bên dưới — ĐÚNG NHƯ domain_router.py v3 đã làm với bài
toán phân loại domain (news/textbook), nay áp dụng lại cho bài toán phân
loại khác (ổn định/biến động) bằng CHÍNH kỹ thuật đó, không phải tự bịa
thêm 1 phương pháp mới.

VÌ SAO VẪN GIỮ "keyword" LÀM MẶC ĐỊNH (không đổi ngay theo yêu cầu "bỏ cái
không có căn cứ"): "có căn cứ khoa học" (paper method) và "chính xác hơn
trong thực tế" là HAI TRỤC KHÁC NHAU — domain_router.py v3 dùng ĐÚNG kỹ
thuật này cho bài toán domain routing nhưng CŨNG CHƯA được đặt làm mặc định,
vì (a) model NLI (cross-encoder/nli-MiniLM2-L6-H768) là model TIẾNG ANH,
chưa fine-tune tiếng Việt, và (b) chưa có benchmark có nhãn thật để đo xem
zero-shot entailment có thực sự vượt heuristic từ khoá trên claim tiếng Việt
hay không. Đổi mặc định mà chưa đo là ĐÁNH ĐỔI 1 rủi ro (từ khoá bỏ sót/bắt
nhầm) lấy 1 rủi ro KHÁC chưa biết độ lớn (model tiếng Anh áp cho tiếng Việt)
— không phải một sự cải thiện chắc chắn. Giữ nguyên kỷ luật "không đổi mặc
định khi chưa validate" đã áp dụng nhất quán cho DOMAIN_ROUTER_MODE và mọi
ngưỡng khác trong hệ thống. Chọn qua TEMPORAL_VOLATILITY_MODE trong
client_config.txt — xem test_temporal_volatility_nli.py.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional, Tuple


class Volatility(Enum):
    STABLE = "on_dinh"      # so lieu da chot, su kien lich su, van ban da ky...
    VOLATILE = "bien_dong"  # du bao, ty so, gia real-time, tinh huong khan cap dang tiep dien


# ==========================================================================
# Chế độ "keyword" (v1, MẶC ĐỊNH hiện tại — xem GIỚI HẠN QUAN TRỌNG ở trên)
# ==========================================================================

# Heuristic từ khoá đơn giản để phân loại. Danh sách gốc từ
# temporal_validity_prototype.py, CỘNG 1 sửa khi port sang production
# (2026-09-26): phát hiện qua chính unit test của bản cập nhật này — "giá hôm
# nay" là cụm CỐ ĐỊNH, không khớp "giá VÀNG hôm nay" hay "giá XĂNG hôm nay"
# (có từ chen giữa "giá" và "hôm nay"), tức là bỏ sót đúng loại claim ví dụ
# của người dùng ("giá vàng hôm nay"). Thêm từ khoá rời "hôm nay" để bắt rộng
# hơn — nhất quán với domain_router.py v1 (NEWS_KEYWORDS đã dùng "hôm nay"
# đứng một mình, không phải cụm cố định). Giữ nguyên "giá hôm nay" (thừa
# nhưng vô hại) để không xoá gì khỏi bản gốc.
VOLATILE_KEYWORDS = [
    "dự báo", "dự kiến", "sắp", "sẽ vào", "đang", "hiện tại", "vừa mới",
    "tỷ số", "giá hôm nay", "hôm nay", "cập nhật", "trực tiếp", "khẩn cấp",
    "diễn biến",
    # Mở rộng nhận diện tin giá cả / kỳ điều hành biến động theo chu kỳ ngắn
    "giá xăng", "xăng e5", "xăng ron", "dầu diesel", "dầu hỏa", "dầu mazut",
    "kỳ điều hành", "liên bộ công thương", "sau điều chỉnh", "điều chỉnh tăng",
    "điều chỉnh giảm", "giá bán lẻ tối đa", "chiều nay", "sáng nay", "tối nay",
    "hôm qua", "ngày mai", "mới nhất", "vừa công bố", "từ 15h", "lúc 15h",
    "lúc 15:00", "tỷ giá hôm nay", "lãi suất hôm nay",
]


def _classify_volatility_keyword(claim_text: str) -> Volatility:
    """v1 — khớp từ khoá bề mặt, KHÔNG có căn cứ khoa học cụ thể (tự đặt ra
    làm điểm khởi đầu) — logic gốc, không đổi."""
    text = claim_text.lower()
    return Volatility.VOLATILE if any(kw in text for kw in VOLATILE_KEYWORDS) else Volatility.STABLE


# ==========================================================================
# Chế độ "nli_entailment" (v2, MỚI 2026-09-26 — xem docstring đầu file để
# biết căn cứ khoa học: Yin, Hay & Roth 2019, cùng kỹ thuật domain_router.py v3)
# ==========================================================================

NLI_HYPOTHESIS_STABLE = (
    "Câu này nói về thông tin ổn định, không thay đổi trong thời gian ngắn."
)
NLI_HYPOTHESIS_VOLATILE = (
    "Câu này nói về thông tin có thể thay đổi nhanh theo thời gian, như dự "
    "báo, giá cả, tỷ số, hoặc diễn biến đang tiếp diễn."
)


def _softmax(logits) -> list:
    import numpy as np
    e = np.exp(np.asarray(logits) - np.max(logits))
    return (e / e.sum()).tolist()


def _nli_entailment_prob(premise: str, hypothesis: str) -> Optional[float]:
    """Chạy 1 cặp (premise, hypothesis) qua NLI CrossEncoder, trả về xác suất
    ENTAILMENT. TÁI SỬ DỤNG đúng 1 model singleton đã có sẵn trong
    detector.py (giống hệt domain_router.py::_nli_entailment_probs) — KHÔNG
    load thêm bản thứ 2. Trả None nếu model chưa cài được (sentence-transformers
    thiếu), để caller tự quyết định fallback."""
    import nlp_engine.detector as detector

    detector._load_model()
    if detector._model == "fallback":
        return None

    # Thứ tự nhãn giống HẾT detector.py/domain_router.py: 0=CONTRADICTION,
    # 1=ENTAILMENT, 2=NEUTRAL.
    scores = detector._model.predict([[premise, hypothesis]])[0]
    probs = _softmax(scores)
    return float(probs[1])


def classify_volatility_nli(claim_text: str) -> Tuple[Volatility, dict]:
    """v2 — zero-shot NLI entailment (Yin, Hay & Roth 2019 — xem docstring
    đầu file). Trả về (Volatility, debug_dict) — debug_dict minh bạch hoá
    entailment probability của cả 2 nhãn, dùng để validate bằng benchmark
    thật trước khi cân nhắc đổi mặc định (xem TEMPORAL_VOLATILITY_NLI_THRESHOLD,
    configs/config.py).

    Nếu NLI model chưa cài được, tự động lùi về _classify_volatility_keyword()
    (giữ đúng tinh thần "luôn có phương án dự phòng an toàn", giống
    domain_router.py::_classify_nli_entailment)."""
    from configs.config import TEMPORAL_VOLATILITY_NLI_THRESHOLD

    stable_p = _nli_entailment_prob(claim_text, NLI_HYPOTHESIS_STABLE)
    volatile_p = _nli_entailment_prob(claim_text, NLI_HYPOTHESIS_VOLATILE)

    if stable_p is None or volatile_p is None:
        return _classify_volatility_keyword(claim_text), {
            "mode": "nli_entailment",
            "fallback": "nli_model_unavailable_used_keyword",
        }

    debug = {
        "mode": "nli_entailment",
        "stable_entailment": round(stable_p, 4),
        "volatile_entailment": round(volatile_p, 4),
        "threshold": TEMPORAL_VOLATILITY_NLI_THRESHOLD,
    }

    # Nhãn BIẾN ĐỘNG chỉ được chọn khi entailment của nó VƯỢT NGƯỠNG *và*
    # cao hơn entailment của nhãn ỔN ĐỊNH — nếu cả 2 đều thấp hoặc mơ hồ,
    # mặc định về STABLE (rủi ro thấp hơn khi sai: giữ nguyên luật đồng thuận
    # tĩnh còn hơn lọc oan bằng chứng hợp lệ) — cùng chính sách "an toàn khi
    # không chắc" xuyên suốt hệ thống.
    if volatile_p >= TEMPORAL_VOLATILITY_NLI_THRESHOLD and volatile_p > stable_p:
        return Volatility.VOLATILE, debug
    return Volatility.STABLE, debug


# ==========================================================================
# Dispatcher — điểm vào duy nhất mà news_verifier.py gọi, KHÔNG đổi chữ ký
# công khai của classify_volatility() (vẫn trả về Volatility, không phải tuple)
# để KHÔNG phải sửa call site hiện có trong news_verifier.py::decide().
# ==========================================================================

# Minh bạch hoá lần classify gần nhất (giống last_router_debug của
# domain_router.py) — KHÔNG ảnh hưởng giá trị trả về của classify_volatility().
last_volatility_debug: dict = {}


def classify_volatility(claim_text: str) -> Volatility:
    """Trả về Volatility.VOLATILE hoặc Volatility.STABLE. Chọn giữa chế độ
    "keyword" (v1, MẶC ĐỊNH — xem GIỚI HẠN QUAN TRỌNG ở docstring đầu file)
    và "nli_entailment" (v2, MỚI, có căn cứ khoa học — Yin, Hay & Roth 2019)
    qua config TEMPORAL_VOLATILITY_MODE (client_config.txt, không cần sửa
    code)."""
    global last_volatility_debug
    from configs.config import TEMPORAL_VOLATILITY_MODE

    if TEMPORAL_VOLATILITY_MODE == "nli_entailment":
        result, debug = classify_volatility_nli(claim_text)
        last_volatility_debug = debug
        return result

    last_volatility_debug = {"mode": "keyword"}
    return _classify_volatility_keyword(claim_text)


# ==========================================================================
# CẬP NHẬT (2026-10-24, Luận văn Thạc sĩ - Mở rộng Phương pháp Luận):
# Trục Temporal Alignment & Continuous Temporal Decay Kernel
# ==========================================================================

import re
import math
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta, timezone

VN_ZONE = timezone(timedelta(hours=7))


def vn_time(value=None):
    """Naive datetimes represent Vietnam wall time throughout the verifier."""
    if value is None:
        value = datetime.now(VN_ZONE)
    if value.tzinfo is not None:
        return value.astimezone(VN_ZONE).replace(tzinfo=None)
    return value


@dataclass
class TemporalAnchor:
    """Mốc thời gian tường minh trích xuất được từ phát biểu (Claim)
    hoặc bằng chứng (Evidence) — giải quyết bài toán lệch kỳ điều hành (Epoch Mismatch).
    """
    raw_match: str = ""
    exact_date: Optional[date] = None
    exact_time: Optional[Tuple[int, int]] = None
    epoch_name: str = ""                     # vd: "kỳ điều hành 15:00 ngày 22/10/2026"
    resolved_datetime: Optional[datetime] = None
    is_relative: bool = False
    relative_phrase: str = ""                # vd: "hôm nay", "hiện tại", "chiều nay"
    confidence: float = 1.0


def extract_temporal_anchor(
    text: str,
    reference_time: Optional[datetime] = None,
    allow_relative: bool = True,
) -> TemporalAnchor:
    """Trích xuất mốc thời gian tường minh từ văn bản tiếng Việt.
    Nhận diện:
      - Kỳ điều hành: "kỳ điều hành có hiệu lực từ 15:00 ngày 22/10/2026"
      - Giờ và ngày: "15h30 ngày 22/10/2026", "15:00 ngày 22-10-2026"
      - Ngày tháng năm chuẩn: "22/10/2026", "ngày 22 tháng 10 năm 2026"
      - Cụm từ tương đối (chỉ khi allow_relative=True): "hôm nay", "chiều nay", "hiện tại", "hôm qua"
        Khi trích từ snippet bài báo không rõ ngày đăng (allow_relative=False), tuyệt đối KHÔNG
        biến chữ "hôm nay" trong bài báo cũ năm 2024/2025 thành ngày hôm nay (reference_time).
    """
    ref_dt = vn_time(reference_time)
    anchor = TemporalAnchor()
    if not text:
        return anchor

    text_lower = text.lower()
    # Loại bỏ chuỗi đồng hồ header trang báo (vd: "08:01 , 30/10/2026 xã hội chứng khoán...")
    text_lower = re.sub(
        r"\b\d{1,2}:\d{2}\s*,\s*\d{1,2}/\d{1,2}/20\d{2}\s+xã\s+hội\s+chứng\s+khoán",
        "",
        text_lower,
    )

    # 1. Tìm mẫu kỳ điều hành / mốc giờ + ngày: "15:00 ngày 22/10/2026" hoặc "15h ngày 22/10/2026"
    # Prefer effective dates over a dateline or an earlier announcement.
    effective = re.search(r"(?:có hiệu lực|áp dụng|điều chỉnh) (?:kể )?từ\s+", text_lower)
    scope = text_lower[effective.end():] if effective else text_lower
    iso = re.search(r"\b\d{4}-\d\d-\d\dt\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:z|[+-]\d\d:\d\d)?", scope)
    if iso:
        try:
            dt = vn_time(datetime.fromisoformat(iso.group().upper()))
            return TemporalAnchor(raw_match=iso.group(), exact_date=dt.date(),
                                  exact_time=(dt.hour, dt.minute), resolved_datetime=dt,
                                  epoch_name=f"kỳ {dt:%H:%M %d/%m/%Y}")
        except ValueError:
            return anchor
    match = re.search(
        r"(?<![\d/])(?:(?P<iso>\d{4})-(?P<im>\d{2})-(?P<id>\d{2})|"
        r"(?P<day>\d{1,2})[/-](?P<month>\d{1,2})(?:[/-](?P<year>\d{4}))?|"
        r"ngày\s*(?P<vd>\d{1,2})\s*tháng\s*(?P<vm>\d{1,2})(?:\s*năm\s*(?P<vy>\d{4}))?)(?![\d/])",
        scope)
    if match:
        g = match.groupdict()
        year = g["iso"] or g["year"] or g["vy"]
        if year or (allow_relative and (g["vd"] or re.search(r"(ngày|sáng|chiều|tối|hôm|lúc|từ|đến)\s*$", scope[:match.start()]))):
            try:
                day = int(g["id"] or g["day"] or g["vd"])
                month = int(g["im"] or g["month"] or g["vm"])
                d = date(int(year or ref_dt.year), month, day)
                if not year and ref_dt.month == 1 and d.month == 12:
                    d = d.replace(year=d.year-1)
                elif not year and ref_dt.month == 12 and d.month == 1:
                    d = d.replace(year=d.year+1)
            except ValueError:
                return anchor
            anchor.exact_date = d
            anchor.raw_match = match.group()
            anchor.is_relative = not year
    if anchor.exact_date is None and allow_relative:
        for phrase, days in (("hôm kia",2),("hôm qua",1),("hôm nay",0),("hiện tại",0),
                             ("sáng nay",0),("chiều nay",0),("tối nay",0),("ngày mai",-1)):
            if phrase in scope:
                anchor.is_relative = True
                anchor.relative_phrase = anchor.raw_match = phrase
                anchor.exact_date = ref_dt.date()-timedelta(days=days)
                break
    clock = re.search(r"(?<!\d)(\d{1,2})\s*(?::\s*(\d{2})|(?:h|giờ)(?![^\W\d_])(?:\s*(\d{2})(?!\d|/))?)",scope)
    if clock and not anchor.exact_date and allow_relative and (
            effective or re.search(r"\b(?:lúc|từ|đến|vào)\s*$", scope[:clock.start()])):
        anchor.is_relative = True
        anchor.exact_date = ref_dt.date()
        anchor.raw_match = clock.group()
    if anchor.exact_date:
        d = anchor.exact_date
        if clock:
            h, m = int(clock[1]), int(clock[2] or clock[3] or 0)
            if h > 23 or m > 59:
                return TemporalAnchor()
            anchor.exact_time = (h,m)
            anchor.resolved_datetime = datetime(d.year,d.month,d.day,h,m)
            anchor.epoch_name = f"kỳ {h:02d}:{m:02d} {d:%d/%m/%Y}"
        else:
            anchor.resolved_datetime = datetime.combine(d, ref_dt.time() if anchor.relative_phrase else datetime.min.time())
            anchor.epoch_name = f"ngày {d:%d/%m/%Y}"
    return anchor


def evidence_cutoff(anchor, now):
    """Upper publication bound. Calendar-day requests include that whole day."""
    now = vn_time(now)
    if not anchor or not anchor.exact_date:
        return now
    if anchor.exact_time:
        return min(now, vn_time(anchor.resolved_datetime))
    return min(now, datetime.combine(anchor.exact_date, datetime.max.time()))


def calculate_temporal_decay(delta_hours: float, half_life_hours: float = 12.0) -> float:
    """Hàm suy giảm trọng số thời gian liên tục (Continuous Temporal Decay Kernel):
       w(Δt) = exp( - ln(2)/T_half * max(0, Δt) )
    
    Đặc tính toán học:
      - Δt = 0 (bằng chứng cùng thời điểm / kỳ điều hành): w = 1.0 (trọng số tối đa)
      - Δt = T_half (ví dụ 12h cho giá xăng/vàng): w = 0.5 (giảm một nửa)
      - Δt = 2 * T_half (24h): w = 0.25 (còn 1/4)
      - Δt = 4 * T_half (48h): w = 0.0625 (gần như bị triệt tiêu khỏi đồng thuận MAFC)
    """
    if delta_hours <= 0:
        return 1.0
    half_life = max(0.1, half_life_hours)
    decay_rate = math.log(2.0) / half_life
    w = math.exp(-decay_rate * delta_hours)
    return round(float(w), 4)


def compare_temporal_epochs(claim_anchor: TemporalAnchor, evidence_anchor: TemporalAnchor, superseded_day_threshold: int = 2) -> Tuple[str, float]:
    """So sánh quan hệ giữa mốc thời gian của Claim và Evidence:
    Trong thị trường biến động (xăng dầu, giá vàng, tỷ giá), một kỳ điều hành
    thường kéo dài từ 1 ngày (vàng) đến 7 ngày (xăng dầu).
    - delta_days >= superseded_day_threshold (mặc định 2 ngày, vd: 7 ngày trước):
      -> SUPERSEDED_EPOCH (Kỳ điều hành cũ đã bị kỳ mới thay thế).
    - delta_days trong khoảng [0, superseded_day_threshold - 1] (vd: thông báo hôm qua áp dụng cho hôm nay):
      -> MATCHING_EPOCH (Kỳ điều hành đang có hiệu lực).
    - delta_days < 0:
      -> NEWER_EVIDENCE.
    """
    timed = (claim_anchor.exact_time and evidence_anchor.exact_time
             and claim_anchor.resolved_datetime and evidence_anchor.resolved_datetime)
    if claim_anchor.exact_date and evidence_anchor.exact_date and not timed:
        delta_days = (claim_anchor.exact_date - evidence_anchor.exact_date).days
        if delta_days >= superseded_day_threshold:
            return "SUPERSEDED_EPOCH", float(delta_days)
        elif delta_days >= 0:
            return "MATCHING_EPOCH", float(delta_days)
        else:
            return "NEWER_EVIDENCE", float(abs(delta_days))

    if claim_anchor.resolved_datetime and evidence_anchor.resolved_datetime:
        delta_h = (vn_time(claim_anchor.resolved_datetime) - vn_time(evidence_anchor.resolved_datetime)).total_seconds() / 3600.0
        if delta_h >= superseded_day_threshold * 24.0:
            return "SUPERSEDED_EPOCH", delta_h / 24.0
        elif delta_h >= 0:
            return "MATCHING_EPOCH", delta_h / 24.0
        else:
            return "NEWER_EVIDENCE", abs(delta_h) / 24.0

    return "INDETERMINATE", 0.0
