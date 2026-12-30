"""
Normative, Multi-Attribute & Lex Posterior Contrast for Vietnamese Legal Domain
================================================================================
Lớp đối soát quy phạm, đa thuộc tính pháp lý (tiền phạt, lãi suất pháp định, tuổi nghỉ hưu,
thời hạn tù, chế tài bổ sung) và hiệu lực văn bản theo thời gian (Lex Posterior) cho Case Study Pháp luật.

Cơ sở lý thuyết & thực tiễn:
1. Glockner et al. (ACL 2018), Naik et al. (COLING 2018): Các mô hình Cross-Encoder NLI tổng quát
   thường bị nhiễu do hiện tượng lexical overlap trên các câu có cấu trúc tương đồng,
   dẫn đến việc chấm sai (false entailment hoặc false contradiction) khi chỉ khác nhau về con số.
2. Thiết kế Schema-Driven tổng quát hóa (Generalizable Legal Attribute Contrast):
   Thay vì chỉ xử lý một loại câu hỏi, module chuẩn hóa đối soát pháp lý thành 5 lớp thuộc tính:
   - Lớp A (Normative Grounding Query): Tách văn bản luật, điều khoản, chủ thể, hành vi; loại bỏ số bịa đặt.
   - Lớp B (Scope & Entity Alignment): Lọc lệch chủ thể phương tiện (ô tô vs xe máy) và lệch hành vi.
   - Lớp C (Multi-Attribute Numerical/Interval Contrast):
     * C1: Khoảng tiền phạt hành chính (VND) — Nghị định 100/2019/NĐ-CP, Nghị định 168/2024/NĐ-CP...
     * C2: Thời hạn phạt tù / cải tạo (tháng/năm) — Bộ luật Hình sự.
     * C3: Trần lãi suất pháp định (%/năm) — Điều 468 Bộ luật Dân sự 2015 (tối đa 20%/năm).
     * C4: Độ tuổi pháp định / Tuổi nghỉ hưu (tuổi) — Điều 169 Bộ luật Lao động 2019 (nam 62, nữ 60).
   - Lớp D (Supplementary Sanction Contrast): Đối soát chế tài bổ sung (tịch thu xe vs tước/trừ điểm GPLX).
   - Lớp E (Lex Posterior & Fact-Correction Generator): Cảnh báo văn bản được sửa đổi/thay thế
     (vd NĐ 100/2019 -> NĐ 168/2024) và tự động sinh câu đính chính số liệu chuẩn từ nguồn Tier 1.
"""

from __future__ import annotations
import re
from typing import Dict, List, Optional, Tuple, Set


# 1. Từ điển chuẩn hoá chủ thể phương tiện / người tham gia quan hệ pháp luật
SUBJECT_MAPPINGS = {
    "motorbike": [
        "xe máy", "xe mô tô", "mô tô", "xe gắn máy", "xe hai bánh", "xe 2 bánh",
        "xe máy điện", "người đi xe máy", "người điều khiển xe mô tô", "người lái xe máy"
    ],
    "car": [
        "ô tô", "xe ô tô", "xe hơi", "xe con", "xe tải", "xe khách",
        "người đi ô tô", "người điều khiển xe ô tô", "người lái ô tô"
    ],
    "bicycle": [
        "xe đạp", "xe đạp điện", "xe thô sơ", "người đi xe đạp"
    ],
    "pedestrian": [
        "người đi bộ", "đi bộ qua đường"
    ],
    "special_vehicle": [
        "xe máy chuyên dùng", "máy kéo", "xe chuyên dùng"
    ],
}

# 2. Nhóm các hành vi vi phạm / chế định pháp luật đa lĩnh vực (Giao thông, Dân sự, Lao động, Hình sự)
COMMON_LEGAL_ACTS = {
    "traffic_light": [
        "vượt đèn đỏ", "vượt đèn vàng", "không chấp hành hiệu lệnh của đèn",
        "hiệu lệnh của đèn tín hiệu", "lỗi vượt đèn", "tín hiệu của đèn giao thông"
    ],
    "alcohol": [
        "nồng độ cồn", "rượu bia", "uống rượu", "uống bia", "say xỉn", "khí thở có nồng độ cồn"
    ],
    "speeding": [
        "quá tốc độ", "chạy quá tốc độ", "vượt quá tốc độ"
    ],
    "helmet": [
        "mũ bảo hiểm", "nón bảo hiểm", "không đội mũ"
    ],
    "wrong_way": [
        "ngược chiều", "đường một chiều", "đi ngược chiều"
    ],
    "swerving": [
        "lạng lách", "đánh võng"
    ],
    "license": [
        "quên bằng lái", "không có bằng lái", "không mang giấy phép lái xe", "quên giấy phép lái xe"
    ],
    "phone": [
        "dùng điện thoại", "sử dụng điện thoại", "dùng tay sử dụng điện thoại"
    ],
    "parking": [
        "dừng xe trái phép", "đỗ xe trái phép", "dừng đỗ", "quay đầu xe trong khu vực"
    ],
    "railroad": [
        "đường ngang", "đường sắt", "vượt rào chắn đường ngang"
    ],
    "priority_vehicle": [
        "không nhường đường cho xe ưu tiên", "cản trở xe ưu tiên"
    ],
    "civil_interest_rate": [
        "lãi suất", "lãi suất vay", "lãi suất theo thỏa thuận", "cho vay", "điều 468"
    ],
    "labor_retirement_age": [
        "tuổi nghỉ hưu", "nghỉ hưu", "điều 169", "lao động nam", "lao động nữ"
    ],
}

# 3. Cơ sở dữ liệu tri thức về sự kế thừa/thay thế văn bản QPPL (Lex Posterior Derogat Legi Priori)
LEGAL_SUPERSESSION_MAP = {
    "100/2019/nđ-cp": {
        "superseded_by": "Nghị định 168/2024/NĐ-CP",
        "effective_date": "01/01/2025",
        "note": (
            "[Lưu ý Hiệu lực Pháp lý - Lex Posterior] Mức xử phạt vi phạm giao thông đường bộ tại "
            "Nghị định 100/2019/NĐ-CP (sửa đổi bởi NĐ 123/2021/NĐ-CP) đã được thay thế bởi "
            "Nghị định 168/2024/NĐ-CP (có hiệu lực từ 01/01/2025, nâng mức phạt xe máy vượt đèn đỏ lên 4 - 6 triệu đồng)."
        ),
    }
}


def _normalize_text(text: str) -> str:
    """Chuẩn hoá ký tự gạch ngang unicode và tránh nhận nhầm 'xe máy chuyên dùng' thành 'xe máy'."""
    text = (text or "").replace("–", "-").replace("—", "-").replace("−", "-")
    return text.replace("xe máy chuyên dùng", "phương tiện chuyên dùng")


def _extract_subjects(text: str) -> Set[str]:
    """Nhận diện các chủ thể phương tiện/người tham gia giao thông trong văn bản."""
    text_norm = _normalize_text(text).lower()
    detected = set()
    for subj_type, keywords in SUBJECT_MAPPINGS.items():
        if subj_type == "special_vehicle":
            continue
        for kw in keywords:
            if kw in text_norm:
                detected.add(subj_type)
                break
    return detected


def detect_acts(text: str) -> Set[str]:
    """Nhận diện các nhóm hành vi vi phạm / chế định pháp luật trong văn bản."""
    text_lower = _normalize_text(text).lower()
    detected = set()
    for act_group, keywords in COMMON_LEGAL_ACTS.items():
        if any(kw in text_lower for kw in keywords):
            detected.add(act_group)
    return detected


# Từ khóa khung hành chính / lập pháp chung (xuất hiện ở hầu hết các đạo luật Quốc hội thông qua,
# KHÔNG dùng một mình để kết luận hai văn bản cùng nói về một đạo luật chuyên ngành)
LEGISLATIVE_BOILERPLATE_TOKENS: Set[str] = {
    "luật", "bộ", "nghị", "định", "thông", "tư", "quyết", "pháp", "lệnh", "hiến", "chương",
    "điều", "khoản", "điểm", "mục", "phần", "gồm", "bao", "sửa", "đổi", "bổ", "sung",
    "quốc", "hội", "khóa", "kỳ", "họp", "thứ", "nhất", "thông", "qua", "biểu", "quyết",
    "hiệu", "lực", "thi", "hành", "kể", "ban", "quy", "nhà", "nước", "chính", "phủ",
    "việt", "nam", "dự", "thảo", "án", "trình", "tiếp", "thu", "chỉnh", "lý", "giải",
    "ngày", "tháng", "năm", "số", "mới", "cũ", "hiện", "này", "đó", "các", "của", "và",
    "về", "cho", "với", "trong", "tại", "từ", "đến", "được", "đã", "sẽ", "đang", "có", "là",
}

_NAMED_LAW_PATTERN = re.compile(
    r"(?<!pháp\s)(?<!kỷ\s)(?<!quy\s)(?<!đúng\s)(?<!trái\s)\b(?:bộ\s+luật|luật)\s+"
    r"([a-zA-ZÀ-ỹ0-9,\s\-]{3,95}?)"
    r"(?=\s*(?:\(|số\s+\d|năm\s+(?:19|20)\d{2}\b|ngày\s+\d|khóa\s+[ivx\d]+\b|"
    r"được\s+quốc\s+hội|do\s+quốc\s+hội|quốc\s+hội\s+(?:khóa|thông\s+qua)|"
    r"đã\s+|sẽ\s+|vừa\s+|mới\s+(?:sửa|ban|siết|quy|được|chỉ)|"
    r"có\s+hiệu\s+lực|gồm\s+\d|bao\s+gồm\s+\d|quy\s+định|mở\s+rộng|tăng\s+cường|"
    r"bổ\s+sung\s+quy\s+định|sửa\s+đổi\s+thế\s+nào|sửa\s+đổi\s*,?\s*bổ\s+sung\s+một\s+số\s+điều|"
    r"sửa\s+đổi\b|này\b|hiện\s+hành\b|cũ\b|[.;:\n!?]|-\s+luật|$))",
    re.IGNORECASE,
)

_LAW_TITLE_STOPWORDS = {
    "luật", "bộ", "về", "của", "và", "các", "những", "một", "số", "điều",
    "sửa", "đổi", "bổ", "sung", "việt", "nam", "năm", "dự", "thảo", "án",
    "này", "mới", "cũ", "hiện", "hành", "sư", "gia", "học", "lệ", "tục", "định",
}


def extract_named_law_titles(text: str) -> List[str]:
    """Trích xuất danh sách tên gọi các Luật / Bộ luật cụ thể xuất hiện trong văn bản (hỗ trợ cả dấu phẩy)."""
    if not text:
        return []
    norm = _normalize_text(text)
    titles: List[str] = []
    for m in _NAMED_LAW_PATTERN.finditer(norm):
        raw = m.group(1).strip(" ,-")
        raw_l = raw.lower()
        if not raw or len(raw_l) < 3:
            continue
        # Bỏ qua các từ ghép thông thường không phải tên đạo luật ('luật sư', 'luật gia', 'luật này'...)
        first_tok = raw_l.split()[0].strip(",")
        if first_tok in {"sư", "gia", "học", "lệ", "tục", "định", "này", "đó", "mới", "cũ", "số", "gồm", "có", "đã", "sẽ"}:
            continue
        # Bỏ các đuôi năm lẻ ở cuối tên luật (vd 'Bộ luật Dân sự 2015' -> 'Dân sự')
        raw_clean = re.sub(r"\s+(?:19|20)\d{2}$", "", raw).strip(" ,-")
        if len(raw_clean) >= 3:
            titles.append(raw_clean)
    return titles


def _law_title_tokens(title: str) -> Set[str]:
    toks = re.findall(r"[a-zA-ZÀ-ỹ]+", title.lower())
    return {t for t in toks if len(t) >= 2 and t not in _LAW_TITLE_STOPWORDS}


def compute_substantive_legal_overlap(evidence_text: str, claim: str) -> float:
    """
    Tính tỷ lệ trùng khớp từ khóa CHUYÊN MÔN của Claim trong Evidence,
    sau khi đã loại bỏ từ khóa khung lập pháp chung (Quốc hội, khóa, thông qua, chương, điều, hiệu lực...).
    Giúp chặn triệt để hiện tượng 'Luật Tín ngưỡng, tôn giáo (sửa đổi) gồm 9 chương 61 điều'
    đạt 87%-98% khi hỏi về 'Luật Hiến, lấy, ghép mô... (sửa đổi) gồm 7 chương 39 điều'.
    """
    c_norm = _normalize_text(claim).lower()
    e_norm = _normalize_text(evidence_text).lower()
    all_c_words = [w for w in re.findall(r"[a-zA-ZÀ-ỹ]+", c_norm) if len(w) >= 2]
    substantive_c = [
        w for w in all_c_words
        if w not in LEGISLATIVE_BOILERPLATE_TOKENS and not re.fullmatch(r"[ivxlcdm]+", w)
    ]
    # Nếu câu quá ngắn chỉ toàn thuật ngữ chung, lùi về tập từ nội dung thông thường
    target_tokens = substantive_c if len(substantive_c) >= 2 else [
        w for w in all_c_words if w not in {"và", "của", "các", "có", "được", "trong", "tại", "cho", "với", "là", "về", "từ", "đến"}
    ]
    if not target_tokens:
        return 0.0
    e_word_set = set(re.findall(r"[a-zA-ZÀ-ỹ]+", e_norm))
    matched = sum(1 for w in target_tokens if w in e_word_set)
    return matched / len(target_tokens)


def make_legal_search_query(claim: str) -> str:
    """
    Tạo truy vấn tìm kiếm quy phạm (Normative Grounding Query).
    Trích xuất: [Số hiệu Điều/Văn bản luật đầy đủ kể cả dấu phẩy] + [Chủ thể] + [Hành vi/Chế định]
    Loại bỏ các con số suy đoán/bịa đặt trong claim để công cụ tìm kiếm trả về đúng điều luật gốc.
    """
    parts = []
    # 1. Trích xuất Điều khoản & Văn bản luật (Điều X, Nghị định, Bộ luật, Luật, Thông tư)
    article_match = re.search(r"(Điều\s+\d+)", claim, re.IGNORECASE)
    if article_match:
        parts.append(article_match.group(1).strip())

    decree_or_circ = re.search(
        r"(Nghị định\s+\d+/\d+/[A-ZĐ-]+|Thông tư\s+\d+/\d+/[A-ZĐ-]+)",
        claim, re.IGNORECASE
    )
    law_titles = extract_named_law_titles(claim)
    if decree_or_circ:
        parts.append(decree_or_circ.group(1).strip())
    elif law_titles:
        prefix = "Bộ luật" if re.search(r"\bbộ\s+luật\b", claim, re.IGNORECASE) else "Luật"
        parts.append(f"{prefix} {law_titles[0]}")
        if "sửa đổi" in claim.lower():
            parts.append("sửa đổi")
        if "thông qua" in claim.lower():
            parts.append("Quốc hội thông qua")

    # 2. Trích xuất chủ thể phương tiện (nếu là giao thông)
    subjs = _extract_subjects(claim)
    if "motorbike" in subjs:
        parts.append("xe máy")
    elif "car" in subjs:
        parts.append("ô tô")
    elif "bicycle" in subjs:
        parts.append("xe đạp")
    elif "pedestrian" in subjs:
        parts.append("người đi bộ")

    # 3. Trích xuất hành vi vi phạm hoặc chế định pháp lý
    acts = detect_acts(claim)
    if "traffic_light" in acts:
        parts.append("vượt đèn đỏ mức phạt")
    elif "alcohol" in acts:
        parts.append("nồng độ cồn mức phạt")
    elif "speeding" in acts:
        parts.append("quá tốc độ mức phạt")
    elif "helmet" in acts:
        parts.append("mũ bảo hiểm mức phạt")
    elif "wrong_way" in acts:
        parts.append("ngược chiều mức phạt")
    elif "swerving" in acts:
        parts.append("lạng lách đánh võng mức phạt")
    elif "license" in acts:
        parts.append("giấy phép lái xe mức phạt")
    elif "phone" in acts:
        parts.append("dùng điện thoại mức phạt")
    elif "civil_interest_rate" in acts:
        parts.append("lãi suất theo thỏa thuận không được vượt quá bao nhiêu phần trăm")
    elif "labor_retirement_age" in acts:
        parts.append("tuổi nghỉ hưu trong điều kiện lao động bình thường nam nữ")

    if len(parts) >= 2:
        return " ".join(parts)
    return claim


def is_legal_mismatch(evidence_text: str, claim: str) -> bool:
    """
    Kiểm tra xem Evidence có bị lệch ngữ cảnh pháp lý (sai Tên Luật, sai phân ngành y sinh,
    sai hành vi/chế định, sai chủ thể, hoặc sai văn bản nghị định) so với Claim hay không.
    """
    if not evidence_text or not claim:
        return False

    c_norm = _normalize_text(claim).lower()
    e_norm = _normalize_text(evidence_text).lower()

    c_acts = detect_acts(claim)
    e_acts = detect_acts(evidence_text)
    c_subjs = _extract_subjects(claim)
    e_subjs = _extract_subjects(evidence_text)

    # 0. Kiểm tra lệch văn bản Nghị định cụ thể (vd Claim hỏi Nghị định 168 nhưng bài chỉ nói Nghị định 100/123)
    c_decree_nums = set(re.findall(r"(?:nghị định|nđ)\s*(\d+)\b", c_norm))
    e_decree_nums = set(re.findall(r"(?:nghị định|nđ)\s*(\d+)\b", e_norm))
    if c_decree_nums:
        if e_decree_nums and not (c_decree_nums & e_decree_nums):
            return True
        if "168" in c_decree_nums and "168" not in e_norm:
            return True

    # 0b. Kiểm tra lệch Tên Luật / Bộ luật cụ thể (vd Claim hỏi 'Luật Hiến, lấy, ghép mô...' nhưng
    #     Evidence lại nói về 'Luật Tín ngưỡng, tôn giáo' hoặc một đạo luật khác hẳn)
    c_law_titles = extract_named_law_titles(claim)
    e_law_titles = extract_named_law_titles(evidence_text)
    if c_law_titles and e_law_titles:
        c_law_toks: Set[str] = set()
        for t in c_law_titles:
            c_law_toks |= _law_title_tokens(t)
        e_law_tok_sets = [_law_title_tokens(t) for t in e_law_titles if _law_title_tokens(t)]
        if len(c_law_toks) >= 2 and e_law_tok_sets:
            any_title_shared = any(bool(c_law_toks & etoks) for etoks in e_law_tok_sets)
            if not any_title_shared:
                e_all_words = set(re.findall(r"[a-zA-ZÀ-ỹ]+", e_norm))
                coverage_in_body = len(c_law_toks & e_all_words) / len(c_law_toks)
                if coverage_in_body < 0.40:
                    return True

    # 0c. Chặn nhầm lẫn chế định Y sinh: Hiến, lấy, ghép mô/tạng/xác vs Thụ tinh ống nghiệm (tinh trùng, noãn, phôi)
    organ_kws = ("ghép mô", "ghép tạng", "hiến tạng", "bộ phận cơ thể", "lấy xác", "hiến xác", "hiến, lấy xác")
    ivf_kws = ("tinh trùng", "noãn", "phôi", "thụ tinh trong ống nghiệm", "thụ tinh nhân tạo", "mang thai hộ")
    if any(k in c_norm for k in organ_kws) and not any(k in c_norm for k in ivf_kws):
        if any(k in e_norm for k in ivf_kws) and not any(k in e_norm for k in organ_kws):
            return True

    # 1. Sai hành vi / chế định
    if c_acts:
        if e_acts and not (c_acts & e_acts):
            return True
        if not (c_acts & e_acts):
            return True
        if "traffic_light" in c_acts and "railroad" not in c_acts and "railroad" in e_acts:
            return True

    # 2. Sai chủ thể phương tiện
    if c_subjs:
        if e_subjs and not (c_subjs & e_subjs):
            return True

    return False


def _parse_val(num_str: str, unit_str: str) -> Optional[float]:
    """Chuyển đổi số và đơn vị tiền tệ tiếng Việt sang số nguyên VND (hỗ trợ cả '800.000 đồng' và '0,8 triệu đồng')."""
    s = num_str.strip()
    if "." in s and "," not in s:
        parts = s.split(".")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
            clean = s.replace(".", "")
        else:
            clean = s
    elif "," in s and "." not in s:
        parts = s.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
            clean = s.replace(",", "")
        else:
            clean = s.replace(",", ".")
    else:
        clean = s.replace(".", "").replace(",", ".")
    try:
        val = float(clean)
    except ValueError:
        return None
    unit_str = unit_str.lower() if unit_str else ''
    if 'triệu' in unit_str or 'tr' in unit_str:
        if val < 1000:
            val *= 1_000_000
    elif 'tỷ' in unit_str:
        if val < 1000:
            val *= 1_000_000_000
    elif 'nghìn' in unit_str or 'ngàn' in unit_str or 'k' in unit_str:
        if val < 1000:
            val *= 1_000
    return val


def extract_fines(text: str) -> List[Tuple[float, float]]:
    """
    Trích xuất khoảng tiền phạt (VND) từ văn bản.
    BẮT BUỘC phải có đơn vị tiền tệ ở giá trị cận trên (đồng/triệu/tỷ...).
    """
    text_lower = _normalize_text(text).lower()
    ranges: List[Tuple[float, float]] = []

    range_pattern = re.compile(
        r'(?:từ|lên|mức|là|không\s*phải|phạt\s*(?:tiền)?\s*(?:từ|là)?|khoảng|\b)\s*([0-9\.,]+)\s*(triệu|tr|nghìn|ngàn|k|tỷ|đồng|đ)?\s*(?:đến|-)\s*([0-9\.,]+)\s*(triệu|tr|nghìn|ngàn|k|tỷ|đồng|đ)',
        re.IGNORECASE
    )
    for low_s, low_u, high_s, high_u in range_pattern.findall(text_lower):
        default_unit = high_u
        v1 = _parse_val(low_s, low_u or default_unit)
        v2 = _parse_val(high_s, high_u)
        if v1 is not None and v2 is not None:
            ranges.append((min(v1, v2), max(v1, v2)))

    if not ranges:
        single_pattern = re.compile(
            r'(?:phạt\s*tiền|bị\s*phạt|mức\s*phạt)\s*(?:là|khoảng|mức|tới|lên\s*đến|lên\s*tới)?\s*([0-9\.,]+)\s*(triệu|tr|nghìn|ngàn|k|tỷ|đồng|đ)',
            re.IGNORECASE
        )
        for s_num, s_unit in single_pattern.findall(text_lower):
            v = _parse_val(s_num, s_unit)
            if v is not None:
                ranges.append((v, v))

    return ranges


def extract_fines_for_subject(text: str, target_subjects: Set[str], claim: str = "") -> List[Tuple[float, float]]:
    """Trích xuất mức phạt theo từng câu/mệnh đề, chỉ giữ lại mức phạt gắn đúng với chủ thể và tình tiết mục tiêu."""
    if not text:
        return []

    norm_text = _normalize_text(text)
    claim_lower = _normalize_text(claim).lower()
    claim_has_accident = "tai nạn" in claim_lower
    is_nd168_claim = "168" in claim_lower
    is_traffic_light_claim = "traffic_light" in detect_acts(claim)
    # Chỉ tách theo dấu chấm câu hoặc xuống dòng (không tách theo ';' vì văn bản luật dùng ';' nối các điểm của cùng 1 chủ thể phương tiện)
    clauses = re.split(r'[\.\n]', norm_text)
    matched_fines: List[Tuple[float, float]] = []

    for cl in clauses:
        cl_clean = cl.strip()
        if not cl_clean:
            continue
        cl_lower = cl_clean.lower()
        # Nếu claim không hỏi tình tiết tăng nặng 'gây tai nạn giao thông', bỏ qua mệnh đề phạt gây tai nạn
        if not claim_has_accident and "gây tai nạn" in cl_lower:
            continue
        # Nếu mệnh đề đang nhắc lại mức phạt cũ để so sánh ('trước đây', 'mức cũ', 'nghị định 100') khi claim hỏi NĐ 168
        if is_nd168_claim and any(old_kw in cl_lower for old_kw in ["trước đây", "mức cũ", "quy định cũ", "nghị định 100", "nđ 100", "năm 2024"]):
            continue
        cl_subjs = _extract_subjects(cl_clean)
        fines = extract_fines(cl_clean)
        if not fines:
            continue

        # Nếu có chủ thể mục tiêu (vd xe máy), mệnh đề không được chứa chủ thể phương tiện khác (vd ô tô) mà thiếu chủ thể mục tiêu
        if target_subjects:
            if cl_subjs and not (cl_subjs & target_subjects):
                continue

        for low_v, high_v in fines:
            # Trong bài viết về vượt đèn đỏ NĐ 168/2024, con số 800k - 1tr là mức phạt cũ của NĐ 100 được trích dẫn để so sánh
            if is_nd168_claim and is_traffic_light_claim and (600_000 <= low_v <= 800_000 and high_v == 1_000_000):
                continue
            matched_fines.append((low_v, high_v))

    if not matched_fines:
        doc_subjs = _extract_subjects(norm_text)
        if not doc_subjs or (target_subjects and (doc_subjs & target_subjects)):
            if claim_has_accident or "gây tai nạn" not in norm_text.lower():
                for low_v, high_v in extract_fines(norm_text):
                    if is_nd168_claim and is_traffic_light_claim and (600_000 <= low_v <= 800_000 and high_v == 1_000_000):
                        continue
                    matched_fines.append((low_v, high_v))

    return matched_fines


def extract_prison_terms(text: str) -> List[Tuple[float, float]]:
    """Trích xuất thời hạn tù / cải tạo không giam giữ (tính bằng tháng)."""
    text_lower = _normalize_text(text).lower()
    ranges: List[Tuple[float, float]] = []

    prison_pattern = re.compile(
        r'(?:phạt\s*tù|tù\s*giam|cải\s*tạo\s*không\s*giam\s*giữ)?\s*(?:từ)?\s*([0-9]+)\s*(tháng|năm)\s*(?:đến|-)\s*([0-9]+)\s*(tháng|năm)',
        re.IGNORECASE
    )
    for low_s, low_u, high_s, high_u in prison_pattern.findall(text_lower):
        def to_months(s: str, u: str) -> float:
            val = float(s)
            if 'năm' in u:
                val *= 12
            return val
        ranges.append((to_months(low_s, low_u), to_months(high_s, high_u)))

    return ranges


def extract_interest_rates(text: str) -> Set[float]:
    """
    Trích xuất tỷ lệ lãi suất / chế định tỷ lệ phần trăm pháp định (%/năm hoặc % trong ngữ cảnh lãi suất, tiền lương Điều 98...).
    Ví dụ: 'không được vượt quá 20%/năm' -> {20.0}, 'ít nhất bằng 130% tiền lương' -> {130.0}
    """
    t = _normalize_text(text).lower()
    keywords = ["lãi suất", "cho vay", "điều 468", "tiền lương", "lương", "ban đêm", "làm thêm", "phụ cấp", "bảo hiểm"]
    if not any(k in t for k in keywords):
        return set()
    rates: Set[float] = set()
    # Ưu tiên bắt X%/năm
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*%\s*/\s*năm", t):
        val = float(m.group(1).replace(",", "."))
        if 1.0 <= val <= 200.0:
            rates.add(val)
    if not rates:
        for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*%", t):
            val = float(m.group(1).replace(",", "."))
            if 1.0 <= val <= 300.0:
                rates.add(val)
    return rates


def extract_retirement_ages(text: str) -> Dict[str, Set[int]]:
    """
    Trích xuất độ tuổi nghỉ hưu theo giới tính ('male', 'female', 'any') trong Bộ luật Lao động.
    Ví dụ: 'đủ 62 tuổi đối với lao động nam và đủ 60 tuổi đối với lao động nữ'
    -> {'male': {62}, 'female': {60}, 'any': {60, 62}}
    """
    t = _normalize_text(text).lower()
    if "nghỉ hưu" not in t and "tuổi hưu" not in t and "điều 169" not in t:
        return {}
    result: Dict[str, Set[int]] = {"male": set(), "female": set(), "any": set()}

    # Tìm các mẫu gắn trực tiếp giới tính với số tuổi
    for m in re.finditer(r"(\d{2})\s*tuổi\s*(?:đối\s*với\s*)?(?:người\s*)?(?:lao\s*động\s*)?(nam|nữ)", t):
        age = int(m.group(1))
        g_str = m.group(2)
        if 50 <= age <= 75:
            result["any"].add(age)
            result["male" if g_str == "nam" else "female"].add(age)

    for m in re.finditer(r"(?:lao\s*động\s*|đối\s*với\s*)(nam|nữ)\s*(?:là\s*|ở\s*mức\s*|đạt\s*)?(?:đủ\s*)?(\d{2})\s*tuổi", t):
        g_str = m.group(1)
        age = int(m.group(2))
        if 50 <= age <= 75:
            result["any"].add(age)
            result["male" if g_str == "nam" else "female"].add(age)

    for m in re.finditer(r"(\d{2})\s*tuổi", t):
        age = int(m.group(1))
        if not (50 <= age <= 75):
            continue
        result["any"].add(age)
        window = t[max(0, m.start() - 25):min(len(t), m.end() + 25)]
        if "nam" in window and "nữ" not in window:
            result["male"].add(age)
        elif "nữ" in window and "nam" not in window:
            result["female"].add(age)

    return result if result["any"] else {}


def extract_law_structure_counts(text: str) -> Dict[str, Set[int]]:
    """
    Trích xuất quy mô bố cục của đạo luật ('gồm X chương, Y điều').
    Chỉ bắt con số đứng TRƯỚC từ 'chương'/'điều' trong ngữ cảnh bố cục tổng thể,
    tuyệt đối không bắt nhầm số thứ tự ('Chương VII', 'Điều 38') hay số điều sửa đổi cục bộ ('sửa đổi 15 điều').
    """
    t = _normalize_text(text).lower()
    chapters: Set[int] = set()
    articles: Set[int] = set()

    # Bỏ qua các mệnh đề chỉ nhắc lại luật cũ để đối chiếu
    clauses = re.split(r"[.;\n]", t)
    for cl in clauses:
        if any(old_m in cl for old_m in ("luật năm 2006", "luật 2006", "luật hiện hành gồm", "trước đây gồm")):
            continue
        for m in re.finditer(r"(\d{1,2})\s*chương\s*,\s*(\d{1,4})\s*điều\b", cl):
            chapters.add(int(m.group(1)))
            articles.add(int(m.group(2)))
        for m in re.finditer(r"(?:gồm|bao\s+gồm|bố\s+cục\s+gồm|quy\s+mô)\s*(\d{1,2})\s*chương\b", cl):
            chapters.add(int(m.group(1)))
        for m in re.finditer(r"(?:gồm|bao\s+gồm)\s*(?:\d{1,2}\s*chương\s*(?:và|,)\s*)?(\d{1,4})\s*điều\b", cl):
            articles.add(int(m.group(1)))

    out: Dict[str, Set[int]] = {}
    if chapters:
        out["chapters"] = chapters
    if articles:
        out["articles"] = articles
    return out


def extract_effective_dates(text: str) -> Set[Tuple[int, int, int]]:
    """
    Trích xuất mốc ngày/tháng/năm bắt đầu có hiệu lực thi hành của văn bản QPPL:
    Hỗ trợ cả 'có hiệu lực từ 01/01/2028' và 'có hiệu lực thi hành từ ngày 01 tháng 01 năm 2028'.
    """
    t = _normalize_text(text).lower()
    if "hiệu lực" not in t:
        return set()
    dates: Set[Tuple[int, int, int]] = set()
    for m in re.finditer(
        r"hiệu\s+lực[^.;\n]{0,45}?(?:ngày\s*)?(\d{1,2})\s*(?:[/-]|tháng)\s*(\d{1,2})\s*(?:[/-]|năm)\s*(20\d{2})\b",
        t,
    ):
        d, mo, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            dates.add((d, mo, yr))
    return dates


def has_unsubstantiated_legal_numbers(evidence_text: str, claim: str) -> bool:
    """
    Kiểm tra xem Claim có đưa ra con số chế tài/lãi suất/tuổi nghỉ hưu cụ thể
    nhưng đoạn Evidence lại hoàn toàn không chứa bất kỳ con số tương ứng nào để chứng thực hay không.
    """
    if extract_fines(claim) and not extract_fines(evidence_text):
        return True
    if extract_prison_terms(claim) and not extract_prison_terms(evidence_text):
        return True
    if extract_interest_rates(claim) and not extract_interest_rates(evidence_text):
        return True
    if extract_retirement_ages(claim) and not extract_retirement_ages(evidence_text):
        return True
    return False


def claims_legal_contradiction(evidence_text: str, claim: str) -> Optional[bool]:
    """
    Kiểm tra mâu thuẫn quy phạm đa thuộc tính giữa Evidence và Claim.

    Returns:
        True  : ĐÃ CHỨNG MINH mâu thuẫn (Contradiction).
        False : ĐÃ CHỨNG MINH đồng thuận (Entailment/Agreement).
        None  : Không áp dụng được (không tìm thấy dữ liệu số hoặc khác chủ thể).
    """
    if not evidence_text or not claim:
        return None

    if is_legal_mismatch(evidence_text, claim):
        return None

    target_subjs = _extract_subjects(claim)
    c_lower = _normalize_text(claim).lower()
    e_lower = _normalize_text(evidence_text).lower()

    # 0. Kiểm tra Biện Pháp Bổ Sung bịa đặt (Tịch thu phương tiện vs chỉ tước/trừ điểm GPLX)
    if "tịch thu phương tiện" in c_lower or "tịch thu xe" in c_lower:
        if (
            "tước quyền sử dụng giấy phép lái xe" in e_lower
            or "tước gplx" in e_lower
            or "trừ điểm giấy phép lái xe" in e_lower
        ) and "tịch thu" not in e_lower:
            return True

    # 0b. Kiểm tra Máy trạng thái Vòng đời Văn bản Pháp lý (Legal Lifecycle State Machine:
    #     Dự thảo/Đề xuất [PROPOSED] vs Đã chính thức có hiệu lực [IN_FORCE])
    lifecycle_res = check_legal_lifecycle_state(evidence_text, claim)
    if lifecycle_res and lifecycle_res.get("is_mismatch"):
        return True

    # 0c. Kiểm tra Ma trận Phân rã Bậc thang Định lượng Vi phạm (Multi-Bracket Violation Matrix:
    #     Bậc tốc độ 5-10 / 10-20 / 20-35 / >35 km/h & Bậc nồng độ cồn Mức 1 / 2 / 3)
    bracket_res = check_violation_bracket_mismatch(evidence_text, claim)
    if bracket_res is not None:
        return bracket_res

    # 0d. Chốt chặn Phủ quyết Hội (Conjunctive Veto Guardrail): Ma trận 10 Khe Ngữ pháp Tiếng Việt
    #     & Khung Hoàn cảnh 5 Chiều (chạy trước khi cho phép khớp số tiền phạt trả về False/Entailment)
    from nlp_engine.vn_hierarchical_decomposer import (
        verify_vietnamese_micro_slots,
        check_circumstantial_context_shift,
        check_canonical_unit_equivalence,
        split_into_atomic_propositions,
    )
    props = split_into_atomic_propositions(claim)
    resolved_claim = " ; ".join(props) if props else claim
    ctx_shift = check_circumstantial_context_shift(evidence_text, resolved_claim)
    if ctx_shift and ctx_shift.get("is_context_shift"):
        return True

    slot_res = verify_vietnamese_micro_slots(evidence_text, resolved_claim)
    if slot_res and slot_res.get("is_hallucinated"):
        return True

    unit_eq = check_canonical_unit_equivalence(evidence_text, resolved_claim)
    if unit_eq.get("is_multiplier_mismatch"):
        return True

    # 1. Đối chiếu Mức Phạt Tiền (Fine Amounts) gắn đúng với chủ thể (kết hợp quy tắc từ .domainpack nếu có)
    fines_claim = extract_fines(claim)
    fines_ev = extract_fines_for_subject(evidence_text, target_subjs, claim=claim)
    if fines_claim and not fines_ev:
        try:
            from nlp_engine.domain_hub import load_synced_domain_rules
            for r in load_synced_domain_rules("legal"):
                if r.get("type") == "penalty_range":
                    viol = (r.get("violation") or "").lower()
                    if viol and any(tok in c_lower and tok in e_lower for tok in ["nồng độ cồn", "tốc độ", "đèn đỏ"] if tok in viol):
                        pmin = float(r.get("penalty_min_vnd", 0))
                        pmax = float(r.get("penalty_max_vnd", 0))
                        if pmin > 0 and pmax >= pmin:
                            fines_ev.append((pmin, pmax))
        except Exception:
            pass

    if fines_claim and fines_ev:
        c_low, c_high = fines_claim[0]

        # Nếu evidence phủ định rõ ràng mức phạt trong claim (vd: "không phải 6-8 triệu đồng")
        if "không phải" in e_lower:
            c_low_m = int(round(c_low / 1_000_000))
            c_high_m = int(round(c_high / 1_000_000))
            if (
                f"không phải {c_low_m}" in e_lower
                or f"không phải {c_low_m}-{c_high_m}" in e_lower
                or f"không phải {c_low_m} đến {c_high_m}" in e_lower
            ):
                return True

        has_match = any(
            abs(c_low - e_low) <= 0.05 * max(e_low, 1.0) and abs(c_high - e_high) <= 0.05 * max(e_high, 1.0)
            for e_low, e_high in fines_ev
        )
        if has_match:
            return False

        all_disjoint = all(
            (c_low >= e_high or c_high <= e_low) if (c_high > c_low and e_high > e_low) else (c_low > e_high or c_high < e_low)
            for e_low, e_high in fines_ev
        )
        if all_disjoint:
            return True

    # 2. Đối chiếu Thời Hạn Phạt Tù (Prison Terms)
    prison_claim = extract_prison_terms(claim)
    prison_ev = extract_prison_terms(evidence_text)

    if prison_claim and prison_ev:
        c_low, c_high = prison_claim[0]
        has_match_prison = any(
            abs(c_low - e_low) < 1.0 and abs(c_high - e_high) < 1.0
            for e_low, e_high in prison_ev
        )
        if has_match_prison:
            return False

        all_disjoint_prison = all(
            c_low > e_high or c_high < e_low
            for e_low, e_high in prison_ev
        )
        if all_disjoint_prison:
            return True

    # 3. Đối chiếu Trần Lãi Suất Pháp Định (Civil Code Art. 468 — Interest Rate Cap)
    rates_claim = extract_interest_rates(claim)
    rates_ev = extract_interest_rates(evidence_text)
    if rates_claim and rates_ev:
        # Nếu evidence phủ định rõ ràng con số của claim (ví dụ "không phải 120%")
        if any(f"không phải {int(cr)}%" in e_lower or f"không phải {cr}%" in e_lower for cr in rates_claim):
            return True
        matched_rate = all(
            any(abs(cr - er) <= 0.05 for er in rates_ev)
            for cr in rates_claim
        )
        if matched_rate and "không phải" not in e_lower:
            return False
        return True

    # 4. Đối chiếu Độ Tuổi Nghỉ Hưu Pháp Định (Labor Code Art. 169 — Retirement Age)
    ages_claim = extract_retirement_ages(claim)
    ages_ev = extract_retirement_ages(evidence_text)
    if ages_claim and ages_ev:
        c_any = ages_claim["any"]
        e_any = ages_ev["any"]
        gender_conflict = False
        for g in ("male", "female"):
            if ages_claim[g] and ages_ev[g] and ages_claim[g] != ages_ev[g]:
                gender_conflict = True
        if gender_conflict:
            return True
        if c_any.isdisjoint(e_any):
            return True
        if c_any.issubset(e_any):
            return False

    # 5. Đối chiếu Bố cục Đạo luật (Số Chương / Số Điều) & Ngày Hiệu lực Thi hành
    struct_c = extract_law_structure_counts(claim)
    struct_e = extract_law_structure_counts(evidence_text)
    eff_c = extract_effective_dates(claim)
    eff_e = extract_effective_dates(evidence_text)

    is_claim_enacted = ("thông qua" in c_lower) and not any(m in c_lower for m in LEGAL_PROPOSED_MARKERS)
    is_ev_pure_draft = any(m in e_lower for m in LEGAL_PROPOSED_MARKERS) and ("thông qua" not in e_lower)

    has_legislative_agreement = False
    if eff_c and eff_e:
        if eff_c.isdisjoint(eff_e):
            if not (is_claim_enacted and is_ev_pure_draft):
                return True
        else:
            has_legislative_agreement = True

    if struct_c and struct_e:
        shared_keys = set(struct_c.keys()) & set(struct_e.keys())
        if shared_keys:
            any_struct_conflict = any(struct_c[k].isdisjoint(struct_e[k]) for k in shared_keys)
            if any_struct_conflict:
                # Không lấy số điều của bản dự thảo cũ chưa thông qua để bác bỏ luật chính thức đã thông qua
                if not (is_claim_enacted and is_ev_pure_draft):
                    return True
            else:
                has_legislative_agreement = True

    if has_legislative_agreement:
        sub_ov = compute_substantive_legal_overlap(evidence_text, claim)
        if sub_ov >= 0.30 or "luật này" in e_lower:
            return False

    # 6. Nếu đơn vị quy đổi chuẩn (VND / tháng) khớp chính xác sau khi vượt qua chốt chặn 10 khe
    if unit_eq.get("vnd_equivalent") or unit_eq.get("months_equivalent"):
        return False

    # 7. Nếu cả Evidence và Claim cùng xác nhận trạng thái Dự thảo/Đề xuất (PROPOSED) và khớp chủ đề
    if any(m in e_lower for m in LEGAL_PROPOSED_MARKERS) and any(m in c_lower for m in LEGAL_PROPOSED_MARKERS):
        if compute_substantive_legal_overlap(evidence_text, claim) >= 0.35:
            return False

    return None


def _fmt_vnd(val: float) -> str:
    """Định dạng số tiền VND dễ đọc (vd 800.000 đồng)."""
    return f"{int(round(val)):,}".replace(",", ".") + " đồng"


def check_legal_supersession(claim: str) -> Optional[str]:
    """
    Kiểm tra nguyên tắc Lex Posterior (Văn bản sau thay thế văn bản trước).
    Nếu claim trích dẫn một văn bản đã được sửa đổi/thay thế bởi văn bản mới hơn,
    trả về ghi chú cảnh báo hiệu lực pháp lý để hiển thị cho người dùng.
    """
    c_lower = _normalize_text(claim).lower()
    for old_doc, info in LEGAL_SUPERSESSION_MAP.items():
        if old_doc in c_lower:
            return info["note"]
    return None


def summarize_legal_correction(claim: str, refute_Texts: List[str]) -> str:
    """
    Tự động trích xuất câu Đính chính Pháp lý (Fact-Correction Callout) từ các văn bản bác bỏ
    để chỉ rõ: (1) Con số/chế tài sai trong Claim và (2) Quy định đúng trong Văn bản QPPL.
    """
    if not refute_Texts:
        return ""

    target_subjs = _extract_subjects(claim)
    c_lower = _normalize_text(claim).lower()

    # 0. Đính chính trạng thái vòng đời văn bản pháp luật (Dự thảo/Đề xuất vs Đã có hiệu lực)
    for ev_text in refute_Texts:
        lc = check_legal_lifecycle_state(ev_text, claim)
        if lc and lc.get("is_mismatch"):
            return (
                f"[Đính chính Pháp lý (Hiệu lực Pháp lý — Legal Lifecycle): Quy định trong câu mới dừng ở trạng thái "
                f"'{lc['evidence_marker']}' ({lc['evidence_state']}), chưa phải quy định '{lc['claim_marker']}' ({lc['claim_state']})]."
            )
        bm = check_violation_bracket_mismatch(ev_text, claim)
        if bm is True:
            return (
                "[Đính chính Pháp lý (Khung Vi phạm Định lượng — Multi-Bracket Matrix): Mức phạt trong câu đã bị "
                "gán nhầm sang bậc thang vi phạm khác (tốc độ / nồng độ cồn) so với văn bản quy phạm]."
            )
        from nlp_engine.vn_hierarchical_decomposer import (
            verify_vietnamese_micro_slots,
            check_circumstantial_context_shift,
        )
        ctx_shift = check_circumstantial_context_shift(ev_text, claim)
        if ctx_shift and ctx_shift.get("is_context_shift"):
            return f"[Đính chính Pháp lý (Khung Hoàn cảnh 5 Chiều — {ctx_shift['shift_type']}): {ctx_shift['reason']}]."
        slot_res = verify_vietnamese_micro_slots(ev_text, claim)
        if slot_res and slot_res.get("is_hallucinated"):
            first_slot = slot_res["failed_slots"][0]
            slot_info = slot_res["slots_detail"][first_slot]
            return f"[Đính chính Pháp lý (Phân rã 10 Khe Tiếng Việt — {first_slot}): {slot_info['reason']}]."

    # 1. Đính chính mức phạt tiền (VND) — chọn khoảng mức phạt xuất hiện nhiều nhất (mode) trong các nguồn bác bỏ
    fines_c = extract_fines(claim)
    if fines_c:
        c_low, c_high = fines_c[0]
        candidate_fines: List[Tuple[float, float]] = []
        for ev_text in refute_Texts:
            fines_e = extract_fines_for_subject(ev_text, target_subjs, claim=claim)
            for e_low, e_high in fines_e:
                if c_low > e_high or c_high < e_low:
                    candidate_fines.append((e_low, e_high))
        if candidate_fines:
            from collections import Counter
            (e_low, e_high), _ = Counter(candidate_fines).most_common(1)[0]
            c_str = f"{_fmt_vnd(c_low)} - {_fmt_vnd(c_high)}" if c_low != c_high else _fmt_vnd(c_low)
            e_str = f"{_fmt_vnd(e_low)} - {_fmt_vnd(e_high)}" if e_low != e_high else _fmt_vnd(e_low)
            extra = ""
            if ("tịch thu phương tiện" in c_lower or "tịch thu xe" in c_lower) and any("tịch thu" not in t.lower() for t in refute_Texts):
                extra = " (không áp dụng tịch thu phương tiện, chỉ tước/trừ điểm GPLX)"
            return f"[Đính chính Pháp lý: Claim nêu {c_str}, nhưng văn bản luật quy định mức phạt chuẩn là {e_str}{extra}]."

    # 2. Đính chính trần lãi suất (%/năm)
    rates_c = extract_interest_rates(claim)
    if rates_c:
        for ev_text in refute_Texts:
            rates_e = extract_interest_rates(ev_text)
            if rates_e and rates_c != rates_e:
                c_r = ", ".join(f"{r:g}%/năm" for r in sorted(rates_c))
                e_r = ", ".join(f"{r:g}%/năm" for r in sorted(rates_e))
                return f"[Đính chính Pháp lý: Claim nêu lãi suất {c_r}, nhưng Điều 468 Bộ luật Dân sự quy định trần lãi suất tối đa là {e_r}]."

    # 3. Đính chính tuổi nghỉ hưu (Bộ luật Lao động)
    ages_c = extract_retirement_ages(claim)
    if ages_c:
        for ev_text in refute_Texts:
            ages_e = extract_retirement_ages(ev_text)
            if ages_e and ages_c["any"] != ages_e["any"]:
                c_a = ", ".join(f"{a} tuổi" for a in sorted(ages_c["any"]))
                if {60, 62}.issubset(ages_e["any"]):
                    e_a = "62 tuổi đối với lao động nam và 60 tuổi đối với lao động nữ"
                else:
                    e_a = ", ".join(f"{a} tuổi" for a in sorted(ages_e["any"]))
                return f"[Đính chính Pháp lý: Claim nêu tuổi nghỉ hưu là {c_a}, nhưng Điều 169 Bộ luật Lao động quy định chuẩn là {e_a}]."

    # 4. Đính chính ngày hiệu lực thi hành hoặc bố cục chương/điều của đạo luật
    eff_c = extract_effective_dates(claim)
    if eff_c:
        for ev_text in refute_Texts:
            eff_e = extract_effective_dates(ev_text)
            if eff_e and eff_c.isdisjoint(eff_e):
                d_c = next(iter(sorted(eff_c)))
                d_e = next(iter(sorted(eff_e)))
                return (
                    f"[Đính chính Pháp lý: Claim nêu ngày hiệu lực {d_c[0]:02d}/{d_c[1]:02d}/{d_c[2]}, "
                    f"nhưng văn bản luật quy định có hiệu lực từ {d_e[0]:02d}/{d_e[1]:02d}/{d_e[2]}]."
                )

    struct_c = extract_law_structure_counts(claim)
    if struct_c:
        for ev_text in refute_Texts:
            struct_e = extract_law_structure_counts(ev_text)
            shared = set(struct_c.keys()) & set(struct_e.keys())
            if shared and any(struct_c[k].isdisjoint(struct_e[k]) for k in shared):
                e_parts = []
                if "chapters" in struct_e:
                    e_parts.append(f"{next(iter(sorted(struct_e['chapters'])))} chương")
                if "articles" in struct_e:
                    e_parts.append(f"{next(iter(sorted(struct_e['articles'])))} điều")
                return f"[Đính chính Pháp lý: Văn bản luật thực tế gồm {', '.join(e_parts)}]."

    return ""


# ==============================================================================
# NÂNG CẤP CHUYÊN SÂU NHÁNH NEWS-OF-LAWS (LEGAL LIFECYCLE & MULTI-BRACKET MATRIX)
# Cơ sở lý thuyết:
#   1. Legal Lifecycle & Temporal Enactment State Machine: Chalkidis et al.
#      (Artificial Intelligence & Law, 2023) & Allein et al. (EACL 2023) —
#      Phân biệt 4 pha vòng đời văn bản quy phạm: PROPOSED (Dự thảo/Đề xuất) ->
#      ENACTED_PENDING (Chờ hiệu lực) -> IN_FORCE (Đang có hiệu lực) -> SUPERSEDED.
#   2. Multi-Bracket Quantitative Normative Matrix: Bắt lỗi đánh tráo mức phạt
#      giữa các bậc thang vi phạm định lượng (tốc độ 5-10 / 10-20 / 20-35 / >35 km/h;
#      nồng độ cồn Mức 1 <= 0.25 mg/L, Mức 2 0.25-0.4 mg/L, Mức 3 > 0.4 mg/L).
# ==============================================================================

LEGAL_PROPOSED_MARKERS = [
    "dự thảo", "đề xuất", "đang lấy ý kiến", "lấy ý kiến góp ý",
    "đang nghiên cứu", "kiến nghị", "tờ trình", "chưa thông qua", "dự kiến đề xuất",
]

LEGAL_IN_FORCE_MARKERS = [
    "chính thức áp dụng", "đã chính thức áp dụng", "chính thức có hiệu lực",
    "đã có hiệu lực thi hành", "chính thức bị phạt", "hiện nay chính thức áp dụng",
]

VIOLATION_BRACKETS: Dict[str, List[str]] = {
    "speed_5_10": ["từ 5 km/h đến dưới 10 km/h", "từ 05 km/h đến dưới 10 km/h", "5 km/h đến dưới 10 km/h"],
    "speed_10_20": ["từ 10 km/h đến 20 km/h", "10 km/h đến 20 km/h", "từ 10 km/h đến dưới 20 km/h"],
    "speed_20_35": ["trên 20 km/h đến 35 km/h", "từ 20 km/h đến 35 km/h"],
    "speed_over_35": ["trên 35 km/h", "vượt quá 35 km/h"],
    "alc_level_1": ["chưa vượt quá 50 miligam", "chưa vượt quá 0,25 miligam", "chưa vượt quá 0.25 miligam", "chưa vượt quá 0,25 mg", "chưa vượt quá 0.25 mg", "mức 1"],
    "alc_level_2": [
        "vượt quá 50 miligam đến 80 miligam", "vượt quá 0,25 miligam đến 0,4 miligam",
        "vượt quá 0.25 miligam đến 0.4 miligam", "vượt quá 0,25 mg đến 0,4 mg", "vượt quá 0.25 mg đến 0.4 mg", "mức 2",
    ],
    "alc_level_3": ["vượt quá 80 miligam", "vượt quá 0,4 miligam", "vượt quá 0.4 miligam", "vượt quá 0,4 mg", "vượt quá 0.4 mg", "mức 3", "kịch khung"],
}


def check_legal_lifecycle_state(evidence_text: str, claim: str) -> Optional[Dict]:
    """
    Máy trạng thái Vòng đời Pháp lý (Legal Lifecycle State Machine — Chalkidis et al., 2023):
    Bắt lỗi đồng nhất một 'Đề xuất / Dự thảo đang lấy ý kiến' (PROPOSED) trên báo chí
    thành 'Luật đã chính thức áp dụng / có hiệu lực' (IN_FORCE).
    """
    if not evidence_text or not claim:
        return None
    e_l = _normalize_text(evidence_text).lower()
    c_l = _normalize_text(claim).lower()

    ev_prop = [m for m in LEGAL_PROPOSED_MARKERS if m in e_l]
    ev_in_force = [m for m in LEGAL_IN_FORCE_MARKERS if m in e_l]
    cl_in_force = [m for m in LEGAL_IN_FORCE_MARKERS if m in c_l]
    cl_prop = [m for m in LEGAL_PROPOSED_MARKERS if m in c_l]

    if ev_prop and not ev_in_force and cl_in_force and not cl_prop:
        return {
            "is_mismatch": True,
            "contradiction": True,
            "evidence_state": "PROPOSED",
            "claim_state": "IN_FORCE",
            "evidence_marker": ev_prop[0],
            "claim_marker": cl_in_force[0],
            "verdict": "LEGAL_LIFECYCLE_MISMATCH",
        }
    return None


def _detect_brackets(text_lower: str) -> Set[str]:
    found: Set[str] = set()
    for b_key, patterns in VIOLATION_BRACKETS.items():
        if any(p in text_lower for p in patterns):
            found.add(b_key)
    return found


def check_violation_bracket_mismatch(evidence_text: str, claim: str) -> Optional[bool]:
    """
    Ma trận Phân rã Bậc thang Định lượng Vi phạm (Multi-Bracket Violation Matrix):
    Khi văn bản pháp luật hoặc bản tin pháp lý liệt kê nhiều bậc vi phạm (ví dụ: vượt tốc độ
    5-10 km/h phạt 800k-1tr; vượt tốc độ trên 35 km/h phạt 12-14 triệu), hàm này gắn kết
    chặt chẽ bậc vi phạm trong Claim với đúng mệnh đề chứa bậc vi phạm đó trong Evidence.

    Returns:
        True  : Bậc vi phạm trong Claim bị gán nhầm mức phạt của bậc khác (CONTRADICTION).
        False : Bậc vi phạm và mức phạt khớp chính xác trong cùng mệnh đề (ENTAILMENT).
        None  : Không có thông tin bậc vi phạm cụ thể.
    """
    if not evidence_text or not claim:
        return None
    c_l = _normalize_text(claim).lower()
    e_l = _normalize_text(evidence_text).lower()

    c_brackets = _detect_brackets(c_l)
    if len(c_brackets) != 1:
        return None
    target_bracket = next(iter(c_brackets))

    fines_c = extract_fines(claim)
    if not fines_c:
        return None
    c_low, c_high = fines_c[0]

    # Tách evidence thành các mệnh đề theo ';', dấu chấm câu (không nằm giữa chữ số), '\n'
    clauses = re.split(r"(?<!\d)\.(?!\d)|[;\n]+", e_l)
    bracket_fines: List[Tuple[float, float]] = []
    other_bracket_fines: List[Tuple[float, float]] = []

    for cl in clauses:
        cl_b = _detect_brackets(cl)
        cl_fines = extract_fines(cl)
        if not cl_fines:
            continue
        if target_bracket in cl_b:
            bracket_fines.extend(cl_fines)
        elif cl_b:
            other_bracket_fines.extend(cl_fines)

    if not bracket_fines:
        return None

    if "không phải" in e_l:
        c_low_m = int(round(c_low / 1_000_000))
        c_high_m = int(round(c_high / 1_000_000))
        if (
            f"không phải {c_low_m}" in e_l
            or f"không phải {c_low_m}-{c_high_m}" in e_l
            or f"không phải {c_low_m} đến {c_high_m}" in e_l
        ):
            return True

    has_match = any(
        abs(c_low - e_low) <= 0.05 * max(e_low, 1.0) and abs(c_high - e_high) <= 0.05 * max(e_high, 1.0)
        for e_low, e_high in bracket_fines
    )
    if has_match:
        return False
    return True

