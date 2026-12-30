"""
User-Customizable Source Trust Profile (Subjective Epistemic Trust)
====================================================================
Đề tài: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"

Cơ sở khoa học:
1. Jøsang, A. (2016). "Subjective Logic: A Formalism for Reasoning Under Uncertainty."
   Springer. (Niềm tin nguồn tin là hàm kết hợp giữa uy tín chuẩn khách quan và
   niềm tin chủ quan của từng chủ thể/cộng đồng).
2. Cá nhân hóa Tín nhiệm Nguồn tin trên Edge Node (User Autonomy & Epistemic Pluralism):
   - Hệ thống cung cấp sẵn Bộ Nguồn Gợi Ý Mặc Định (Recommended Defaults) dựa trên
     chuẩn JTI (CWA 17493) cho cả nhánh News/Parent và nhánh Law.
   - Đồng thời hỗ trợ:
       (a) Bộ Hồ Sơ Tín Nhiệm Mẫu (One-Click Community / Religious / Strict Presets):
           Công giáo, Phật giáo, Tổ chức Y tế/Nhi đồng Quốc tế (WHO/UNICEF), hoặc Pháp lý Nghiêm ngặt.
       (b) Tùy chỉnh từng domain: Thêm domain mới hoặc đổi Tier (Tier 1=1.0, Tier 2=0.6,
           Tier 3=0.2, hoặc Chặn=0.0) trực tiếp từ Popup hoặc ngay trên bảng kết quả.
       (c) Ưu tiên truy vấn (Priority Custom Search): Các domain do người dùng xếp vào
           Tier 1/2 được ưu tiên đưa lên đầu danh sách tìm kiếm để không bị giới hạn độ dài
           truy vấn của công cụ tìm kiếm cắt bớt.
"""

from __future__ import annotations
import json
import os
import re
from typing import Dict, List

_PROFILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_custom_sources.json")

# Danh sách gợi ý mẫu theo tín ngưỡng / tôn giáo / tổ chức quốc tế để người dùng tham khảo chọn nhanh
SUGGESTED_COMMUNITY_DOMAINS = [
    {"domain": "vaticannews.va", "label": "Vatican News (Công giáo Quốc tế)", "suggested_tier": 1, "scope": "news"},
    {"domain": "hdgmvietnam.com", "label": "Hội đồng Giám mục Việt Nam (Công giáo)", "suggested_tier": 1, "scope": "news"},
    {"domain": "cgvdt.vn", "label": "Báo Công giáo và Dân tộc", "suggested_tier": 2, "scope": "news"},
    {"domain": "phatgiao.org.vn", "label": "Cổng thông tin Phật giáo thuộc GHPGVN", "suggested_tier": 1, "scope": "news"},
    {"domain": "giacngo.vn", "label": "Báo Giác Ngộ (Phật giáo TP.HCM)", "suggested_tier": 2, "scope": "news"},
    {"domain": "btgcp.gov.vn", "label": "Ban Tôn giáo Chính phủ (Pháp luật/Tôn giáo)", "suggested_tier": 1, "scope": "law"},
    {"domain": "who.int", "label": "Tổ chức Y tế Thế giới (WHO)", "suggested_tier": 1, "scope": "news"},
    {"domain": "unicef.org", "label": "Quỹ Nhi đồng Liên Hợp Quốc (UNICEF - Phụ huynh/Trẻ em)", "suggested_tier": 1, "scope": "news"},
]

# Bộ Hồ sơ Tín nhiệm Mẫu (Presets) giúp người dùng chuyển đổi nhanh theo cộng đồng / tín ngưỡng
TRUST_PRESETS: Dict[str, Dict] = {
    "default": {
        "name": "Mặc định Chuẩn (Recommended JTI & Chính phủ)",
        "description": "Sử dụng bộ nguồn gợi ý chuẩn của hệ thống cho cả News/Parent và Law.",
        "news": {},
        "law": {},
    },
    "catholic_community": {
        "name": "Tín ngưỡng: Cộng đồng Công giáo",
        "description": "Ưu tiên Tier 1 cho Vatican News, Hội đồng Giám mục VN và Ban Tôn giáo Chính phủ.",
        "news": {
            "vaticannews.va": 1,
            "hdgmvietnam.com": 1,
            "cgvdt.vn": 2,
        },
        "law": {
            "btgcp.gov.vn": 1,
            "hdgmvietnam.com": 1,
        },
    },
    "buddhist_community": {
        "name": "Tín ngưỡng: Cộng đồng Phật giáo",
        "description": "Ưu tiên Tier 1 cho Cổng thông tin Giáo hội Phật giáo VN (phatgiao.org.vn) và Báo Giác Ngộ.",
        "news": {
            "phatgiao.org.vn": 1,
            "giacngo.vn": 1,
        },
        "law": {
            "btgcp.gov.vn": 1,
            "phatgiao.org.vn": 1,
        },
    },
    "intl_health_parent": {
        "name": "Phụ huynh: Ưu tiên Tổ chức Quốc tế (WHO / UNICEF)",
        "description": "Đặt các tổ chức y tế và nhi đồng quốc tế (WHO, UNICEF, CDC) làm nguồn Tier 1 tối cao.",
        "news": {
            "who.int": 1,
            "unicef.org": 1,
            "cdc.gov": 1,
        },
        "law": {},
    },
    "strict_legal_tier1": {
        "name": "Pháp lý Nghiêm ngặt (Chặn nguồn tổng hợp Tier 3)",
        "description": "Chặn toàn bộ các trang tin tổng hợp thứ cấp (Tier 3 -> w=0), chỉ tin Cổng VBPL & Báo ngành luật.",
        "news": {
            "cafef.vn": 0,
        },
        "law": {
            "vnexpress.net": 0,
            "tuoitre.vn": 0,
            "thanhnien.vn": 0,
            "laodong.vn": 0,
            "dantri.com.vn": 0,
        },
    },
    "faith_community_priority": {
        "name": "Tín ngưỡng & Tôn giáo (Ưu tiên các nguồn tôn giáo/giáo phận)",
        "description": "Ưu tiên Tier 1 cho Vatican News, HĐGMVN, Cổng TT GHPGVN, Báo Giác Ngộ và Ban Tôn giáo Chính phủ.",
        "news": {
            "vaticannews.va": 1,
            "hdgmvietnam.com": 1,
            "cgvdt.vn": 1,
            "phatgiao.org.vn": 1,
            "giacngo.vn": 1,
        },
        "law": {
            "btgcp.gov.vn": 1,
        },
    },
    "mainstream_press": {
        "name": "Tập trung Báo chí Chính thống",
        "description": "Ưu tiên Tier 1 cho các cơ quan báo chí chính thống uy tín cao nhất (VnExpress, Tuổi Trẻ, Thanh Niên, Báo Nhân Dân).",
        "news": {
            "vnexpress.net": 1,
            "tuoitre.vn": 1,
            "thanhnien.vn": 1,
            "nhandan.vn": 1,
        },
        "law": {
            "chinhphu.vn": 1,
            "baochinhphu.vn": 1,
        },
    },
}


def _normalize_domain(domain: str) -> str:
    """Chuẩn hóa chuỗi URL hoặc tên miền về dạng domain chuẩn (vd 'https://www.vaticannews.va/vi' -> 'vaticannews.va')."""
    d = (domain or "").strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0].split("?")[0].split("#")[0]
    if d.startswith("www."):
        d = d[4:]
    return d


def load_user_profile() -> Dict[str, Dict[str, int]]:
    """
    Đọc cấu hình tùy chỉnh domain của người dùng từ file JSON cục bộ.
    Cấu trúc:
      {
        "news": {"vaticannews.va": 1, "cafef.vn": 0},
        "law":  {"btgcp.gov.vn": 1}
      }
    """
    if not os.path.exists(_PROFILE_PATH):
        return {"news": {}, "law": {}}
    try:
        with open(_PROFILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "news": { _normalize_domain(k): int(v) for k, v in data.get("news", {}).items() if _normalize_domain(k) },
            "law":  { _normalize_domain(k): int(v) for k, v in data.get("law", {}).items() if _normalize_domain(k) },
        }
    except Exception:
        return {"news": {}, "law": {}}


def save_user_profile(profile: Dict[str, Dict[str, int]]) -> None:
    """Lưu cấu hình tùy chỉnh domain của người dùng xuống đĩa cục bộ."""
    clean = {
        "news": { _normalize_domain(k): int(v) for k, v in profile.get("news", {}).items() if _normalize_domain(k) },
        "law":  { _normalize_domain(k): int(v) for k, v in profile.get("law", {}).items() if _normalize_domain(k) },
    }
    with open(_PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)


def get_custom_overrides(scope: str = "news") -> Dict[str, int]:
    """Lấy dict {domain: tier} do người dùng tùy chỉnh cho nhánh 'news' hoặc 'law'."""
    scope_key = "law" if scope == "law" else "news"
    return load_user_profile().get(scope_key, {})


# Nhóm domain chuyên biệt theo tôn giáo / môn học: chỉ ưu tiên truy vấn riêng khi câu hỏi thực sự
# chứa từ khóa thuộc chủ đề đó, tránh hiện tượng bật preset Tôn giáo/Toán rồi hỏi Luật Y tế/Giao thông
# lại bị ép kéo 4 bài tôn giáo/toán học lên đầu kết quả.
_NICHE_DOMAIN_TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "btgcp.gov.vn": [
        "tôn giáo", "tín ngưỡng", "công giáo", "phật giáo", "tin lành", "cao đài", "hòa hảo",
        "giáo hội", "giáo phận", "giáo xứ", "chức sắc", "chức việc", "nhà thờ", "chùa", "tự viện",
        "vatican", "giáo hoàng", "giám mục", "linh mục", "hòa thượng", "thượng tọa", "phật tử", "giáo dân",
    ],
    "vaticannews.va": [
        "công giáo", "vatican", "giáo hoàng", "tòa thánh", "giám mục", "linh mục", "giáo phận",
        "giáo xứ", "thánh lễ", "tôn giáo", "tín ngưỡng", "kitô", "giáo dân",
    ],
    "hdgmvietnam.com": [
        "công giáo", "giám mục", "vatican", "giáo hoàng", "linh mục", "giáo phận", "giáo xứ",
        "thánh lễ", "tôn giáo", "tín ngưỡng", "giáo dân",
    ],
    "cgvdt.vn": [
        "công giáo", "giám mục", "vatican", "giáo hoàng", "linh mục", "giáo phận", "giáo xứ",
        "tôn giáo", "tín ngưỡng",
    ],
    "phatgiao.org.vn": [
        "phật giáo", "phật tử", "chùa", "tự viện", "giáo hội phật giáo", "hòa thượng", "thượng tọa",
        "đại đức", "ni sư", "vu lan", "phật đản", "tôn giáo", "tín ngưỡng",
    ],
    "giacngo.vn": [
        "phật giáo", "phật tử", "chùa", "tự viện", "giáo hội phật giáo", "hòa thượng", "thượng tọa",
        "đại đức", "vu lan", "phật đản", "tôn giáo", "tín ngưỡng",
    ],
    "toanmath.com": [
        "toán", "hàm số", "đạo hàm", "tích phân", "nguyên hàm", "hình học", "logarit",
        "phương trình", "đề thi", "thpt", "lớp 10", "lớp 11", "lớp 12",
    ],
    "vietjack.com": [
        "sách giáo khoa", "sgk", "bài tập", "soạn bài", "lớp 10", "lớp 11", "lớp 12",
        "đề thi", "ôn thi thpt", "học sinh",
    ],
}


def is_niche_domain_relevant(domain: str, query_text: str = "") -> bool:
    """
    Kiểm tra xem một domain chuyên biệt (tôn giáo / giải bài tập) có phù hợp với nội dung câu hỏi không.
    Nếu query_text rỗng hoặc domain là nguồn đa lĩnh vực thông thường -> luôn trả về True.
    """
    if not query_text or not query_text.strip():
        return True
    dom = _normalize_domain(domain)
    topic_kws = _NICHE_DOMAIN_TOPIC_KEYWORDS.get(dom)
    if not topic_kws:
        return True
    q_lower = query_text.lower()
    return any(kw in q_lower for kw in topic_kws)


def get_priority_custom_domains(scope: str = "news", query_text: str = "") -> List[str]:
    """Trả về danh sách các domain được người dùng gán Tier 1 hoặc Tier 2 để ưu tiên truy vấn
    (tự động lọc bỏ domain ngách tôn giáo/môn học nếu câu hỏi không liên quan chủ đề đó)."""
    overrides = get_custom_overrides(scope)
    return [
        dom for dom, tier in overrides.items()
        if tier in (1, 2) and is_niche_domain_relevant(dom, query_text)
    ]


def is_domain_blocked(scope: str, domain: str) -> bool:
    """Kiểm tra xem một domain (hoặc subdomain của nó) có bị người dùng chặn (tier = 0) hay không."""
    dom = _normalize_domain(domain)
    if not dom:
        return False
    overrides = get_custom_overrides(scope)
    if overrides.get(dom) == 0:
        return True
    for reg_dom, tier in overrides.items():
        if tier == 0 and dom.endswith("." + reg_dom):
            return True
    return False


def set_domain_tier(scope: str, domain: str, tier: int) -> Dict[str, int]:
    """
    Thêm mới hoặc cập nhật Tier (1, 2, 3, hoặc 0=chặn) cho 1 domain trong nhánh 'news' hoặc 'law'.
    """
    scope_key = "law" if scope == "law" else "news"
    dom = _normalize_domain(domain)
    if not dom or "." not in dom:
        raise ValueError(f"Tên miền không hợp lệ: '{domain}'")
    if tier not in (0, 1, 2, 3):
        raise ValueError("Tier phải thuộc {1, 2, 3} (hoặc 0 để chặn nguồn).")

    profile = load_user_profile()
    profile.setdefault(scope_key, {})[dom] = int(tier)
    save_user_profile(profile)
    return profile[scope_key]


def apply_trust_preset(preset_id: str) -> Dict[str, Dict[str, int]]:
    """Áp dụng nhanh một Hồ sơ Tín nhiệm Mẫu (vd: 'catholic_community', 'buddhist_community', 'default'...)."""
    if preset_id not in TRUST_PRESETS:
        raise ValueError(f"Preset không tồn tại: '{preset_id}'")
    preset = TRUST_PRESETS[preset_id]
    profile = {
        "news": dict(preset.get("news", {})),
        "law": dict(preset.get("law", {})),
    }
    save_user_profile(profile)
    return profile


def remove_domain_override(scope: str, domain: str) -> Dict[str, int]:
    """Xóa tùy chỉnh của 1 domain (khôi phục về mặc định hệ thống nếu là domain mặc định)."""
    scope_key = "law" if scope == "law" else "news"
    dom = _normalize_domain(domain)
    profile = load_user_profile()
    if dom in profile.get(scope_key, {}):
        del profile[scope_key][dom]
        save_user_profile(profile)
    return profile.get(scope_key, {})


def reset_scope_overrides(scope: str = "all") -> Dict[str, Dict[str, int]]:
    """Khôi phục về Bộ Nguồn Gợi Ý Mặc Định (xóa các ghi đè tùy chỉnh)."""
    profile = load_user_profile()
    if scope == "news":
        profile["news"] = {}
    elif scope == "law":
        profile["law"] = {}
    else:
        profile = {"news": {}, "law": {}}
    save_user_profile(profile)
    return profile


# =====================================================================
# CẬP NHẬT TRỌNG SỐ THỰC NGHIỆM ĐỘNG C3 (Online Bayesian Track Record)
# =====================================================================
# Kết nối kết quả đối chiếu Cặp Bằng Chứng (Tier 1 Anchored Corroboration)
# và phản hồi HITL / Federated Learning của người dùng để cập nhật (n, correct)
# theo thời gian thực cho công thức Co rút Bayes:
#   W_final(d) = (k * Score_formula(d) + n(d) * acc_hat(d)) / (k + n(d))
_EMPIRICAL_C3_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "empirical_c3_track_record.json"
)


def load_empirical_c3_deltas() -> Dict[str, Dict[str, int]]:
    """Đọc số lượt đối chiếu cộng thêm (delta_n, delta_correct) cho từng domain."""
    if not os.path.exists(_EMPIRICAL_C3_PATH):
        return {}
    try:
        with open(_EMPIRICAL_C3_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        out: Dict[str, Dict[str, int]] = {}
        for k, v in raw.items():
            dom = _normalize_domain(k)
            if dom and isinstance(v, dict):
                out[dom] = {
                    "n": max(0, int(v.get("n", 0))),
                    "correct": max(0, int(v.get("correct", 0))),
                }
        return out
    except Exception:
        return {}


def save_empirical_c3_deltas(deltas: Dict[str, Dict[str, int]]) -> None:
    """Lưu bảng delta (n, correct) của tiêu chí C3 xuống file JSON cục bộ."""
    with open(_EMPIRICAL_C3_PATH, "w", encoding="utf-8") as f:
        json.dump(deltas, f, ensure_ascii=False, indent=2)


def record_empirical_c3_observation(domain: str, is_correct: bool) -> Dict[str, int]:
    """
    Ghi nhận 1 lượt kiểm chứng thực nghiệm mới cho domain (Online Bayesian Update):
      - n(d)       <- n(d) + 1
      - correct(d) <- correct(d) + (1 nếu is_correct else 0)
    """
    dom = _normalize_domain(domain)
    if not dom:
        return {"n": 0, "correct": 0}
    deltas = load_empirical_c3_deltas()
    cur = deltas.get(dom, {"n": 0, "correct": 0})
    cur["n"] += 1
    if is_correct:
        cur["correct"] += 1
    deltas[dom] = cur
    save_empirical_c3_deltas(deltas)
    return cur


def record_batch_empirical_c3(observations: List[Dict]) -> Dict[str, Dict[str, int]]:
    """
    Cập nhật hàng loạt quan sát C3 từ 1 phiên kiểm chứng hoặc HITL Feedback.
    Mỗi phần tử trong observations có dạng: {"domain": "vnexpress.net", "is_correct": True}.
    """
    deltas = load_empirical_c3_deltas()
    for obs in observations or []:
        dom = _normalize_domain(obs.get("domain", ""))
        if not dom:
            continue
        is_corr = bool(obs.get("is_correct", False))
        cur = deltas.get(dom, {"n": 0, "correct": 0})
        cur["n"] += 1
        if is_corr:
            cur["correct"] += 1
        deltas[dom] = cur
    save_empirical_c3_deltas(deltas)
    return deltas


def reset_empirical_c3_deltas() -> Dict[str, Dict[str, int]]:
    """Khôi phục tiêu chí C3 về đúng bộ số liệu gốc 22 sự kiện / 37 lượt đối chiếu."""
    save_empirical_c3_deltas({})
    return {}


# =====================================================================
# HỆ SINH THÁI ĐÁNH GIÁ CỘNG ĐỒNG & CHIA SẺ GÓI NGUỒN NHÓM LỚP (OFFLINE)
# =====================================================================
_COMMUNITY_FEEDBACK_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "source_community_feedback.json"
)

# Các Gói Nguồn Lớp Học Mẫu (Classroom Trust Packs) xây dựng sẵn
DEFAULT_CLASSROOM_PACKS: Dict[str, Dict] = {
    "pack_toan_thpt": {
        "id": "pack_toan_thpt",
        "pack_name": "📐 Gói Nguồn Môn Toán THPT (Lớp 10 - 12)",
        "subject": "Toán học",
        "class_name": "Khối THPT",
        "author": "Tổ Chuyên môn Toán",
        "description": "Ưu tiên nguồn Sách giáo khoa chuẩn (KNTT, Cánh Diều, CTST), Cổng GD-ĐT và trang Toán học chuyên sâu.",
        "domains": {
            "news": {
                "moet.gov.vn": 1,
                "toanmath.com": 1,
                "vietjack.com": 2,
                "vnanet.vn": 2,
            },
            "law": {}
        },
        "created_at": "2026-10-21"
    },
    "pack_gdcd_phapluat": {
        "id": "pack_gdcd_phapluat",
        "pack_name": "⚖️ Gói GDCD & Pháp luật Đại cương",
        "subject": "Giáo dục Công dân & Pháp luật",
        "class_name": "Lớp 11 - 12 & Đại học",
        "author": "Nhóm Giảng viên Pháp luật",
        "description": "Khóa chặt nguồn tin rác, chỉ chấp nhận Cổng VBPL, Công báo, Báo Pháp luật và Thư viện Pháp luật.",
        "domains": {
            "news": {
                "baochinhphu.vn": 1,
                "chinhphu.vn": 1,
            },
            "law": {
                "vbpl.vn": 1,
                "thuvienphapluat.vn": 1,
                "luatvietnam.vn": 1,
                "moj.gov.vn": 1,
                "congbao.chinhphu.vn": 1
            }
        },
        "created_at": "2026-10-21"
    },
    "pack_y_te_phuhuynh": {
        "id": "pack_y_te_phuhuynh",
        "pack_name": "🏥 Gói Y tế Học đường & Sức khỏe Trẻ em",
        "subject": "Sinh học & Sức khỏe",
        "class_name": "Hội đồng Phụ huynh & Y tế Trường",
        "author": "Bác sĩ Gia đình & WHO",
        "description": "Ưu tiên tối cao cho WHO, UNICEF, Cổng Bộ Y tế và Bệnh viện Nhi Trung ương.",
        "domains": {
            "news": {
                "who.int": 1,
                "unicef.org": 1,
                "moh.gov.vn": 1,
                "cdc.gov": 1,
                "suckhoedoisong.vn": 2
            },
            "law": {
                "moh.gov.vn": 1
            }
        },
        "created_at": "2026-10-21"
    }
}


def load_source_community_feedbacks() -> Dict[str, Dict]:
    """Đọc dữ liệu đánh giá / feedback cộng đồng cho từng domain từ file JSON."""
    if not os.path.exists(_COMMUNITY_FEEDBACK_PATH):
        # Khởi tạo một số feedback mẫu tích cực ban đầu cho các nguồn uy tín
        initial_data = {
            "chinhphu.vn": {
                "upvotes": 48,
                "downvotes": 0,
                "tags": ["#ChinhPhu", "#PhapLuat", "#ChinhThong"],
                "reviews": [
                    {"author": "Thầy Minh (GDCD)", "tag": "#PhapLuat", "comment": "Nguồn chính thống tối cao, chuẩn từng văn bản quy phạm.", "date": "2026-10-18", "rating": 5},
                    {"author": "Lớp trưởng 12A3", "tag": "#ChinhThong", "comment": "Tin tức cập nhật chuẩn xác, trích dẫn báo cáo đề tài rất yên tâm.", "date": "2026-10-20", "rating": 5}
                ]
            },
            "toanmath.com": {
                "upvotes": 35,
                "downvotes": 1,
                "tags": ["#Toan12", "#OnThiTHPT", "#DeThiThu"],
                "reviews": [
                    {"author": "Bạn Tuấn (Toán 12)", "tag": "#Toan12", "comment": "Nguồn đề thi thử và lời giải toán khảo sát hàm số rất hay và đúng chuẩn Bộ.", "date": "2026-10-19", "rating": 5}
                ]
            },
            "who.int": {
                "upvotes": 42,
                "downvotes": 0,
                "tags": ["#YTe", "#VacXin", "#SucKhoe"],
                "reviews": [
                    {"author": "Phụ huynh An", "tag": "#SucKhoe", "comment": "Tài liệu y tế chuẩn quốc tế, kiểm tra thông tin dinh dưỡng trẻ em cực tốt.", "date": "2026-10-15", "rating": 5}
                ]
            },
            "vaticannews.va": {
                "upvotes": 29,
                "downvotes": 0,
                "tags": ["#CongGiao", "#VanHoa", "#TonGiao"],
                "reviews": [
                    {"author": "Ban Mục vụ Giáo phận", "tag": "#CongGiao", "comment": "Thông tin chính thức của Tòa Thánh Vatican, chuẩn xác và chuẩn mực.", "date": "2026-10-17", "rating": 5}
                ]
            }
        }
        try:
            with open(_COMMUNITY_FEEDBACK_PATH, "w", encoding="utf-8") as f:
                json.dump(initial_data, f, ensure_ascii=False, indent=2)
            return initial_data
        except Exception:
            return {}

    try:
        with open(_COMMUNITY_FEEDBACK_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_source_community_feedbacks(data: Dict[str, Dict]) -> None:
    """Lưu bảng feedback cộng đồng của domain xuống file JSON."""
    with open(_COMMUNITY_FEEDBACK_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def submit_source_feedback(
    domain: str,
    rating: int = 5,
    tag: str = "#TinCay",
    comment: str = "Nguồn này tốt nè!",
    author: str = "Người dùng ẩn danh"
) -> Dict:
    """
    Người dùng đánh giá / phản hồi khen ngợi một nguồn tin cậy:
      - Tăng số lượt upvotes/downvotes
      - Lưu nhận xét review kèm môn học / chuyên đề
      - Đồng thời củng cố vào trọng số thực nghiệm C3 Bayes
    """
    dom = _normalize_domain(domain)
    if not dom or "." not in dom:
        raise ValueError(f"Domain không hợp lệ: '{domain}'")

    feedbacks = load_source_community_feedbacks()
    entry = feedbacks.setdefault(dom, {
        "upvotes": 0,
        "downvotes": 0,
        "tags": [],
        "reviews": []
    })

    is_positive = rating >= 3
    if is_positive:
        entry["upvotes"] = entry.get("upvotes", 0) + 1
        # Cập nhật nhẹ vào Bayes track record
        record_empirical_c3_observation(dom, is_correct=True)
    else:
        entry["downvotes"] = entry.get("downvotes", 0) + 1

    clean_tag = tag.strip()
    if clean_tag and not clean_tag.startswith("#"):
        clean_tag = "#" + clean_tag
    if clean_tag and clean_tag not in entry.get("tags", []):
        entry.setdefault("tags", []).append(clean_tag)

    clean_comment = (comment or "").strip()
    if clean_comment:
        import datetime
        entry.setdefault("reviews", []).insert(0, {
            "author": (author or "Người dùng").strip()[:30],
            "tag": clean_tag or "#Chung",
            "comment": clean_comment[:250],
            "rating": max(1, min(5, int(rating))),
            "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        })
        # Giữ tối đa 50 review gần nhất
        entry["reviews"] = entry["reviews"][:50]

    save_source_community_feedbacks(feedbacks)
    return {
        "domain": dom,
        "upvotes": entry["upvotes"],
        "downvotes": entry["downvotes"],
        "tags": entry["tags"],
        "total_reviews": len(entry["reviews"]),
        "latest_review": entry["reviews"][0] if entry["reviews"] else None
    }


def get_source_feedback_summary(domain: str) -> Dict:
    """Lấy tóm tắt uy tín cộng đồng của một domain."""
    dom = _normalize_domain(domain)
    feedbacks = load_source_community_feedbacks()
    data = feedbacks.get(dom, {
        "upvotes": 0,
        "downvotes": 0,
        "tags": [],
        "reviews": []
    })
    total = data.get("upvotes", 0) + data.get("downvotes", 0)
    score_pct = round((data.get("upvotes", 0) / total) * 100, 1) if total > 0 else 100.0
    return {
        "domain": dom,
        "upvotes": data.get("upvotes", 0),
        "downvotes": data.get("downvotes", 0),
        "approval_percent": score_pct,
        "tags": data.get("tags", []),
        "reviews": data.get("reviews", [])
    }


def export_classroom_trust_pack(
    pack_name: str,
    subject: str,
    class_name: str,
    author: str,
    description: str,
    scope: str = "all"
) -> Dict:
    """
    Đóng gói danh sách nguồn tin cậy hiện tại thành Gói Nguồn Lớp Học (Classroom Trust Pack)
    dạng Portable JSON để chia sẻ Offline cho bạn bè / nhóm lớp.
    """
    import datetime
    profile = load_user_profile()
    
    selected_domains = {}
    if scope in ("news", "all"):
        selected_domains["news"] = dict(profile.get("news", {}))
    if scope in ("law", "all"):
        selected_domains["law"] = dict(profile.get("law", {}))

    pack = {
        "pack_format": "CFE-DRAG-CLASSROOM-TRUST-PACK-V1",
        "pack_name": (pack_name or "Gói Nguồn Nhóm Lớp").strip(),
        "subject": (subject or "Tổng hợp").strip(),
        "class_name": (class_name or "Nhóm Offline").strip(),
        "author": (author or "Giáo viên / Lớp trưởng").strip(),
        "description": (description or "Danh sách nguồn tin cậy chuẩn môn học dành cho nhóm học sinh.").strip(),
        "domains": selected_domains,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    return pack


def import_classroom_trust_pack(pack_data: Dict, merge_mode: str = "merge") -> Dict:
    """
    Nạp một Gói Nguồn Lớp Học (Classroom Trust Pack) từ file JSON hoặc text chia sẻ offline:
      - merge_mode = 'merge': Giữ các tùy chỉnh cũ, chỉ ghi đè/bổ sung các domain từ gói.
      - merge_mode = 'replace': Thay thế toàn bộ hồ sơ nguồn hiện tại bằng gói mới.
    """
    if not isinstance(pack_data, dict) or "domains" not in pack_data:
        raise ValueError("Dữ liệu Gói Nguồn không hợp lệ hoặc thiếu cấu trúc 'domains'.")

    incoming_domains = pack_data.get("domains", {})
    profile = {} if merge_mode == "replace" else load_user_profile()

    news_imported = 0
    law_imported = 0

    if "news" in incoming_domains and isinstance(incoming_domains["news"], dict):
        profile.setdefault("news", {})
        for dom, tier in incoming_domains["news"].items():
            norm = _normalize_domain(dom)
            if norm and "." in norm and int(tier) in (0, 1, 2, 3):
                profile["news"][norm] = int(tier)
                news_imported += 1

    if "law" in incoming_domains and isinstance(incoming_domains["law"], dict):
        profile.setdefault("law", {})
        for dom, tier in incoming_domains["law"].items():
            norm = _normalize_domain(dom)
            if norm and "." in norm and int(tier) in (0, 1, 2, 3):
                profile["law"][norm] = int(tier)
                law_imported += 1

    save_user_profile(profile)
    return {
        "status": "success",
        "pack_name": pack_data.get("pack_name", "Gói nguồn đã nạp"),
        "subject": pack_data.get("subject", ""),
        "author": pack_data.get("author", ""),
        "news_imported": news_imported,
        "law_imported": law_imported,
        "total_imported": news_imported + law_imported,
        "current_profile": profile
    }


# =====================================================================
# KHÔNG GIAN NHÓM & CHIA SẺ DỮ LIỆU KIỂM CHỨNG (TEAMS WORKSPACES)
# =====================================================================
_TEAMS_DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "teams_data.json"
)

def load_teams() -> Dict[str, Dict]:
    """Đọc danh sách các nhóm học tập / nghiên cứu và dữ liệu chia sẻ."""
    if not os.path.exists(_TEAMS_DATA_PATH):
        initial_teams = {
            "TEAM-TOAN-12": {
                "team_id": "TEAM-TOAN-12",
                "team_name": "📐 Nhóm Ôn thi Toán THPT 12A1",
                "subject": "Toán học 12",
                "author": "Thầy Tuấn & Lớp 12A1",
                "description": "Nhóm cùng kiểm chứng các bài toán khảo sát đồ thị, tiệm cận, đạo hàm và tích phân.",
                "members": ["Thầy Tuấn (Trưởng nhóm)", "Bạn Nam (12A1)", "Bạn Linh", "Bạn Minh"],
                "created_at": "2026-10-21 08:00",
                "trust_pack_id": "pack_toan_thpt",
                "trust_profile": {
                    "news": {"toanmath.com": 1, "moet.gov.vn": 1, "vietjack.com": 2},
                    "law": {}
                },
                "shared_claims": [
                    {
                        "id": "claim-toan-01",
                        "author": "Bạn Nam (12A1)",
                        "date": "2026-10-22 14:15",
                        "claim_text": "Đồ thị hàm số y = (2x + 1)/(x - 1) có tiệm cận đứng x = 1 và tiệm cận ngang y = 2.",
                        "verdict": "CONFIRMED_TRUE",
                        "confidence_percent": 98.0,
                        "domain": "textbook",
                        "notes": "Đã check bằng SymPy CAS và đối chiếu SGK KNTT, chuẩn xác 100%!",
                        "comments": [
                            {"author": "Thầy Tuấn", "comment": "Rất chuẩn, các bạn lưu lại vào vở ôn thi nhé.", "date": "2026-10-22 14:30"}
                        ]
                    }
                ]
            },
            "TEAM-GDCD-LUAT": {
                "team_id": "TEAM-GDCD-LUAT",
                "team_name": "⚖️ Nhóm Nghiên cứu Pháp luật Đại cương",
                "subject": "Giáo dục Công dân & Luật",
                "author": "Nhóm SV K47 Luật",
                "description": "Cùng chia sẻ và xác minh các quy định xử phạt vi phạm giao thông theo Nghị định 168/2024.",
                "members": ["Bạn Hoàng (Trưởng nhóm)", "Bạn Thảo", "Bạn Cường"],
                "created_at": "2026-10-21 09:30",
                "trust_pack_id": "pack_gdcd_phapluat",
                "trust_profile": {
                    "news": {"chinhphu.vn": 1, "baochinhphu.vn": 1},
                    "law": {"vbpl.vn": 1, "thuvienphapluat.vn": 1, "moj.gov.vn": 1}
                },
                "shared_claims": [
                    {
                        "id": "claim-luat-01",
                        "author": "Bạn Hoàng",
                        "date": "2026-10-22 16:40",
                        "claim_text": "Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 800.000 đồng đến 1.000.000 đồng.",
                        "verdict": "CONFIRMED_FALSE",
                        "confidence_percent": 94.5,
                        "domain": "law",
                        "notes": "Mức phạt cũ là 800k - 1tr, Nghị định 168 mới đã tăng lên 4 - 6 triệu đồng! AI bịa luật cũ.",
                        "comments": [
                            {"author": "Bạn Thảo", "comment": "May quá mình vừa kiểm tra lại, suýt thì nhầm luật cũ.", "date": "2026-10-22 17:00"}
                        ]
                    }
                ]
            }
        }
        try:
            with open(_TEAMS_DATA_PATH, "w", encoding="utf-8") as f:
                json.dump(initial_teams, f, ensure_ascii=False, indent=2)
            return initial_teams
        except Exception:
            return {}

    try:
        with open(_TEAMS_DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_teams(teams: Dict[str, Dict]) -> None:
    """Lưu danh sách nhóm xuống file JSON."""
    with open(_TEAMS_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(teams, f, ensure_ascii=False, indent=2)


def create_team(
    team_name: str,
    subject: str,
    author: str,
    description: str,
    trust_profile: Optional[Dict] = None
) -> Dict:
    """Tạo một nhóm học tập / nghiên cứu mới (Teams Workspace)."""
    import datetime
    import random
    import string
    code = "TEAM-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=5))
    profile = trust_profile if trust_profile else load_user_profile()
    
    new_team = {
        "team_id": code,
        "team_name": (team_name or "Nhóm Nghiên cứu Mới").strip(),
        "subject": (subject or "Tổng hợp").strip(),
        "author": (author or "Người tạo nhóm").strip(),
        "description": (description or "Không gian chia sẻ và kiểm chứng thông tin của nhóm.").strip(),
        "members": [(author or "Người tạo nhóm").strip()],
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "trust_pack_id": "custom",
        "trust_profile": profile,
        "shared_claims": []
    }
    teams = load_teams()
    teams[code] = new_team
    save_teams(teams)
    return new_team


def join_team(team_id: str, member_name: str) -> Dict:
    """Tham gia vào một nhóm đã có thông qua Mã Nhóm (Team ID)."""
    teams = load_teams()
    code = (team_id or "").strip().upper()
    if code not in teams:
        raise ValueError(f"Không tìm thấy nhóm với mã '{team_id}'. Vui lòng kiểm tra lại mã nhóm.")
    team = teams[code]
    name = (member_name or "Thành viên mới").strip()
    if name not in team.get("members", []):
        team.setdefault("members", []).append(name)
        save_teams(teams)
    return team


def share_claim_to_team(
    team_id: str,
    claim_text: str,
    verdict: str,
    confidence_percent: float,
    domain: str,
    author: str,
    notes: str = ""
) -> Dict:
    """Chia sẻ một kết quả kiểm chứng (Verification Result) vào Nhóm để các bạn cùng xem và thảo luận."""
    import datetime
    import uuid
    teams = load_teams()
    code = (team_id or "").strip().upper()
    if code not in teams:
        raise ValueError(f"Mã nhóm '{team_id}' không tồn tại.")
    team = teams[code]
    claim_item = {
        "id": f"claim-{uuid.uuid4().hex[:6]}",
        "author": (author or "Thành viên").strip()[:30],
        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "claim_text": (claim_text or "").strip()[:500],
        "verdict": verdict,
        "confidence_percent": round(float(confidence_percent), 1),
        "domain": domain,
        "notes": (notes or "").strip()[:300],
        "comments": []
    }
    team.setdefault("shared_claims", []).insert(0, claim_item)
    # Giới hạn tối đa 50 bài kiểm chứng gần nhất trong nhóm
    team["shared_claims"] = team["shared_claims"][:50]
    save_teams(teams)
    return claim_item


def add_team_comment(team_id: str, claim_id: str, author: str, comment: str) -> Dict:
    """Thêm bình luận / thảo luận vào một bài kiểm chứng trong nhóm."""
    import datetime
    teams = load_teams()
    code = (team_id or "").strip().upper()
    if code not in teams:
        raise ValueError(f"Mã nhóm '{team_id}' không tồn tại.")
    team = teams[code]
    for c in team.get("shared_claims", []):
        if c.get("id") == claim_id:
            new_comm = {
                "author": (author or "Thành viên").strip()[:30],
                "comment": (comment or "").strip()[:300],
                "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            }
            c.setdefault("comments", []).append(new_comm)
            save_teams(teams)
            return new_comm
    raise ValueError(f"Không tìm thấy bài kiểm chứng '{claim_id}' trong nhóm.")


def sync_team_trust_profile(team_id: str, merge_mode: str = "merge") -> Dict:
    """Đồng bộ hồ sơ nguồn tin cậy của nhóm vào máy cá nhân người dùng."""
    teams = load_teams()
    code = (team_id or "").strip().upper()
    if code not in teams:
        raise ValueError(f"Mã nhóm '{team_id}' không tồn tại.")
    team = teams[code]
    team_profile = team.get("trust_profile", {})
    return import_classroom_trust_pack({
        "pack_name": team.get("team_name", "Gói nguồn Nhóm"),
        "subject": team.get("subject", ""),
        "author": team.get("author", ""),
        "domains": team_profile
    }, merge_mode=merge_mode)


# =====================================================================
# BỘ ĐỀ XUẤT PHÂN TẦNG NGUỒN TỰ ĐỘNG (SOURCE TIER RECOMMENDER & AUDIT)
# =====================================================================
_SOCIAL_OR_BLOG_HOSTS = (
    "facebook.com", "fb.com", "tiktok.com", "youtube.com", "youtu.be",
    "blogspot.com", "wordpress.com", "medium.com", "reddit.com",
    "x.com", "twitter.com", "threads.net", "zalo.me", "telegram.org",
    "t.me", "wixsite.com", "weebly.com",
)


def recommend_source_tier(domain: str, scope: str = "news") -> Dict:
    """
    Phân tích nhanh một tên miền (mới hoặc đã có) và đề xuất Tier khuyến nghị
    (Tier 1 / 2 / 3) dựa trên 2 tầng kiểm định không cần gọi mạng:
      - Tầng 1 (Cấu trúc & Danh mục chuẩn JTI/Pháp lý): kiểm tra đuôi .gov.vn/.edu.vn/.int,
        danh mục chuẩn (news_sources / law_sources / SUGGESTED_COMMUNITY_DOMAINS), và dấu hiệu MXH/blog.
      - Tầng 2 (Lịch sử Thực nghiệm Empirical C3 & Đánh giá Cộng đồng): đếm chính xác số cặp
        evidence đã từng đối chiếu (n, correct, accuracy) và lượt upvote/downvote cộng đồng.

    Người dùng vẫn giữ toàn quyền chọn Tier 1/2/3/Chặn; hàm này chỉ cung cấp
    khuyến nghị minh bạch (Recommended Tier) để tránh chọn mù.
    """
    dom = _normalize_domain(domain)
    if not dom or "." not in dom:
        raise ValueError("Tên miền không hợp lệ (ví dụ hợp lệ: vnexpress.net, moh.gov.vn).")

    scope_key = "law" if (scope or "").lower() == "law" else "news"

    # 1. Tra cứu danh mục chuẩn hệ thống (Recommended Defaults)
    registry_tier = None
    registry_label = ""
    try:
        from configs import news_sources, law_sources
        if scope_key == "law":
            rec_map = law_sources.recommended_law_domains()
        else:
            rec_map = news_sources.recommended_tier_domains()

        for reg_dom, t in rec_map.items():
            if dom == reg_dom or dom.endswith("." + reg_dom):
                registry_tier = int(t)
                registry_label = f"Đã có trong danh mục chuẩn ({scope_key.upper()} Tier {t})"
                break
    except Exception:
        pass

    # Tra cứu danh sách gợi ý cộng đồng / tổ chức quốc tế
    community_suggested_tier = None
    community_suggested_label = ""
    for item in SUGGESTED_COMMUNITY_DOMAINS:
        sdom = _normalize_domain(item.get("domain", ""))
        if sdom and (dom == sdom or dom.endswith("." + sdom)):
            community_suggested_tier = int(item.get("suggested_tier", 2))
            community_suggested_label = item.get("label", sdom)
            break

    # 2. Thu thập số cặp evidence thực nghiệm (Empirical C3)
    deltas = load_empirical_c3_deltas()
    ev_n = 0
    ev_correct = 0
    for k, v in deltas.items():
        if k == dom or k.endswith("." + dom) or dom.endswith("." + k):
            ev_n += int(v.get("n", 0))
            ev_correct += int(v.get("correct", 0))
    ev_acc = round(ev_correct / ev_n, 4) if ev_n > 0 else None

    # 3. Thu thập đánh giá cộng đồng (Upvotes / Downvotes)
    fb = get_source_feedback_summary(dom)
    upvotes = int(fb.get("upvotes", 0))
    downvotes = int(fb.get("downvotes", 0))

    # 4. Suy luận Tier khuyến nghị & giải thích lý do minh bạch
    reasons: List[str] = []
    warnings: List[str] = []
    verified_status = "UNVERIFIED_NEW"  # VERIFIED_REGISTRY | EMPIRICALLY_AUDITED | UNVERIFIED_NEW | LOW_TRUST_WARNING

    is_gov_or_intl = (
        dom.endswith(".gov.vn")
        or dom.endswith(".gov")
        or dom.endswith(".int")
        or dom.endswith(".edu.vn")
        or dom.endswith(".ac.vn")
    )
    is_social_or_blog = any(
        dom == h or dom.endswith("." + h) for h in _SOCIAL_OR_BLOG_HOSTS
    )

    if registry_tier is not None:
        recommended_tier = registry_tier
        verified_status = "VERIFIED_REGISTRY"
        reasons.append(f"Nguồn đã được kiểm định trong danh mục chuẩn JTI/Pháp lý ({registry_label}).")
    elif is_social_or_blog:
        recommended_tier = 3
        verified_status = "LOW_TRUST_WARNING"
        warnings.append("Tên miền thuộc nền tảng mạng xã hội/blog cá nhân, không có biên tập kiểm duyệt độc lập.")
        reasons.append("Khuyến nghị đặt Tier 3 (Tham khảo, w=0.2) hoặc Chặn để tránh nhiễu đồng thuận.")
    elif is_gov_or_intl:
        recommended_tier = 1
        verified_status = "VERIFIED_REGISTRY"
        reasons.append("Tên miền cơ quan Nhà nước / giáo dục / tổ chức quốc tế (.gov.vn, .edu.vn, .int).")
    elif community_suggested_tier is not None:
        recommended_tier = community_suggested_tier
        verified_status = "VERIFIED_REGISTRY"
        reasons.append(f"Nguồn tổ chức/cộng đồng uy tín được gợi ý sẵn: {community_suggested_label}.")
    else:
        # Nguồn hoàn toàn mới: dựa vào lịch sử đối chiếu Empirical C3 (nếu có), mặc định thận trọng Tier 3
        if ev_n >= 5 and ev_acc is not None and ev_acc >= 0.85:
            recommended_tier = 2
            verified_status = "EMPIRICALLY_AUDITED"
            reasons.append(
                f"Đã qua {ev_n} cặp đối chiếu thực nghiệm với tỷ lệ chính xác cao ({ev_acc * 100:.1f}%)."
            )
        elif ev_n >= 3 and ev_acc is not None and ev_acc < 0.60:
            recommended_tier = 3
            verified_status = "LOW_TRUST_WARNING"
            warnings.append(
                f"Tỷ lệ trùng khớp thực nghiệm thấp ({ev_correct}/{ev_n} = {ev_acc * 100:.1f}%)."
            )
            reasons.append("Khuyến nghị giữ ở Tier 3 hoặc Chặn.")
        else:
            recommended_tier = 3
            verified_status = "UNVERIFIED_NEW"
            reasons.append(
                "Nguồn mới chưa có trong danh mục kiểm định (Conservative Prior: khởi điểm Tier 3, "
                "trọng số sẽ tự tăng dần qua Empirical Bayes khi đối chiếu đúng thực tế)."
            )

    # Bổ sung thông tin cặp evidence & cộng đồng vào giải thích
    if ev_n > 0 and ev_acc is not None:
        evidence_summary = f"Đã đối chiếu {ev_n} cặp evidence (khớp {ev_correct}/{ev_n} = {ev_acc * 100:.1f}%)."
    else:
        evidence_summary = "Chưa từng đối chiếu cặp evidence nào (0 cặp)."

    if upvotes > 0 or downvotes > 0:
        reasons.append(f"Phản hồi cộng đồng: {upvotes} lượt tin cậy / {downvotes} lượt báo xấu.")

    tier_labels = {
        1: "Tier 1 (w = 1.0 - Nguồn gốc / Tối cao)",
        2: "Tier 2 (w = 0.6 - Báo chí / Chính thống)",
        3: "Tier 3 (w = 0.2 - Tham khảo / Tổng hợp)",
        0: "Tier 0 (w = 0.0 - Chặn nguồn)",
    }

    return {
        "domain": dom,
        "scope": scope_key,
        "recommended_tier": recommended_tier,
        "recommended_tier_label": tier_labels.get(recommended_tier, f"Tier {recommended_tier}"),
        "verified_status": verified_status,
        "in_official_registry": registry_tier is not None,
        "registry_tier": registry_tier,
        "evidence_pairs_tested": ev_n,
        "evidence_pairs_correct": ev_correct,
        "evidence_accuracy": ev_acc,
        "evidence_summary": evidence_summary,
        "community_upvotes": upvotes,
        "community_downvotes": downvotes,
        "reasons": reasons,
        "warnings": warnings,
    }




