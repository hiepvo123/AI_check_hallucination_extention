# -*- coding: utf-8 -*-
"""
Vietnamese 4-Level Hierarchical & Linguistic Micro-Slot Decomposer
==================================================================
Thesis: "Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"

Implements the 4-Level Fine-Grained Decomposition Architecture tailored specifically
to Vietnam's Party–State institutional ecosystem and Vietnamese lexical/morphological richness:

- Level 1 (Proposition Segmentation): Splits compound Vietnamese sentences into atomic clauses
  while preserving shared subjects (PropSegmEnt — Chen et al., ACL 2023; FActScore — Min et al., EMNLP 2023).
- Level 2 & 3 (Vietnam-Specific Institutional Sub-Domain Taxonomy & Official Party-State Organ Mapping):
  Maps each atomic proposition into 12 specialized Vietnamese sub-domains, binding each to its exact
  Party/State official announcement portals (theo Nghị định 42/2022/NĐ-CP, Nghị định 87/2022/NĐ-CP,
  Quyết định 362/QĐ-TTg, Luật Báo chí 2016 và Nghị quyết 18-NQ/TW tinh gọn bộ máy 2025).
- Level 4 (Vietnamese-Specific Lexical & Morphological 6-Slot Micro-Decomposition):
  Decomposes each proposition into 6 Vietnamese linguistic micro-slots to pinpoint the exact
  hallucinated span (FAVA — Mishra et al., ICLR 2024):
    1. SLOT_HAN_VIET_LEGAL_TERM : Cặp tối thiểu từ ghép Hán-Việt pháp lý/học thuật
       (tước vs thu hồi vs tịch thu vs tạm giữ; miễn vs giảm vs gia hạn; đình chỉ vs bãi bỏ;
        công lập vs tư thục; cực đại vs giá trị lớn nhất; đồng biến vs nghịch biến).
    2. SLOT_MODAL_ASPECT_PARTICLE: Tiểu từ tình thái, thời thể & tiền giả định tiếng Việt
       ('mới chỉ / bước đầu / thí điểm' vs 'đã đồng loạt / chính thức'; 'dự kiến / lấy ý kiến' vs 'bắt buộc').
    3. SLOT_VERNACULAR_NUM_BOUND : Quán ngữ biên độ & đơn vị số học tiếng Việt
       ('kịch khung' = max_bound, 'mức sàn / tối thiểu' = min_bound, 'gấp đôi / nửa triệu').
    4. SLOT_ENTITY_SUBJECT_SCOPE : Chủ thể phương tiện / mặt hàng / địa phương & lượng từ phạm vi.
    5. SLOT_EXCEPTION_CONDITION  : Mệnh đề ngoại lệ & điều kiện ràng buộc ('trừ trường hợp', 'đối với').
    6. SLOT_DIRECTION_ORDER      : Trật tự từ tuyến tính phi giao hoán ('F(a) trừ F(b)', 'tăng từ A lên B').
"""

from __future__ import annotations
import re
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# CẤP ĐỘ 2 & 3: PHÂN LOẠI TIỂU MIỀN ĐẶC THÙ VIỆT NAM & NGUỒN PHÁT NGÔN CHÍNH THỨC CỦA ĐẢNG - NHÀ NƯỚC
# Căn cứ pháp lý xác lập nguồn chính thống:
#   - Nghị định 42/2022/NĐ-CP của Chính phủ về cung cấp thông tin của cơ quan nhà nước trên môi trường mạng
#   - Nghị định 87/2022/NĐ-CP quy định chức năng của Thông tấn xã Việt Nam (TTXVN - Cơ quan thông tấn quốc gia)
#   - Quyết định 362/QĐ-TTg của Thủ tướng Chính phủ về Quy hoạch phát triển và quản lý báo chí toàn quốc
#   - Nghị quyết 18-NQ/TW (cập nhật hợp nhất các Bộ và cơ quan báo chí Trung ương năm 2025)
# ==============================================================================

VN_SUBDOMAIN_TAXONOMY: Dict[str, Dict] = {
    # --- NHÁNH 1: CHỦ TRƯƠNG CỦA ĐẢNG, CHÍNH SÁCH NHÀ NƯỚC & TIN TỨC THỜI SỰ ---
    "VN_News.Party_State_Resolution": {
        "macro_domain": "news",
        "name_vn": "Chủ trương của Đảng, Nghị quyết Trung ương & Tinh gọn Bộ máy / Sáp nhập Hành chính",
        "legal_basis": "Nghị quyết 18-NQ/TW; Quyết định 362/QĐ-TTg (Khối cơ quan ngôn luận Trung ương của Đảng & Nhà nước)",
        "official_party_state_sources": [
            "nhandan.vn",                  # Báo Nhân Dân - Cơ quan Trung ương của ĐCSVN (gồm cả dcs.nhandan.vn)
            "tapchicongsan.org.vn",        # Tạp chí Cộng sản - Cơ quan lý luận chính trị của BCH Trung ương Đảng
            "chinhphu.vn",                 # Cổng Thông tin điện tử Chính phủ
            "baochinhphu.vn",              # Cơ quan ngôn luận của Chính phủ
            "xaydungchinhsach.chinhphu.vn",# Chuyên trang Xây dựng Chính sách & Pháp luật - Chính phủ
            "quochoi.vn",                  # Cổng Thông tin điện tử Quốc hội
            "vnanet.vn",                   # Thông tấn xã Việt Nam (TTXVN)
        ],
        "keywords": [
            "nghị quyết", "bộ chính trị", "ban bí thư", "trung ương đảng", "tinh gọn bộ máy",
            "sáp nhập tỉnh", "sáp nhập xã", "đơn vị hành chính", "bộ nội vụ", "quốc hội thông qua",
        ],
    },
    "VN_News.Edu_Admission_Tuition": {
        "macro_domain": "news",
        "name_vn": "Giáo dục Phổ thông, Thi Tốt nghiệp THPT, Tuyển sinh & Học phí Công lập",
        "legal_basis": "Nghị định 42/2022/NĐ-CP (Cổng TTĐT Bộ GD&ĐT & Báo Chính phủ)",
        "official_party_state_sources": [
            "moet.gov.vn", "chinhphu.vn", "baochinhphu.vn", "nhandan.vn", "vnanet.vn",
        ],
        "keywords": [
            "bộ giáo dục", "thi tốt nghiệp thpt", "học phí", "học sinh", "sinh viên",
            "thạc sĩ", "trường công lập", "trường tư thục", "điểm chuẩn", "môn thi",
        ],
    },
    "VN_News.Macro_Commodity_Price": {
        "macro_domain": "news",
        "name_vn": "Điều hành Giá Nhà nước (Liên Bộ Công Thương - Tài chính), Xăng dầu, Vàng SJC, GDP & CPI",
        "legal_basis": "Nghị định 83/2014/NĐ-CP & NĐ 80/2023/NĐ-CP về kinh doanh xăng dầu; Luật Thống kê",
        "official_party_state_sources": [
            "moit.gov.vn", "mof.gov.vn", "nso.gov.vn", "sbv.gov.vn",
            "thoibaotaichinhvietnam.vn", "baochinhphu.vn", "vnanet.vn",
        ],
        "keywords": [
            "giá xăng", "ron 95", "e5 ron 92", "dầu diesel", "liên bộ công thương",
            "cục thống kê", "tăng trưởng gdp", "cpi", "vàng sjc", "giá điện",
        ],
    },
    "VN_News.Citizen_VNeID_PublicService": {
        "macro_domain": "news",
        "name_vn": "Đề án 06, Định danh Điện tử VNeID, Thẻ Căn cước & Dịch vụ công Quốc gia",
        "legal_basis": "Luật Căn cước 2023; Đề án 06/QĐ-TTg của Thủ tướng Chính phủ",
        "official_party_state_sources": [
            "mps.gov.vn", "dichvucong.gov.vn", "chinhphu.vn", "cand.vn", "baochinhphu.vn",
        ],
        "keywords": [
            "thẻ căn cước", "căn cước công dân", "vneid", "định danh điện tử",
            "đăng ký khai sinh", "dịch vụ công", "đề án 06", "thường trú", "tạm trú",
        ],
    },

    # --- NHÁNH 2: PHÁP LUẬT & VĂN BẢN QUY PHẠM PHÁP LUẬT VIỆT NAM ---
    "VN_Law.Traffic_Decree168": {
        "macro_domain": "law",
        "name_vn": "Trật tự An toàn Giao thông Đường bộ (Luật TTATGT 2024 & Nghị định 168/2024/NĐ-CP)",
        "legal_basis": "CSDL Quốc gia về VBPL (vbpl.vn) & Công báo Nước CHXHCN Việt Nam (congbao.chinhphu.vn)",
        "official_party_state_sources": [
            "vbpl.vn", "congbao.chinhphu.vn", "csgt.vn", "mps.gov.vn", "chinhphu.vn", "cand.vn",
        ],
        "keywords": [
            "nghị định 168", "nghị định 100", "vượt đèn đỏ", "nồng độ cồn", "quá tốc độ",
            "giấy phép lái xe", "trừ điểm", "tước quyền sử dụng", "xe máy", "ô tô",
        ],
    },
    "VN_Law.Civil_Interest_Contract": {
        "macro_domain": "law",
        "name_vn": "Pháp luật Dân sự, Trần Lãi suất Cho vay & Hợp đồng (Bộ luật Dân sự 2015)",
        "legal_basis": "Điều 468 Bộ luật Dân sự 2015 (Luật số 91/2015/QH13)",
        "official_party_state_sources": [
            "vbpl.vn", "moj.gov.vn", "sbv.gov.vn", "toaan.gov.vn", "congbao.chinhphu.vn",
        ],
        "keywords": [
            "bộ luật dân sự", "điều 468", "lãi suất", "cho vay", "hợp đồng vay",
        ],
    },
    "VN_Law.Labor_Retirement_SocialIns": {
        "macro_domain": "law",
        "name_vn": "Pháp luật Lao động, Lộ trình Tuổi nghỉ hưu & Bảo hiểm Xã hội (BLLĐ 2019)",
        "legal_basis": "Điều 169 Bộ luật Lao động 2019 & Nghị định 135/2020/NĐ-CP",
        "official_party_state_sources": [
            "vbpl.vn", "moha.gov.vn", "baohiemxahoi.gov.vn", "chinhphu.vn",
        ],
        "keywords": [
            "bộ luật lao động", "điều 169", "tuổi nghỉ hưu", "lao động nam", "lao động nữ", "bảo hiểm xã hội",
        ],
    },
    "VN_Law.Criminal_Penal_Sanction": {
        "macro_domain": "law",
        "name_vn": "Pháp luật Hình sự & Khung Hình phạt Tù / Cải tạo (Bộ luật Hình sự)",
        "legal_basis": "Bộ luật Hình sự 2015 (sửa đổi, bổ sung 2017)",
        "official_party_state_sources": [
            "vbpl.vn", "toaan.gov.vn", "vksndtc.gov.vn", "mps.gov.vn", "moj.gov.vn",
        ],
        "keywords": [
            "bộ luật hình sự", "phạt tù", "tù giam", "cải tạo không giam giữ", "bị can", "bị cáo",
        ],
    },
    "VN_Law.Health_Medical_Bioethics": {
        "macro_domain": "law",
        "name_vn": "Pháp luật Y tế, Khám chữa bệnh, BHYT & Hiến ghép mô, bộ phận cơ thể người",
        "legal_basis": "Luật Khám bệnh, chữa bệnh 2023; Luật BHYT; Luật Hiến, lấy, ghép mô, bộ phận cơ thể người và hiến, lấy xác",
        "official_party_state_sources": [
            "moh.gov.vn", "vbpl.vn", "quochoi.vn", "chinhphu.vn", "kcb.vn", "vnhot.vn", "suckhoedoisong.vn",
        ],
        "keywords": [
            "y tế", "khám bệnh", "chữa bệnh", "bảo hiểm y tế", "ghép mô", "ghép tạng", "hiến tạng",
            "bộ phận cơ thể người", "hiến, lấy xác", "lấy xác", "dược", "vắc xin", "bệnh viện",
        ],
    },

    # --- NHÁNH 3: SÁCH GIÁO KHOA TOÁN THPT (CHƯƠNG TRÌNH GDPT 2018 - BỘ GD&ĐT) ---
    "VN_Math.Calculus_Analysis_11_12": {
        "macro_domain": "textbook",
        "name_vn": "Giải tích THPT Lớp 11–12 (Giới hạn, Đạo hàm, Cực trị, Tiệm cận, Tích phân Newton-Leibniz)",
        "legal_basis": "Thông tư 32/2018/TT-BGDĐT (Chương trình GDPT 2018 môn Toán)",
        "official_party_state_sources": ["SGK Toán 11-12 (NXB Giáo dục Việt Nam - Bộ GD&ĐT)"],
        "keywords": [
            "tích phân", "nguyên hàm", "đạo hàm", "cực trị", "cực đại", "cực tiểu",
            "đồng biến", "nghịch biến", "tiệm cận", "giới hạn",
        ],
    },
    "VN_Math.Geometry_Oxy_Oxyz_10_12": {
        "macro_domain": "textbook",
        "name_vn": "Hình học Giải tích Oxy & Không gian Oxyz Lớp 10–12 (Metric Euclid, Mặt phẳng, Mặt cầu)",
        "legal_basis": "Thông tư 32/2018/TT-BGDĐT (Chương trình GDPT 2018 môn Toán)",
        "official_party_state_sources": ["SGK Toán 10-12 (NXB Giáo dục Việt Nam - Bộ GD&ĐT)"],
        "keywords": [
            "oxyz", "oxy", "khoảng cách giữa hai điểm", "mặt phẳng", "mặt cầu", "vectơ", "elip", "hypebol",
        ],
    },
}


# ==============================================================================
# CẤP ĐỘ 4: BỘ TỪ ĐIỂN PHONG PHÚ & ĐẶC THÙ NGÔN NGỮ HỌC TIẾNG VIỆT (VIETNAMESE LINGUISTIC MICRO-SLOTS)
# ==============================================================================

# 1. Cặp tối thiểu Hán-Việt & Thuật ngữ Chuyên ngành (Sino-Vietnamese Minimal-Pair Traps)
#    Chỉ lệch 1 hình vị nhưng đảo ngược hoàn toàn bản chất pháp lý / toán học
VN_SINO_MINIMAL_PAIRS: List[Tuple[str, List[str], List[str], str]] = [
    (
        "SANCTION_SEIZURE_VS_SUSPENSION",
        [
            "tước quyền sử dụng giấy phép lái xe", "tước giấy phép lái xe", "tước gplx",
            "trừ điểm giấy phép lái xe", "điểm giấy phép lái xe", "trừ điểm gplx", "tạm giữ",
        ],
        ["tịch thu phương tiện", "tịch thu xe", "sung công quỹ"],
        "Lỗi đánh tráo thuật ngữ chế tài Hán-Việt: 'Tước/trừ điểm GPLX hoặc tạm giữ có thời hạn' khác bản chất với 'Tịch thu phương tiện (sung công vĩnh viễn)'.",
    ),
    (
        "POLICY_EXEMPT_VS_REDUCE_VS_DEFER",
        ["giảm học phí", "giảm thuế", "gia hạn nộp thuế", "hoãn nộp"],
        ["miễn toàn bộ", "miễn 100%", "bỏ hoàn toàn", "xóa bỏ hoàn toàn"],
        "Lỗi đánh tráo mức độ ưu đãi Hán-Việt: 'Giảm / Gia hạn / Hoãn' (vẫn còn nghĩa vụ một phần hoặc nộp sau) bị biến thành 'Miễn toàn bộ / Xóa bỏ hoàn toàn (0%)'.",
    ),
    (
        "STATUS_SUSPEND_VS_ABOLISH",
        ["tạm đình chỉ", "tạm dừng", "lùi thời gian"],
        ["hủy bỏ hoàn toàn", "bãi bỏ hoàn toàn", "xóa sổ"],
        "Lỗi đánh tráo hiệu lực hành chính Hán-Việt: 'Tạm đình chỉ / Tạm dừng' (có thời hạn) bị biến thành 'Hủy bỏ / Bãi bỏ vĩnh viễn'.",
    ),
    (
        "SCHOOL_PUBLIC_VS_PRIVATE",
        ["trường công lập", "cơ sở giáo dục công lập"],
        ["trường tư thục", "ngoài công lập", "dân lập"],
        "Lỗi đánh tráo loại hình sở hữu: 'Công lập (Nhà nước)' khác biệt với 'Tư thục / Ngoài công lập'.",
    ),
    (
        "MATH_LOCAL_VS_GLOBAL_EXTREMA",
        ["điểm cực đại", "cực đại địa phương", "cực trị"],
        ["giá trị lớn nhất trên toàn tập xác định", "lớn nhất tuyệt đối trên toàn miền"],
        "Lỗi thuật ngữ Giải tích tiếng Việt: 'Điểm cực đại (Local Maximum tại lân cận x0)' không đồng nhất với 'Giá trị lớn nhất toàn cục (Global Maximum)'.",
    ),
    (
        "MATH_MONOTONICITY_DIRECTION",
        ["đồng biến"],
        ["nghịch biến"],
        "Lỗi thuật ngữ Giải tích Hán-Việt: 'Đồng biến (f'(x) > 0)' đối lập trực tiếp với 'Nghịch biến (f'(x) < 0)'.",
    ),
]

# 2. Hư từ / Phó từ Tiền giả định & Thời thể Tiếng Việt (Vietnamese Presuppositional & Aspectual Particles)
VN_RESTRICTIVE_PARTICLES = [
    "mới chỉ", "chỉ mới", "bước đầu", "thí điểm", "dự kiến", "đang lấy ý kiến",
    "dự thảo", "đề xuất", "khuyến khích", "trên tinh thần tự nguyện",
]
VN_ABSOLUTE_ENACTED_PARTICLES = [
    "đã đồng loạt", "chính thức bắt buộc", "áp dụng đại trà", "trên toàn quốc không ngoại lệ",
    "tất cả các trường trên toàn quốc", "đã chính thức áp dụng", "bắt buộc phải",
]

# 3. Quán ngữ Biên độ Số học Tiếng Việt (Vietnamese Idiomatic Numerical Bounds)
#    Trong tiếng Việt đời thường & báo chí: "kịch khung" = max(range), "mức sàn / tối thiểu" = min(range)
VN_MAX_BOUND_IDIOMS = ["kịch khung", "mức phạt cao nhất", "mức tối đa", "cao nhất lên tới", "trần"]
VN_MIN_BOUND_IDIOMS = ["mức thấp nhất", "mức tối thiểu", "mức sàn", "khởi điểm từ"]

# 4. Cặp Từ Ghép Việt Nam Dễ Gây Nhầm Lẫn Khái Niệm (Vietnamese Domain-Specific Confusable Compounds - Slot 7)
#    Khác với từ Hán-Việt trái nghĩa, đây là các cặp khái niệm song hành trong tuyển sinh, tiền lương, toán học
VN_CONFUSABLE_DOMAIN_COMPOUNDS: List[Tuple[str, List[str], List[str], str]] = [
    (
        "EDU_FLOOR_SCORE_VS_CUTOFF_SCORE",
        ["điểm sàn", "ngưỡng đảm bảo chất lượng đầu vào", "điểm nhận hồ sơ"],
        ["điểm chuẩn", "điểm trúng tuyển chính thức"],
        "Lỗi đánh tráo khái niệm Tuyển sinh Việt Nam: 'Điểm sàn (ngưỡng tối thiểu nhận hồ sơ)' bị biến thành 'Điểm chuẩn (điểm trúng tuyển thực tế)'.",
    ),
    (
        "LABOR_BASE_SALARY_VS_REGIONAL_MIN_WAGE",
        ["lương cơ sở", "mức lương cơ sở"],
        ["lương tối thiểu vùng", "mức lương tối thiểu vùng"],
        "Lỗi đánh tráo chế độ Tiền lương Việt Nam: 'Lương cơ sở (áp dụng cho cán bộ, công chức, viên chức)' khác hoàn toàn với 'Lương tối thiểu vùng (áp dụng cho doanh nghiệp)'.",
    ),
    (
        "MATH_DOMAIN_VS_RANGE",
        ["tập xác định"],
        ["tập giá trị"],
        "Lỗi đánh tráo khái niệm Hàm số: 'Tập xác định D (miền giá trị của biến x)' bị đánh tráo thành 'Tập giá trị T (miền giá trị của hàm y)'.",
    ),
    (
        "ADMIN_PERMANENT_VS_TEMPORARY_RESIDENCE",
        ["tạm trú", "đăng ký tạm trú"],
        ["thường trú", "hộ khẩu thường trú", "đăng ký thường trú"],
        "Lỗi đánh tráo thuật ngữ Cư trú: 'Đăng ký tạm trú (có thời hạn)' bị đánh tráo với 'Đăng ký thường trú (ổn định lâu dài)'.",
    ),
]

# 5. Cực tính Dụng học của Trợ từ Bị động Tiếng Việt: "ĐƯỢC" (+) vs "BỊ / PHẢI" (-) (Slot 8)
#    (Clark 1974; Nguyễn Tài Cẩn 1975; Simpson & Ho 2008)
VN_BENEFACTIVE_MARKERS = [
    "được miễn", "được giảm", "được cấp", "được cộng", "được hưởng", "được hỗ trợ", "được phép",
]
VN_ADVERSATIVE_OBLIGATION_MARKERS = [
    "bị thu", "phải đóng", "bị tước", "bị trừ", "bị cắt", "bị cấm", "không được hưởng", "không được cấp",
]

# 6. Toán tử Liên từ Logic Tiếng Việt: Hội (VÀ / ĐỒNG THỜI) vs Tuyển / Thay thế (HOẶC / THAY VÌ) (Slot 9)
VN_CONJUNCTIVE_MARKERS = ["và đồng thời", "đồng thời bị", "kèm theo hình thức", "vừa phải", "đáp ứng đủ cả"]
VN_ALTERNATIVE_MARKERS = ["thay vì", "chứ không bị", "miễn áp dụng hình thức", "chỉ cần một trong"]

# 7. Khung Hoàn cảnh 5 Chiều chống "Nói Khác Hoàn Cảnh" (5D Circumstantial Context Frame)
#    (1) Hoàn cảnh tình huống đặc biệt/tăng nặng (gây tai nạn, tái phạm, giờ cao điểm, khẩn cấp/dịch bệnh)
SITUATIONAL_SPECIAL_MARKERS = [
    "gây tai nạn giao thông", "nếu gây tai nạn", "trong trường hợp tái phạm", "khi tái phạm",
    "trong giờ cao điểm", "tình trạng khẩn cấp", "khi có dịch bệnh", "trong điều kiện lao động nặng nhọc",
]
#    (2) Hoàn cảnh giả định / kịch bản cảnh báo (giả sử, kịch bản xấu, nếu không...)
HYPOTHETICAL_SCENARIO_MARKERS = [
    "giả sử", "trong kịch bản", "kịch bản xấu nhất", "ví dụ minh họa", "nếu không kiểm soát",
]
#    (3) Hoàn cảnh thẩm quyền phát ngôn (ý kiến cá nhân đại biểu/chuyên gia bên lề vs quyết định chính thức của Bộ/Chính phủ)
PERSONAL_OPINION_SPEAKER_MARKERS = [
    "một chuyên gia cho rằng", "chuyên gia kiến nghị", "đại biểu đề xuất",
    "ý kiến thảo luận tại tổ", "ý kiến cá nhân", "một số ý kiến đề nghị",
]
OFFICIAL_STATE_DECISION_MARKERS = [
    "chính phủ chính thức quyết định", "bộ giáo dục chính thức quyết định",
    "quốc hội đã thông qua quyết định", "nhà nước chính thức ban hành",
    "chính thức áp dụng",
]


def check_circumstantial_context_shift(evidence_text: str, claim: str) -> Optional[Dict]:
    """
    Chuyên trị lỗi "NÓI KHÁC HOÀN CẢNH" (5D Circumstantial Context Shift Detection):
    Phát hiện khi câu nói hoặc con số có thật trong bài báo gốc nhưng bị bóc tách ra khỏi
    hoàn cảnh gốc của nó theo 4 chiều:
      1. Lệch Hoàn cảnh Tình huống Đặc biệt (Situational Shift: 'khi gây tai nạn / tái phạm / giờ cao điểm' -> bình thường).
      2. Lệch Hoàn cảnh Giả định / Kịch bản (Hypothetical Shift: 'giả sử / kịch bản xấu' -> sự thật đã xảy ra).
      3. Lệch Hoàn cảnh Chủ thể Phát ngôn (Speaker Authority Shift: 'ý kiến chuyên gia / đại biểu đề xuất' -> 'Chính phủ chính thức quyết định').
      4. Lệch Hoàn cảnh Không gian / Địa giới (Spatial Jurisdiction Shift: chính sách của 1 địa phương/nước ngoài -> toàn quốc/địa phương khác).
    """
    if not evidence_text or not claim:
        return None
    ev_l = evidence_text.lower()
    cl_l = claim.lower()

    # Chiều 1: Hoàn cảnh tình huống đặc biệt / tăng nặng bị lược bỏ
    ev_sit = [m for m in SITUATIONAL_SPECIAL_MARKERS if m in ev_l]
    cl_sit = [m for m in SITUATIONAL_SPECIAL_MARKERS if m in cl_l]
    if ev_sit and not cl_sit:
        return {
            "is_context_shift": True,
            "shift_type": "SITUATIONAL_CIRCUMSTANCE_SHIFT",
            "original_context": ev_sit[0],
            "claim_context": "hoàn cảnh bình thường / đại trà",
            "reason": (
                f"Lỗi Nói Khác Hoàn Cảnh (Tình huống đặc biệt): Nguồn gốc chỉ áp dụng trong hoàn cảnh "
                f"'{ev_sit[0]}', nhưng câu phát biểu đã áp đặt cho hoàn cảnh thông thường."
            ),
        }

    # Chiều 2: Hoàn cảnh giả định / kịch bản cảnh báo bị biến thành sự kiện thật
    ev_hyp = [m for m in HYPOTHETICAL_SCENARIO_MARKERS if m in ev_l]
    cl_hyp = [m for m in HYPOTHETICAL_SCENARIO_MARKERS if m in cl_l]
    if ev_hyp and not cl_hyp:
        return {
            "is_context_shift": True,
            "shift_type": "HYPOTHETICAL_TO_FACTUAL_SHIFT",
            "original_context": ev_hyp[0],
            "claim_context": "khẳng định thực tế đã xảy ra",
            "reason": (
                f"Lỗi Nói Khác Hoàn Cảnh (Giả định -> Thực tế): Nguồn gốc đang đặt trong hoàn cảnh giả định "
                f"('{ev_hyp[0]}'), không phải sự việc thực tế đã diễn ra."
            ),
        }

    # Chiều 3: Hoàn cảnh thẩm quyền phát ngôn (Ý kiến cá nhân/chuyên gia -> Quyết định chính thức của Nhà nước)
    ev_op = [m for m in PERSONAL_OPINION_SPEAKER_MARKERS if m in ev_l]
    cl_off = [m for m in OFFICIAL_STATE_DECISION_MARKERS if m in cl_l]
    if ev_op and cl_off:
        return {
            "is_context_shift": True,
            "shift_type": "SPEAKER_AUTHORITY_SHIFT",
            "original_context": ev_op[0],
            "claim_context": cl_off[0],
            "reason": (
                f"Lỗi Nói Khác Hoàn Cảnh (Thẩm quyền phát ngôn): Nguồn gốc chỉ là '{ev_op[0]}' "
                f"(ý kiến thảo luận/kiến nghị cá nhân), nhưng bị gán thành '{cl_off[0]}'."
            ),
        }

    return None


# ==============================================================================
# BỘ PHÂN TÍCH CẤU TRÚC CÚ PHÁP TIẾNG VIỆT: TRẠNG NGỮ - CHỦ NGỮ - PHÓ TỪ - VỊ NGỮ
# Cơ sở lý thuyết Ngữ pháp Tiếng Việt:
#   - Nguyễn Tài Cẩn (1975), "Ngữ pháp Tiếng Việt" (Cấu trúc Danh ngữ & Động ngữ)
#   - Cao Xuân Hạo (1991), "Tiếng Việt: Sơ thảo ngữ pháp chức năng" (Cấu trúc Đề - Thuyết)
#   - Diệp Quang Ban (2005), "Ngữ pháp Tiếng Việt" (Trạng ngữ, Chủ ngữ, Vị ngữ)
# ==============================================================================

# 1. Dấu hiệu mở đầu Trạng ngữ đầu câu (Sentence-Initial Adjunct Markers, kết thúc bởi dấu phẩy ',')
ADJUNCT_PREFIX_RE = re.compile(
    r"^((?:theo|căn\s+cứ|tại|từ\s+ngày|từ\s+\d|trong\s+kỳ|sau\s+kỳ|sau\s+điều\s+chỉnh|hiện\s+nay|vừa\s+qua|ngày\s+\d|năm\s+\d)[^,]{1,95}),\s*(.+)$",
    re.IGNORECASE,
)

# 2. Dấu hiệu Biên giới Khởi đầu Vị ngữ (Predicate-Onset Boundary Markers)
#    Trong tiếng Việt (ngôn ngữ đơn lập không chia hình thái từ), ranh giới giữa Chủ ngữ (NP)
#    và Vị ngữ (VP) được đánh dấu bởi:
#      (a) Phó từ Thời-Thể / Tình thái / Phủ định (đã, đang, sẽ, vừa, mới, mới chỉ, chỉ mới, chưa, không, vẫn, đều, chính thức...)
#      (b) Trợ từ Thái bị động / Nghĩa vụ (bị, được, phải, cần, nên)
#      (c) Hệ từ & Động từ Quan hệ / Hành chính nòng cốt (là, bằng, có, gồm, công bố, ban hành, quy định, triển khai, quyết định...)
PREDICATE_ADVERB_MARKERS = [
    "mới chỉ", "chỉ mới", "vừa chính thức", "đã chính thức", "chính thức",
    "đã đồng loạt", "đồng loạt", "bước đầu", "hiện đang", "hiện mới",
    "đã", "đang", "sẽ", "vừa", "mới", "sắp", "chưa", "không", "chẳng", "vẫn", "đều", "cũng",
]

PREDICATE_AUX_AND_CORE_VERBS = [
    "bị", "được", "phải", "cần", "nên", "có thể",
    "là", "bằng", "gồm", "đạt", "thuộc",
    "công bố", "ban hành", "quy định", "triển khai", "quyết định", "thông báo",
    "áp dụng", "đề xuất", "khuyến khích", "nghiêm cấm", "cấm", "phạt", "tăng", "giảm", "giữ nguyên", "điều chỉnh",
]

_ALL_PRED_ONSETS = sorted(
    set(PREDICATE_ADVERB_MARKERS + PREDICATE_AUX_AND_CORE_VERBS),
    key=len,
    reverse=True,
)
_PRED_ONSET_RE = re.compile(
    r"^(.+?)\s+\b(" + "|".join(re.escape(m) for m in _ALL_PRED_ONSETS) + r")\b\s*(.*)$",
    re.IGNORECASE,
)
_ADV_PREFIX_RE = re.compile(
    r"^(" + "|".join(re.escape(m) for m in sorted(PREDICATE_ADVERB_MARKERS, key=len, reverse=True)) + r")\b\s*(.*)$",
    re.IGNORECASE,
)


# 3. Cụm Danh từ Chỉ định Đồng tham chiếu Tiếng Việt (Vietnamese Demonstrative Anaphora NPs)
#    Cơ sở lý thuyết: Centering Theory (Grosz, Joshi, & Weinstein, Computational Linguistics 1995)
#    & Ngữ pháp Chức năng Tiếng Việt (Cao Xuân Hạo, 1991; Diệp Quang Ban, 2005)
DEMONSTRATIVE_ANAPHOR_NPS = [
    "cơ quan này", "bộ này", "đơn vị này", "tổ chức này", "ủy ban này",
    "mặt hàng này", "loại xăng này", "nhiên liệu này", "sản phẩm này",
    "nhóm đối tượng này", "các đối tượng này", "các đối tượng trên", "nhóm đối tượng trên",
    "đối tượng vừa nêu", "nhóm học sinh này", "nhóm lao động này",
    "địa phương này", "tỉnh này", "thành phố này", "khu vực này", "trường này",
    "văn bản này", "nghị định này", "thông tư này", "quy định này", "chính sách này",
]

_DISCOURSE_CONNECTIVE_PREFIX_RE = re.compile(
    r"^((?:theo\s+đó|như\s+vậy|cụ\s+thể|đồng\s+thời|bên\s+cạnh\s+đó|ngoài\s+ra|tuy\s+nhiên|ngược\s+lại)\s*,\s*)(.+)$",
    re.IGNORECASE,
)


def parse_vietnamese_sentence_structure(sentence: str) -> Dict[str, str]:
    """
    Phân tách tường minh cấu trúc ngữ pháp câu tiếng Việt thành 4 thành phần:
      1. adjunct (Trạng ngữ: thời gian, căn cứ pháp lý, địa điểm đầu câu trước dấu phẩy)
      2. subject (Chủ ngữ / Đề ngữ: Cụm danh từ trung tâm đứng trước biên giới vị ngữ)
      3. pre_verbal_adverb (Phó từ / Trạng từ thời-thể-tình thái mở đầu vị ngữ: 'đã', 'mới chỉ', 'chính thức'...)
      4. predicate (Vị ngữ / Thuyết ngữ: Cụm động từ chính + bổ ngữ/tân ngữ)
    """
    s = (sentence or "").strip()
    adjunct = ""
    core_clause = s

    # Bước 0: Bóc tách liên từ chuyển đoạn mở đầu ('Theo đó,', 'Cụ thể,'...) nếu có
    m_disc = _DISCOURSE_CONNECTIVE_PREFIX_RE.match(s)
    if m_disc:
        adjunct = m_disc.group(1).rstrip(", ").strip()
        core_clause = m_disc.group(2).strip()

    # Bước 1: Bóc tách Trạng ngữ mở đầu câu (ngăn cách với cụm Chủ - Vị bởi dấu phẩy)
    m_adj = ADJUNCT_PREFIX_RE.match(core_clause)
    if m_adj:
        adj_part = m_adj.group(1).strip()
        adjunct = f"{adjunct}, {adj_part}" if adjunct else adj_part
        core_clause = m_adj.group(2).strip()

    # Bước 2: Xác định biên giới Chủ ngữ (NP) và Vị ngữ (VP) qua Predicate-Onset Marker đầu tiên
    subject = ""
    pre_verbal_adverb = ""
    predicate = core_clause

    m_pred = _PRED_ONSET_RE.match(core_clause)
    if m_pred:
        subject = re.sub(r"\s+\bthì$", "", m_pred.group(1).strip(), flags=re.IGNORECASE).strip()
        onset_word = m_pred.group(2).strip()
        rest_vp = m_pred.group(3).strip()
        full_vp = f"{onset_word} {rest_vp}".strip()

        # Bước 3: Kiểm tra xem mở đầu Vị ngữ có phải là Phó từ / Trạng từ thời-thể không
        m_adv = _ADV_PREFIX_RE.match(full_vp)
        if m_adv:
            pre_verbal_adverb = m_adv.group(1).strip()
            predicate = full_vp
        else:
            predicate = full_vp

    return {
        "adjunct": adjunct,
        "subject": subject,
        "pre_verbal_adverb": pre_verbal_adverb,
        "predicate": predicate,
    }


def resolve_vietnamese_demonstrative_anaphora(clause: str, anchor_subject: str, anchor_adjunct: str = "") -> Tuple[str, Optional[str]]:
    """
    Giải quyết Đồng tham chiếu Chỉ định Tiếng Việt (Vietnamese Demonstrative Anaphora Resolution —
    Grosz, Joshi, & Weinstein 1995 Centering Theory; Cao Xuân Hạo 1991):
    Thay thế các cụm danh từ chỉ định đại diện chủ ngữ ở câu sau ('cơ quan này', 'mặt hàng này',
    'các đối tượng trên', 'địa phương này'...) bằng Chủ ngữ thật (anchor_subject) của câu đứng trước.
    """
    if not clause or not anchor_subject:
        return clause, None

    c_strip = clause.strip()
    # Bóc liên từ chuyển tiếp đầu câu ('Theo đó,', 'Cụ thể,'...) nếu có
    disc_prefix = ""
    rest = c_strip
    m_disc = _DISCOURSE_CONNECTIVE_PREFIX_RE.match(c_strip)
    if m_disc:
        disc_prefix = m_disc.group(1)
        rest = m_disc.group(2).strip()

    rest_low = rest.lower()
    for anaphor in sorted(DEMONSTRATIVE_ANAPHOR_NPS, key=len, reverse=True):
        if rest_low.startswith(anaphor + " "):
            tail = rest[len(anaphor):].strip()
            prefix_str = f"{anchor_adjunct}, " if (anchor_adjunct and not disc_prefix) else disc_prefix
            resolved = f"{prefix_str}{anchor_subject} {tail}".strip()
            return resolved, anaphor

    return clause, None


def split_into_atomic_propositions(text: str) -> List[str]:
    """
    CẤP ĐỘ 1: Phân rã câu phức / đoạn văn tiếng Việt thành các mệnh đề nguyên tử (Atomic Propositions).
    Sử dụng bộ phân tích cú pháp `parse_vietnamese_sentence_structure` để:
      (1) Tự động khôi phục Trạng ngữ + Chủ ngữ chung khi mệnh đề sau bị tỉnh lược chủ ngữ (Zero Anaphora).
      (2) Giải quyết đồng tham chiếu chỉ định ('cơ quan này', 'mặt hàng này', 'các đối tượng trên' -> Chủ ngữ thật).
    """
    if not text or not text.strip():
        return []
    clean = text.strip()
    # Tách theo ';', dấu chấm câu (không tách dấu chấm hàng nghìn (?<!\d)\.(?!\d)),
    # hoặc các liên từ nối mệnh đề ', đồng thời', ', bên cạnh đó', ', ngoài ra', ', nhưng', ', tuy nhiên', ', theo đó'
    raw_parts = re.split(
        r"\s*;\s*|\.(?!\d)\s+|\s*,\s*(?:đồng\s+thời|bên\s+cạnh\s+đó|ngoài\s+ra|nhưng|tuy\s+nhiên|mặt\s+khác|theo\s+đó)\s+",
        clean,
        flags=re.IGNORECASE,
    )
    parts = [p.strip() for p in raw_parts if p and p.strip()]
    if len(parts) <= 1:
        return [clean]

    # Phân tích cấu trúc Trạng ngữ - Chủ ngữ - Vị ngữ của mệnh đề đầu tiên
    first_parsed = parse_vietnamese_sentence_structure(parts[0])
    anchor_subject = first_parsed["subject"]
    anchor_adjunct = first_parsed["adjunct"]
    shared_prefix = ""
    if anchor_adjunct and anchor_subject:
        shared_prefix = f"{anchor_adjunct}, {anchor_subject}"
    elif anchor_subject:
        shared_prefix = anchor_subject

    atomic_props: List[str] = [parts[0]]
    for p in parts[1:]:
        p_low = p.lower()
        # 1. Kiểm tra đồng tham chiếu chỉ định ('cơ quan này', 'mặt hàng này', 'các đối tượng trên'...)
        resolved_clause, matched_anaphor = resolve_vietnamese_demonstrative_anaphora(
            p, anchor_subject=anchor_subject, anchor_adjunct=anchor_adjunct
        )
        if matched_anaphor is not None:
            atomic_props.append(resolved_clause)
            continue

        # 2. Nếu mệnh đề tiếp theo bắt đầu trực tiếp bằng Vị ngữ (bị tỉnh lược Chủ ngữ - Zero Anaphora)
        if shared_prefix and any(p_low.startswith(m + " ") for m in _ALL_PRED_ONSETS):
            atomic_props.append(f"{shared_prefix} {p}")
        else:
            atomic_props.append(p)
            # Cập nhật anchor_subject mới nếu mệnh đề này có chủ ngữ tường minh mới
            cur_parsed = parse_vietnamese_sentence_structure(p)
            if cur_parsed["subject"] and cur_parsed["subject"].lower() not in DEMONSTRATIVE_ANAPHOR_NPS:
                anchor_subject = cur_parsed["subject"]
    return atomic_props


# ==============================================================================
# NÂNG CẤP ĐỢT 8: CHUẨN HÓA ĐƠN VỊ TƯƠNG ĐƯƠNG & GIẢI TÍCH PHỦ ĐỊNH KÉP TIẾNG VIỆT
# Cơ sở lý thuyết:
#   1. Dimensional & Canonical Quantity Normalization: Vlachos & Riedel (EMNLP 2015);
#      Strong & Vlachos (EMNLP 2025 — TSVer).
#   2. Double Negation (Litotes) & Deontic Modal Scope Calculus: Horn (1989, "A Natural
#      History of Negation"); Von Wright (1951: ¬□P ≠ □¬P).
# ==============================================================================

VN_DOUBLE_NEGATION_AFFIRMATIVE_PATTERNS: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"\bkhông\s+phải\s+(?:là\s+)?không\s+được\s+(miễn|giảm|cấp|hưởng|hỗ\s+trợ|phép|đi\s+làm)\b", re.IGNORECASE),
        r"được \1",
        "NEG_NEG_TO_BENEFACTIVE: 'không phải là không được X' ≡ 'được X' (Phủ định kép = Khẳng định quyền lợi [+])",
    ),
    (
        re.compile(r"\bkhông\s+(?:nằm\s+ngoài\s+diện|loại\s+trừ\s+việc)\s+được\s+(miễn|giảm|cấp|hưởng|hỗ\s+trợ|phép)\b", re.IGNORECASE),
        r"được \1",
        "LITOTES_TO_BENEFACTIVE: 'không nằm ngoài diện được X' ≡ 'được X' (Khẳng định quyền lợi [+])",
    ),
    (
        re.compile(r"\bkhông\s+(?:nằm\s+ngoài\s+diện|thoát\s+khỏi\s+diện)\s+(phải\s+đóng|bị\s+phạt|bị\s+thu|bị\s+tước)\b", re.IGNORECASE),
        r"\1",
        "LITOTES_TO_OBLIGATION: 'không nằm ngoài diện phải/bị X' ≡ 'phải/bị X' (Khẳng định nghĩa vụ/chế tài [-])",
    ),
    (
        re.compile(r"\bkhông\s+thể\s+không\s+(xử\s+phạt|áp\s+dụng|thực\s+hiện|thu\s+hồi|tước|đóng)\b", re.IGNORECASE),
        r"bắt buộc phải \1",
        "DUAL_MODAL_TO_OBLIGATORY: 'không thể không X' (¬◇¬P) ≡ 'bắt buộc phải X' (□P)",
    ),
]


def resolve_vietnamese_double_negation(text: str) -> Dict:
    """
    Giải tích Phủ định Kép & Tầm tác động Tình thái Tiếng Việt (Horn 1989; Von Wright 1951):
      - Rút gọn cấu trúc phủ định kép ¬(¬P) -> +P ('không phải là không được miễn' -> 'được miễn').
      - Rút gọn phủ định của khả năng ¬◇¬P -> □P ('không thể không xử phạt' -> 'bắt buộc phải xử phạt').
      - Nhận diện chính xác tầm tác động phủ định tình thái:
          + ¬□P ('không bắt buộc', 'chưa bắt buộc', 'không nhất thiết phải') -> OPTIONAL (Tự nguyện)
          + □¬P ('bắt buộc không được', 'nghiêm cấm', 'tuyệt đối không được') -> PROHIBITED (Cấm đoán)
    """
    if not text:
        return {
            "normalized_text": "",
            "has_double_negation": False,
            "transformations": [],
            "modal_negation_scope": None,
        }
    norm = text
    transformations: List[str] = []
    for pat, repl, desc in VN_DOUBLE_NEGATION_AFFIRMATIVE_PATTERNS:
        if pat.search(norm):
            norm = pat.sub(repl, norm)
            transformations.append(desc)

    low = norm.lower()
    modal_scope = None
    if re.search(r"\b(?:không|chưa)\s+(?:bắt\s+buộc|nhất\s+thiết\s+phải)\b", low):
        modal_scope = "NEG_OBLIGATORY_OPTIONAL"  # ¬□P (Không bắt buộc = Tự nguyện)
    elif re.search(r"\b(?:bắt\s+buộc\s+không\s+được|nghiêm\s+cấm|tuyệt\s+đối\s+không\s+được|cấm\s+tuyệt\s+đối)\b", low):
        modal_scope = "OBLIGATORY_NEG_PROHIBITED"  # □¬P (Bắt buộc không được = Cấm)

    return {
        "normalized_text": norm,
        "has_double_negation": len(transformations) > 0,
        "transformations": transformations,
        "modal_negation_scope": modal_scope,
    }


def extract_canonical_quantities(text: str) -> Dict[str, List[float]]:
    """
    Trích xuất và quy đổi mọi đại lượng Tiền tệ (VND) và Thời hạn (Tháng) về Đơn vị Gốc Chuẩn
    (Canonical Base Units: 'canonical_vnd' tính bằng đồng; 'canonical_months' tính bằng tháng):
      - '0,8 triệu đồng' == '800 nghìn đồng' == '800 ngàn đồng' == '800.000 đồng' -> 800_000.0 VND
      - '1,5 tỷ đồng' == '1.500 triệu đồng' -> 1_500_000_000.0 VND
      - '1 năm' == '12 tháng', '2 năm' == '24 tháng', 'nửa năm' == '6 tháng', '30 ngày' == '1.0 tháng'
    """
    t = (text or "").lower().replace("–", "-").replace("—", "-")
    vnd_list = _extract_vnd_values(t)

    # Bổ sung bắt 'tỷ đồng / tỷ' trong _extract_vnd_values nếu có
    for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s*tỷ(?:\s*đồng|\s*đ)?\b", t):
        raw_n = m.group(1)
        v = float(raw_n.replace(".", "")) if ("." in raw_n and len(raw_n.split(".")[-1]) == 3) else float(raw_n.replace(",", "."))
        if v < 10_000:
            vnd_list.append(v * 1_000_000_000.0)

    months_list: List[float] = []
    if "nửa năm" in t:
        months_list.append(6.0)
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(năm|tháng|ngày)\b", t):
        # Tránh bắt nhầm 'năm 2024', 'năm 2025', 'năm 2026', 'ngày 15/10'
        prefix = t[max(0, m.start() - 12):m.start()]
        after = t[m.end():min(len(t), m.end() + 6)]
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        if unit == "năm" and (val >= 1900 or "sinh" in prefix):
            continue
        if unit == "ngày" and (after.strip().startswith("/") or after.strip().startswith("-")):
            continue
        if unit == "năm":
            months_list.append(val * 12.0)
        elif unit == "tháng":
            months_list.append(val)
        elif unit == "ngày" and val in (15.0, 30.0, 60.0, 90.0, 180.0, 365.0):
            months_list.append(round(val / 30.0, 2))

    return {
        "canonical_vnd": sorted(set(round(x, 1) for x in vnd_list)),
        "canonical_months": sorted(set(round(x, 2) for x in months_list)),
    }


def check_canonical_unit_equivalence(evidence_text: str, claim: str) -> Dict:
    """
    Kiểm tra Tương đương Đơn vị Chuẩn & Bội số Từ vựng Tiếng Việt (Vlachos & Riedel, EMNLP 2015):
      1. Nhận diện tương đương hợp lệ khác đơn vị ('800.000 đồng' == '0,8 triệu đồng' == '800 nghìn đồng';
         '12 tháng' == '1 năm').
      2. Bắt lỗi sai lệch Bội số Từ vựng ('tăng gấp đôi / gấp 2 lần', 'tăng gấp ba', 'giảm một nửa')
         khi cả câu gốc và câu phát biểu có nêu mức cũ -> mức mới.
    """
    ev_q = extract_canonical_quantities(evidence_text)
    cl_q = extract_canonical_quantities(claim)
    cl_l = (claim or "").lower()

    # Kiểm tra lỗi bội số từ vựng ('tăng gấp đôi', 'gấp 3 lần', 'giảm một nửa')
    multiplier_mismatch = False
    multiplier_reason = None
    if len(ev_q["canonical_vnd"]) >= 2:
        old_v, new_v = ev_q["canonical_vnd"][0], ev_q["canonical_vnd"][-1]
        if old_v > 0:
            actual_ratio = new_v / old_v
            if ("gấp đôi" in cl_l or "gấp 2 lần" in cl_l) and abs(actual_ratio - 2.0) > 0.25 and abs((old_v / new_v) - 2.0) > 0.25:
                multiplier_mismatch = True
                multiplier_reason = (
                    f"Phát biểu nêu 'gấp đôi' (×2.0), nhưng tỷ lệ thực tế giữa {int(old_v):,} đ và {int(new_v):,} đ là ×{actual_ratio:.2f}."
                )
            elif ("gấp ba" in cl_l or "gấp 3 lần" in cl_l) and abs(actual_ratio - 3.0) > 0.35:
                multiplier_mismatch = True
                multiplier_reason = (
                    f"Phát biểu nêu 'gấp ba' (×3.0), nhưng tỷ lệ thực tế giữa {int(old_v):,} đ và {int(new_v):,} đ là ×{actual_ratio:.2f}."
                )

    vnd_equivalent = False
    if ev_q["canonical_vnd"] and cl_q["canonical_vnd"]:
        vnd_equivalent = all(
            any(abs(cv - ev) <= 0.02 * max(ev, 1.0) for ev in ev_q["canonical_vnd"])
            for cv in cl_q["canonical_vnd"]
        )

    months_equivalent = False
    if ev_q["canonical_months"] and cl_q["canonical_months"]:
        months_equivalent = all(
            any(abs(cm - em) <= 0.05 * max(em, 1.0) for em in ev_q["canonical_months"])
            for cm in cl_q["canonical_months"]
        )

    return {
        "evidence_canonical": ev_q,
        "claim_canonical": cl_q,
        "vnd_equivalent": vnd_equivalent,
        "months_equivalent": months_equivalent,
        "is_multiplier_mismatch": multiplier_mismatch,
        "multiplier_reason": multiplier_reason,
    }


def classify_vn_subdomain(proposition: str) -> Dict:
    """
    CẤP ĐỘ 2 & 3: Phân loại mệnh đề vào Tiểu miền đặc thù Việt Nam & gắn kết nguồn Đảng/Chính phủ.
    """
    p_low = (proposition or "").lower()
    best_key = "VN_News.Party_State_Resolution"
    best_hits = 0

    for sub_key, meta in VN_SUBDOMAIN_TAXONOMY.items():
        hits = sum(1 for kw in meta["keywords"] if kw in p_low)
        if hits > best_hits:
            best_hits = hits
            best_key = sub_key

    chosen = VN_SUBDOMAIN_TAXONOMY[best_key]
    return {
        "subdomain_id": best_key,
        "macro_domain": chosen["macro_domain"],
        "subdomain_name_vn": chosen["name_vn"],
        "legal_basis": chosen["legal_basis"],
        "official_party_state_sources": chosen["official_party_state_sources"],
        "keyword_hits": best_hits,
    }


def _parse_vn_raw_number(raw_n: str) -> float:
    s = raw_n.strip()
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s and len(s.split(".")[-1]) == 3:
        s = s.replace(".", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _extract_vnd_values(text: str) -> List[float]:
    """Trích xuất danh sách các giá trị tiền tệ VND trong câu."""
    t = text.lower().replace("–", "-").replace("—", "-")
    vals: List[float] = []
    # Khoảng từ X đến Y triệu/nghìn/đồng
    for m in re.finditer(
        r"(\d+(?:[.,]\d+)*)\s*(triệu|tr|nghìn|ngàn|đồng|đ)?\s*(?:đến|-)\s*(\d+(?:[.,]\d+)*)\s*(triệu|tr|nghìn|ngàn|đồng|đ)",
        t,
    ):
        u2 = m.group(4)
        u1 = m.group(2) or u2
        for raw_n, u in ((m.group(1), u1), (m.group(3), u2)):
            v = _parse_vn_raw_number(raw_n)
            if u in ("triệu", "tr") and v < 1000:
                v *= 1_000_000
            elif u in ("nghìn", "ngàn") and v < 1000:
                v *= 1_000
            vals.append(v)
    if not vals:
        for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s*(triệu|tr|nghìn|ngàn|đồng|đ)\b", t):
            raw_n, u = m.group(1), m.group(2)
            v = _parse_vn_raw_number(raw_n)
            if u in ("triệu", "tr") and v < 1000:
                v *= 1_000_000
            elif u in ("nghìn", "ngàn") and v < 1000:
                v *= 1_000
            vals.append(v)
    return vals


_LOCAL_NEGATION_BEFORE_TERM_RE = re.compile(
    r"(?:không|chưa|chẳng|bác\s+bỏ|phủ\s+nhận)(?:\s+[\wÀ-ỹ]+){0,5}\s*$",
    re.IGNORECASE,
)


def _has_affirmed_term(text_low: str, term: str) -> bool:
    """Kiểm tra cụm từ `term` có xuất hiện ở dạng KHẲNG ĐỊNH (không bị phủ định cục bộ bởi
    'không / chưa / bác bỏ / không áp dụng hình thức...' ngay phía trước trong cùng mệnh đề)."""
    start = 0
    while True:
        idx = text_low.find(term, start)
        if idx == -1:
            return False
        prefix = text_low[max(0, idx - 45):idx]
        # Chỉ xét phần sau dấu phẩy/chấm phẩy/chấm gần nhất
        last_punct = max(prefix.rfind(","), prefix.rfind(";"), prefix.rfind("."))
        if last_punct != -1:
            prefix = prefix[last_punct + 1:]
        if not _LOCAL_NEGATION_BEFORE_TERM_RE.search(prefix):
            return True
        start = idx + len(term)


def verify_vietnamese_micro_slots(evidence_text: str, proposition: str) -> Dict:
    """
    CẤP ĐỘ 4: Phân rã & Kiểm chứng 10 Khe Ngữ nghĩa - Từ vựng & Logic Đặc thù Tiếng Việt (10 Micro-Slots).
    Chỉ đích danh chính xác khe nào (Slot) bị ảo giác và cụm từ tiếng Việt nào gây ra lỗi.
    """
    # Rút gọn cấu trúc phủ định kép (Litotes: ¬¬P -> +P; ¬◇¬P -> □P) trước khi đối sánh
    ev_dn = resolve_vietnamese_double_negation(evidence_text or "")
    pr_dn = resolve_vietnamese_double_negation(proposition or "")
    ev_l = ev_dn["normalized_text"].lower()
    pr_l = pr_dn["normalized_text"].lower()

    slots_status: Dict[str, Dict] = {
        "SLOT_1_HAN_VIET_TERMINOLOGY": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_2_MODAL_ASPECT_PARTICLE": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_3_IDIOMATIC_NUM_BOUND": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_4_ENTITY_SUBJECT_BINDING": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_5_EXCEPTION_CLAUSE": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_6_WORD_ORDER_COMMUTATIVITY": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_7_CONFUSABLE_VN_COMPOUND": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_8_PRAGMATIC_VOICE_DUOC_BI": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_9_BOOLEAN_CONJUNCT_VS_REPLACE": {"status": "PASS", "hallucinated_span": None, "reason": None},
        "SLOT_10_CORRELATIVE_IMPLICATION_DIRECTION": {"status": "PASS", "hallucinated_span": None, "reason": None},
    }

    # --- Kiểm tra Khe 1: Cặp tối thiểu Hán-Việt Pháp lý & Học thuật ---
    for code, group_a, group_b, explanation in VN_SINO_MINIMAL_PAIRS:
        ev_has_a = [w for w in group_a if _has_affirmed_term(ev_l, w)]
        ev_has_b = [w for w in group_b if _has_affirmed_term(ev_l, w)]
        pr_has_b = [w for w in group_b if _has_affirmed_term(pr_l, w)]
        pr_has_a = [w for w in group_a if _has_affirmed_term(pr_l, w)]

        if ev_has_a and not ev_has_b and pr_has_b and not pr_has_a:
            slots_status["SLOT_1_HAN_VIET_TERMINOLOGY"] = {
                "status": "HALLUCINATED",
                "rule_code": code,
                "evidence_term": ev_has_a[0],
                "hallucinated_span": pr_has_b[0],
                "reason": explanation,
            }
            break
        if ev_has_b and not ev_has_a and pr_has_a and not pr_has_b:
            slots_status["SLOT_1_HAN_VIET_TERMINOLOGY"] = {
                "status": "HALLUCINATED",
                "rule_code": code,
                "evidence_term": ev_has_b[0],
                "hallucinated_span": pr_has_a[0],
                "reason": explanation,
            }
            break

    # --- Kiểm tra Khe 2: Hư từ / Phó từ Tiền giả định, Thời thể & Tầm phủ định Tình thái Tiếng Việt ---
    ev_restrict = [p for p in VN_RESTRICTIVE_PARTICLES if p in ev_l]
    ev_abs = [p for p in VN_ABSOLUTE_ENACTED_PARTICLES if p in ev_l]
    pr_abs = [p for p in VN_ABSOLUTE_ENACTED_PARTICLES if p in pr_l]
    pr_restrict = [p for p in VN_RESTRICTIVE_PARTICLES if p in pr_l]
    if ev_restrict and not ev_abs and pr_abs and not pr_restrict:
        slots_status["SLOT_2_MODAL_ASPECT_PARTICLE"] = {
            "status": "HALLUCINATED",
            "evidence_particle": ev_restrict[0],
            "hallucinated_span": pr_abs[0],
            "reason": (
                f"Phó từ tình thái/thời thể tiếng Việt trong nguồn gốc là '{ev_restrict[0]}' "
                f"(cục bộ/dự thảo/tự nguyện), nhưng bị biến đổi thành '{pr_abs[0]}' (phổ quát/bắt buộc)."
            ),
        }
    elif ev_dn["modal_negation_scope"] == "NEG_OBLIGATORY_OPTIONAL" and pr_dn["modal_negation_scope"] == "OBLIGATORY_NEG_PROHIBITED":
        slots_status["SLOT_2_MODAL_ASPECT_PARTICLE"] = {
            "status": "HALLUCINATED",
            "rule_code": "MODAL_NEGATION_SCOPE_INVERSION",
            "evidence_particle": "không bắt buộc (¬□P — tự nguyện)",
            "hallucinated_span": "bắt buộc không được / nghiêm cấm (□¬P — cấm đoán)",
            "reason": (
                "Lỗi đảo tầm tác động phủ định tình thái tiếng Việt (¬□P ≠ □¬P): "
                "Nguồn gốc là 'không bắt buộc' (được tự chọn), không phải 'bắt buộc không được / nghiêm cấm'."
            ),
        }

    # --- Kiểm tra Khe 3: Quán ngữ Biên độ Số học & Bội số Từ vựng Tiếng Việt ('kịch khung', 'mức tối thiểu', 'gấp đôi') ---
    ev_vals = _extract_vnd_values(ev_l)
    pr_vals = _extract_vnd_values(pr_l)
    if len(ev_vals) >= 2 and len(pr_vals) == 1:
        ev_min, ev_max = min(ev_vals), max(ev_vals)
        p_val = pr_vals[0]
        has_max_idiom = [w for w in VN_MAX_BOUND_IDIOMS if w in pr_l]
        has_min_idiom = [w for w in VN_MIN_BOUND_IDIOMS if w in pr_l]
        if has_max_idiom and abs(p_val - ev_max) > 0.02 * ev_max:
            slots_status["SLOT_3_IDIOMATIC_NUM_BOUND"] = {
                "status": "HALLUCINATED",
                "hallucinated_span": f"{has_max_idiom[0]} ({int(p_val):,} đồng)",
                "reason": (
                    f"Quán ngữ '{has_max_idiom[0]}' chỉ cận trên (max) của khung phạt ({int(ev_max):,} đồng), "
                    f"nhưng câu phát biểu lại gắn với số {int(p_val):,} đồng."
                ),
            }
        elif has_min_idiom and abs(p_val - ev_min) > 0.02 * ev_min:
            slots_status["SLOT_3_IDIOMATIC_NUM_BOUND"] = {
                "status": "HALLUCINATED",
                "hallucinated_span": f"{has_min_idiom[0]} ({int(p_val):,} đồng)",
                "reason": (
                    f"Quán ngữ '{has_min_idiom[0]}' chỉ cận dưới (min) của khung phạt ({int(ev_min):,} đồng), "
                    f"nhưng câu phát biểu lại gắn với số {int(p_val):,} đồng."
                ),
            }
    if slots_status["SLOT_3_IDIOMATIC_NUM_BOUND"]["status"] == "PASS":
        unit_eq = check_canonical_unit_equivalence(evidence_text, proposition)
        if unit_eq["is_multiplier_mismatch"]:
            slots_status["SLOT_3_IDIOMATIC_NUM_BOUND"] = {
                "status": "HALLUCINATED",
                "hallucinated_span": "gấp đôi / gấp ba",
                "reason": unit_eq["multiplier_reason"],
            }

    # --- Kiểm tra Khe 4: Tráo đổi Thực thể - Số liệu Cục bộ (5W1H Entity Binding) ---
    from nlp_engine.news_contrast import check_local_entity_number_binding
    from nlp_engine.legal_contrast import check_violation_bracket_mismatch
    if check_local_entity_number_binding(evidence_text, proposition) is True or check_violation_bracket_mismatch(evidence_text, proposition) is True:
        slots_status["SLOT_4_ENTITY_SUBJECT_BINDING"] = {
            "status": "HALLUCINATED",
            "hallucinated_span": proposition,
            "reason": "Đánh tráo số liệu/mức phạt giữa các thực thể hoặc các bậc vi phạm trong cùng văn bản.",
        }

    # --- Kiểm tra Khe 5: Xóa bỏ Mệnh đề Ngoại lệ & Điều kiện Ràng buộc Phạm vi ('trừ trường hợp', 'ngoại trừ', 'chỉ áp dụng với') ---
    from nlp_engine.news_contrast import check_exception_clause_erasure, check_scope_condition_omission
    ex_res = check_exception_clause_erasure(evidence_text, proposition)
    if ex_res and ex_res.get("is_exception_erasure"):
        slots_status["SLOT_5_EXCEPTION_CLAUSE"] = {
            "status": "HALLUCINATED",
            "hallucinated_span": "không ngoại lệ / tất cả",
            "reason": f"Đã cắt bỏ mệnh đề ngoại lệ bắt buộc trong văn bản gốc: '{ex_res['erased_exceptions'][0]}'.",
        }
    else:
        om_res = check_scope_condition_omission(evidence_text, proposition)
        if om_res and om_res.get("is_omission"):
            cdsi_val = om_res.get("cdsi", {}).get("cdsi_score", 0.0)
            omitted_str = ", ".join(om_res.get("omitted_conditions", [])[:2])
            slots_status["SLOT_5_EXCEPTION_CLAUSE"] = {
                "status": "HALLUCINATED",
                "hallucinated_span": proposition,
                "cdsi_score": cdsi_val,
                "reason": (
                    f"Đã cắt bỏ điều kiện ràng buộc phạm vi bắt buộc trong văn bản gốc "
                    f"('{omitted_str}', chỉ số CDSI = {cdsi_val}/100)."
                ),
            }

    # --- Kiểm tra Khe 6: Trật tự từ tuyến tính phi giao hoán ('F(a) trừ F(b)') ---
    if ("f(a) - f(b)" in pr_l or "f(a) trừ f(b)" in pr_l) and ("f(b) - f(a)" in ev_l or "f(b) trừ f(a)" in ev_l):
        actual_wrong = "F(a) - F(b)" if "f(a) - f(b)" in pr_l else "F(a) trừ F(b)"
        actual_corr = "F(b) - F(a)" if "f(b) - f(a)" in ev_l else "F(b) trừ F(a)"
        slots_status["SLOT_6_WORD_ORDER_COMMUTATIVITY"] = {
            "status": "HALLUCINATED",
            "evidence_term": actual_corr,
            "hallucinated_span": actual_wrong,
            "reason": "Đảo ngược trật tự từ trong phép trừ phi giao hoán tiếng Việt (đúng là 'F(b) - F(a)').",
        }

    # --- Kiểm tra Khe 7: Cặp Từ ghép Chuyên ngành Việt Nam Dễ Đánh Tráo ('điểm sàn' vs 'điểm chuẩn', 'lương cơ sở' vs 'lương tối thiểu vùng') ---
    for code, group_a, group_b, explanation in VN_CONFUSABLE_DOMAIN_COMPOUNDS:
        ev_a = [w for w in group_a if _has_affirmed_term(ev_l, w)]
        ev_b = [w for w in group_b if _has_affirmed_term(ev_l, w)]
        pr_a = [w for w in group_a if _has_affirmed_term(pr_l, w)]
        pr_b = [w for w in group_b if _has_affirmed_term(pr_l, w)]
        if ev_a and not ev_b and pr_b and not pr_a:
            slots_status["SLOT_7_CONFUSABLE_VN_COMPOUND"] = {
                "status": "HALLUCINATED",
                "rule_code": code,
                "evidence_term": ev_a[0],
                "hallucinated_span": pr_b[0],
                "reason": explanation,
            }
            break
        if ev_b and not ev_a and pr_a and not pr_b:
            slots_status["SLOT_7_CONFUSABLE_VN_COMPOUND"] = {
                "status": "HALLUCINATED",
                "rule_code": code,
                "evidence_term": ev_b[0],
                "hallucinated_span": pr_a[0],
                "reason": explanation,
            }
            break

    # --- Kiểm tra Khe 8: Đảo Cực tính Dụng học của Trợ từ Bị động Tiếng Việt ('được' [+] vs 'bị / phải / không được' [-]) ---
    ev_clean_ben = re.sub(r"\b(?:không|chưa|chẳng)\s+được\b", " ", ev_l)
    pr_clean_ben = re.sub(r"\b(?:không|chưa|chẳng)\s+được\b", " ", pr_l)
    ev_ben = [w for w in VN_BENEFACTIVE_MARKERS if w in ev_clean_ben]
    ev_adv = [w for w in VN_ADVERSATIVE_OBLIGATION_MARKERS if w in ev_l]
    pr_ben = [w for w in VN_BENEFACTIVE_MARKERS if w in pr_clean_ben]
    pr_adv = [w for w in VN_ADVERSATIVE_OBLIGATION_MARKERS if w in pr_l]
    if ev_ben and not ev_adv and pr_adv and not pr_ben:
        slots_status["SLOT_8_PRAGMATIC_VOICE_DUOC_BI"] = {
            "status": "HALLUCINATED",
            "evidence_voice": ev_ben[0],
            "hallucinated_span": pr_adv[0],
            "reason": (
                f"Đảo ngược cực tính dụng học của trợ từ tiếng Việt: nguồn gốc mang nghĩa thụ hưởng tích cực "
                f"('{ev_ben[0]}'), nhưng phát biểu biến thành chế tài/nghĩa vụ bất lợi ('{pr_adv[0]}')."
            ),
        }
    elif ev_adv and not ev_ben and pr_ben and not pr_adv:
        slots_status["SLOT_8_PRAGMATIC_VOICE_DUOC_BI"] = {
            "status": "HALLUCINATED",
            "evidence_voice": ev_adv[0],
            "hallucinated_span": pr_ben[0],
            "reason": (
                f"Đảo ngược cực tính dụng học của trợ từ tiếng Việt: nguồn gốc là chế tài bất lợi "
                f"('{ev_adv[0]}'), nhưng phát biểu biến thành quyền lợi tích cực ('{pr_ben[0]}')."
            ),
        }

    # --- Kiểm tra Khe 9: Đánh tráo Liên từ Logic Hội (VÀ / ĐỒNG THỜI) thành Thay thế (THAY VÌ / MIỄN) ---
    ev_conj = [w for w in VN_CONJUNCTIVE_MARKERS if w in ev_l] or (["và bị trừ"] if "và bị trừ" in ev_l else [])
    pr_alt = [w for w in VN_ALTERNATIVE_MARKERS if w in pr_l]
    if ev_conj and pr_alt:
        slots_status["SLOT_9_BOOLEAN_CONJUNCT_VS_REPLACE"] = {
            "status": "HALLUCINATED",
            "evidence_connective": ev_conj[0],
            "hallucinated_span": pr_alt[0],
            "reason": (
                f"Lỗi logic liên từ tiếng Việt: văn bản gốc áp dụng đồng thời cả hai chế tài/điều kiện "
                f"('{ev_conj[0]}' — phép Hội ∧), không phải thay thế ('{pr_alt[0]}')."
            ),
        }

    # --- Kiểm tra Khe 10: Đảo chiều Cặp từ Hô ứng Điều kiện Cần -> Điều kiện Đủ (P => Q thành Q => P) ---
    # Ví dụ Toán học: "Nếu hàm số đạt cực trị tại x0 thì f'(x0) = 0" (Điều kiện cần)
    # bị đảo thành "Nếu f'(x0) = 0 thì hàm số chắc chắn đạt cực trị tại x0" (Ngộ nhận điều kiện đủ)
    if ("đạt cực trị" in ev_l and "f'(x0) = 0" in ev_l) and (
        re.search(r"nếu\s+f'\(x0\)\s*=\s*0\s+thì.*?(?:chắc\s+chắn\s+)?đạt\s+cực\s+trị", pr_l)
        or "điều kiện đủ để hàm số đạt cực trị là f'(x0) = 0" in pr_l
    ):
        slots_status["SLOT_10_CORRELATIVE_IMPLICATION_DIRECTION"] = {
            "status": "HALLUCINATED",
            "hallucinated_span": "Nếu f'(x0) = 0 thì đạt cực trị",
            "reason": (
                "Lỗi đảo chiều cặp từ hô ứng kéo theo ('Nếu P thì Q' -> 'Nếu Q thì P'): "
                "f'(x0) = 0 chỉ là điều kiện cần, không phải điều kiện đủ để đạt cực trị (cần f'(x) đổi dấu)."
            ),
        }

    total_slots = len(slots_status)
    failed_slots = [k for k, v in slots_status.items() if v["status"] == "HALLUCINATED"]
    return {
        "is_hallucinated": len(failed_slots) > 0,
        "failed_slots": failed_slots,
        "passed_slots_count": total_slots - len(failed_slots),
        "total_slots": total_slots,
        "slots_detail": slots_status,
    }


def compute_proposition_salience_weight(proposition: str) -> float:
    """
    HƯỚNG 1 — Tính Trọng số Mức độ Quan trọng Thông tin (Information Salience Weight ω(a_j))
    cho từng mệnh đề nguyên tử a_j (kế thừa FActScore — Min et al., EMNLP 2023 & SAFE — Wei et al., NeurIPS 2024):
      ω(a_j) = 1.0 + 0.5 * I_quant(a_j) + 0.5 * I_deontic(a_j) ∈ {1.0, 1.5, 2.0}
      - I_quant = 1 nếu mệnh đề chứa con số định lượng, tiền phạt, phần trăm, ngày tháng hoặc công thức '='.
      - I_deontic = 1 nếu mệnh đề chứa chế tài pháp lý / tình thái bắt buộc / cấm đoán / quyền lợi.
    """
    p_low = (proposition or "").lower()
    has_quant = bool(re.search(r"\d+|=", p_low))
    has_deontic = any(
        kw in p_low
        for kw in [
            "phạt", "tước", "tịch thu", "trừ điểm", "bắt buộc", "nghiêm cấm", "bị cấm",
            "miễn", "giảm", "hiệu lực", "lãi suất", "nghỉ hưu", "đồng biến", "nghịch biến",
            "cực trị", "cực đại", "cực tiểu", "định lý", "công thức",
        ]
    )
    w = 1.0
    if has_quant:
        w += 0.5
    if has_deontic:
        w += 0.5
    return round(w, 2)


def extract_tier1_verbatim_sentences(evidence_text: str, max_sentences: int = 2) -> str:
    """
    Trích xuất nguyên văn 1–2 câu chuẩn xác nhất từ văn bản bằng chứng Tier 1 / Tier 2,
    bảo toàn dấu chấm phân cách hàng nghìn tiếng Việt (vd: 18.000.000, 20.960) và số hiệu văn bản.
    """
    if not evidence_text or not evidence_text.strip():
        return ""
    clean = re.sub(r"\s+", " ", evidence_text.strip())
    sents = [
        s.strip()
        for s in re.split(r"(?<!\d)\.(?!\d)\s+|\n+", clean)
        if s and len(s.strip()) > 10
    ]
    if not sents:
        return clean[:280]
    chosen = sents[:max_sentences]
    out = ". ".join(s.rstrip(".") for s in chosen)
    if not out.endswith("."):
        out += "."
    return out


def _find_case_insensitive_span(text: str, target_sub: str) -> Optional[Tuple[int, int, str]]:
    """Tìm vị trí (start, end, original_substring) của target_sub trong text (không phân biệt hoa thường)."""
    if not text or not target_sub:
        return None
    idx = text.lower().find(target_sub.lower())
    if idx == -1:
        return None
    end = idx + len(target_sub)
    return idx, end, text[idx:end]


def _extract_atomic_span_edits(evidence_text: str, claim_clause: str, source_badge: str = "Nguồn chuẩn Tier 1") -> List[Dict]:
    """
    HƯỚNG 5 — Trích xuất danh sách các phép sửa khoảng văn bản tối thiểu (Minimum-Edit Span Projections)
    giữa câu bằng chứng chuẩn (evidence_text) và mệnh đề phát biểu (claim_clause) theo RARR (ACL 2023) & FAVA (ICLR 2024).
    """
    edits: List[Dict] = []
    seen_wrong_lower = set()

    def _add_edit(wrong_str: Optional[str], correct_str: Optional[str], edit_type: str, reason: str):
        if not wrong_str or not correct_str:
            return
        w_clean = wrong_str.strip()
        c_clean = correct_str.strip()
        if not w_clean or not c_clean or w_clean.lower() == c_clean.lower():
            return
        found = _find_case_insensitive_span(claim_clause, w_clean)
        if not found:
            return
        _, _, orig_sub = found
        if orig_sub.lower() in seen_wrong_lower:
            return
        seen_wrong_lower.add(orig_sub.lower())
        edits.append({
            "wrong_span": orig_sub,
            "correct_span": c_clean,
            "edit_type": edit_type,
            "reason": reason,
            "source_badge": source_badge,
        })

    if not evidence_text or not claim_clause:
        return edits

    # Match each asymptote by orientation and axis, only for the same function.
    def function_rhs(text):
        match = re.search(r"\by\s*=\s*([0-9x()+*/^.\s-]+)", re.sub(r"\(SGK[^)]*\)", "", text, flags=re.I), re.I)
        return re.sub(r"\s+", "", match[1]).casefold() if match else None

    if "tiệm cận" in claim_clause.lower() and function_rhs(claim_clause) and (
            function_rhs(claim_clause) == function_rhs(evidence_text)):
        for axis in ("đứng", "ngang"):
            pattern = rf"tiệm cận {axis}\s+(?:là\s+)?([xy]\s*=\s*[-+]?\d+(?:[.,]\d+)?)"
            observed = re.findall(pattern, claim_clause, re.I)
            expected = re.findall(pattern, evidence_text, re.I)
            if len(observed) == len(expected) == 1 and observed[0][0].lower() == expected[0][0].lower():
                if observed[0].replace(" ", "") != expected[0].replace(" ", ""):
                    _add_edit(observed[0], expected[0], "ASYMPTOTE", f"Đối chiếu tiệm cận {axis}")
        if edits:
            return edits

    # For multi-rate claims, preserve rates shared by the two texts. Require
    # one unique unmatched pair, identical units and shared clause context.
    rate = re.compile(r"\d+(?:[.,]\d+)?\s*%(?:/năm)?", re.I)
    given = list(rate.finditer(claim_clause))
    known = list(rate.finditer(evidence_text))
    def rate_key(m):
        return re.sub(r"\s+", "", m.group().lower()).replace(",", ".")
    if len(given) == len(known) and len(given) > 1:
        left = [m for m in given if rate_key(m) not in {rate_key(k) for k in known}]
        right = [m for m in known if rate_key(m) not in {rate_key(k) for k in given}]
        if len(left) == len(right) == 1:
            a, b = left[0], right[0]
            def context(text, pos):
                clause = re.split(r"[;.!?]|,\s+(?:nhưng|trong khi|và)\b", text[:pos].lower())[-1]
                return set(re.findall(r"[^\W\d_]{2,}", clause))
            if (rate_key(a).split("%")[1] == rate_key(b).split("%")[1]
                    and len(context(claim_clause, a.start()) & context(evidence_text, b.start())) >= 4):
                return [dict(wrong_span=a.group(), correct_span=b.group(), edit_type="percentage",
                             reason="Tỷ lệ trong mệnh đề khác với nguồn đối chiếu.", source_badge=source_badge)]

    # 1. Kiểm tra 10 Khe Ngữ pháp - Từ vựng Tiếng Việt (10 Micro-Slots)
    slot_res = verify_vietnamese_micro_slots(evidence_text, claim_clause)
    if slot_res and slot_res.get("is_hallucinated"):
        for slot_name in slot_res.get("failed_slots", []):
            detail = slot_res["slots_detail"].get(slot_name, {})
            w_span = detail.get("hallucinated_span")
            c_span = (
                detail.get("evidence_term")
                or detail.get("evidence_particle")
                or detail.get("evidence_phrase")
                or detail.get("evidence_voice")
                or detail.get("evidence_connective")
            )
            if slot_name == "SLOT_6_WORD_ORDER_COMMUTATIVITY" and not c_span:
                m_ev = re.search(r"([a-zA-Z0-9_()]+)\s*(?:-|trừ)\s*([a-zA-Z0-9_()]+)", evidence_text)
                if m_ev:
                    c_span = m_ev.group(0)
            elif slot_name == "SLOT_5_EXCEPTION_CLAUSE" and not c_span:
                om = detail.get("omitted_exceptions") or []
                if om and w_span:
                    c_span = f"trừ trường hợp {om[0]}"
            elif slot_name == "SLOT_10_CORRELATIVE_IMPLICATION_DIRECTION" and not c_span:
                c_span = "Nếu hàm số đạt cực trị tại x0 thì f'(x0) = 0 (điều kiện cần)"
            _add_edit(w_span, c_span, f"SLOT_REPAIR:{slot_name}", detail.get("reason", "Sửa theo khe ngữ pháp tiếng Việt"))

    # 2. Kiểm tra Khung Hoàn cảnh 5 Chiều (5D Circumstantial Shift)
    ctx_shift = check_circumstantial_context_shift(evidence_text, claim_clause)
    if ctx_shift and ctx_shift.get("is_context_shift"):
        _add_edit(
            ctx_shift.get("claim_marker"),
            ctx_shift.get("evidence_marker"),
            f"CONTEXT_5D:{ctx_shift.get('shift_type')}",
            ctx_shift.get("reason", "Sửa độ lệch hoàn cảnh 5 chiều"),
        )

    # 3. Kiểm tra quy đổi hệ số nhân đơn vị (nghìn <-> triệu <-> tỷ)
    unit_eq = check_canonical_unit_equivalence(evidence_text, claim_clause)
    if unit_eq.get("is_multiplier_mismatch"):
        ev_m = re.search(r"\d+(?:[.,]\d+)*\s*(?:tỷ|triệu|nghìn|ngàn|đồng|tháng|năm)(?:\s*đồng)?", evidence_text, flags=re.I)
        cl_m = re.search(r"\d+(?:[.,]\d+)*\s*(?:tỷ|triệu|nghìn|ngàn|đồng|tháng|năm)(?:\s*đồng)?", claim_clause, flags=re.I)
        if ev_m and cl_m:
            _add_edit(cl_m.group(0), ev_m.group(0), "UNIT_MULTIPLIER_REPAIR", unit_eq.get("reason", "Sửa bậc đơn vị tiền tệ/thời gian"))

    # 4. Kiểm tra chuyên sâu Pháp luật (Mức phạt tiền, Lãi suất, Tuổi nghỉ hưu, Vòng đời văn bản)
    try:
        from nlp_engine.legal_contrast import (
            check_legal_lifecycle_state,
            extract_fines,
            extract_fines_for_subject,
            _extract_subjects,
            _fmt_vnd,
            extract_interest_rates,
            extract_retirement_ages,
        )
        lc = check_legal_lifecycle_state(evidence_text, claim_clause)
        if lc and lc.get("is_mismatch"):
            _add_edit(
                lc.get("claim_marker"),
                lc.get("evidence_marker"),
                "LEGAL_LIFECYCLE_REPAIR",
                f"Văn bản đang ở trạng thái {lc.get('evidence_state')}",
            )

        fines_c = extract_fines(claim_clause)
        fines_e = extract_fines_for_subject(evidence_text, _extract_subjects(claim_clause), claim=claim_clause)
        if fines_c and fines_e:
            c_low, c_high = fines_c[0]
            has_match = any(
                abs(c_low - e_low) <= 0.05 * max(e_low, 1.0) and abs(c_high - e_high) <= 0.05 * max(e_high, 1.0)
                for e_low, e_high in fines_e
            )
            if not has_match:
                e_low, e_high = fines_e[0]
                e_str = f"từ {_fmt_vnd(e_low)} đến {_fmt_vnd(e_high)}" if e_low != e_high else _fmt_vnd(e_low)
                m_fine_cl = re.search(
                    r"(?:từ\s*)?\d+(?:[.,]\d+)*\s*(?:triệu|tr|nghìn|ngàn|đồng|đ)?\s*(?:đến|-)\s*\d+(?:[.,]\d+)*\s*(?:triệu\s*đồng|nghìn\s*đồng|ngàn\s*đồng|triệu|tr|nghìn|ngàn|đồng|đ)"
                    r"|\d+(?:[.,]\d+)*\s*(?:triệu\s*đồng|nghìn\s*đồng|ngàn\s*đồng|triệu|đồng)",
                    claim_clause,
                    flags=re.I,
                )
                if m_fine_cl:
                    _add_edit(
                        m_fine_cl.group(0),
                        e_str,
                        "LEGAL_FINE_BRACKET_REPAIR",
                        f"Đối chiếu khung tiền phạt chuẩn trong văn bản quy phạm pháp luật ({e_str})",
                    )

        rates_c = extract_interest_rates(claim_clause)
        rates_e = extract_interest_rates(evidence_text)
        if rates_c and rates_e and rates_c != rates_e:
            m_rate = re.search(r"\d+(?:[.,]\d+)?\s*%\s*/\s*năm|\d+(?:[.,]\d+)?\s*%", claim_clause, flags=re.I)
            if m_rate:
                e_r = ", ".join(f"{r:g}%/năm" for r in sorted(rates_e))
                _add_edit(m_rate.group(0), e_r, "LEGAL_INTEREST_RATE_REPAIR", "Trần lãi suất chuẩn theo Điều 468 BLDS")

        ages_c = extract_retirement_ages(claim_clause)
        ages_e = extract_retirement_ages(evidence_text)
        if ages_c and ages_e and ages_c["any"] != ages_e["any"]:
            m_age = re.search(r"\d{2}\s*tuổi", claim_clause, flags=re.I)
            if m_age:
                e_a = "62 tuổi (nam) và 60 tuổi (nữ)" if {60, 62}.issubset(ages_e["any"]) else ", ".join(f"{a} tuổi" for a in sorted(ages_e["any"]))
                _add_edit(m_age.group(0), e_a, "LEGAL_RETIREMENT_AGE_REPAIR", "Độ tuổi nghỉ hưu chuẩn theo Điều 169 BLLĐ")
    except Exception:
        pass

    # 5. Kiểm tra chuyên sâu Tin tức (Lượng từ ∃->∀, Tình thái ◇->□, Ngoại lệ, Tráo số 5W1H, Số liệu đơn vị)
    try:
        from nlp_engine.news_contrast import (
            check_quantifier_monotonicity_inflation,
            check_deontic_modality_escalation,
            check_exception_clause_erasure,
            check_scope_condition_omission,
            _extract_unit_numbers,
        )
        q_inf = check_quantifier_monotonicity_inflation(evidence_text, claim_clause)
        if q_inf and q_inf.get("is_inflation"):
            _add_edit(
                q_inf.get("claim_universal_marker"),
                q_inf.get("evidence_existential_marker"),
                "QUANTIFIER_MONOTONICITY_REPAIR",
                "Thu hẹp lượng từ phổ quát (∀) về đúng phạm vi tồn tại/thí điểm (∃) của nguồn",
            )

        d_esc = check_deontic_modality_escalation(evidence_text, claim_clause)
        if d_esc and d_esc.get("is_escalation"):
            _add_edit(
                d_esc.get("claim_mandatory_marker"),
                d_esc.get("evidence_optional_marker"),
                "DEONTIC_MODALITY_REPAIR",
                "Hạ bậc tình thái bắt buộc (□) về đúng mức khuyến khích/tự nguyện (◇) của nguồn",
            )

        ex_era = check_exception_clause_erasure(evidence_text, claim_clause)
        if ex_era and ex_era.get("is_exception_erasure"):
            exc_list = ex_era.get("erased_exceptions") or []
            sweeping_m = ex_era.get("claim_sweeping_marker")
            if exc_list and sweeping_m:
                _add_edit(
                    sweeping_m,
                    f"trừ {exc_list[0]}",
                    "EXCEPTION_RESTORATION_REPAIR",
                    "Khôi phục mệnh đề ngoại lệ bắt buộc bị lược bỏ",
                )

        omission = check_scope_condition_omission(evidence_text, claim_clause)
        if omission and omission.get("is_omission"):
            om_conds = omission.get("omitted_conditions") or []
            if om_conds and not edits:
                for sw_word in ["tất cả", "toàn bộ", "mọi trường hợp", "không được", "bị cấm"]:
                    found_sw = _find_case_insensitive_span(claim_clause, sw_word)
                    if found_sw:
                        _add_edit(
                            found_sw[2],
                            f"{found_sw[2]} ({', '.join(om_conds[:2])})",
                            "CLIFF_SCOPE_CONDITION_REPAIR",
                            "Bổ sung điều kiện phạm vi bắt buộc bị cắt ghép (CLIFF)",
                        )
                        break

        # Kiểm tra lệch số liệu theo đơn vị (đồng/lít, %, USD/ounce...)
        cl_nums = _extract_unit_numbers(claim_clause)
        ev_nums = _extract_unit_numbers(evidence_text, reference_claim=claim_clause)
        if cl_nums and ev_nums:
            for unit_key in set(cl_nums.keys()) & set(ev_nums.keys()):
                c_vals = cl_nums[unit_key]
                e_vals = ev_nums[unit_key]
                if c_vals and e_vals and set(c_vals) != set(e_vals):
                    for cv in c_vals:
                        if all(abs(cv - ev) > 0.01 * max(abs(ev), 1.0) for ev in e_vals):
                            ev_target = e_vals[0]
                            cv_int_dots = f"{int(round(cv)):,}".replace(",", ".")
                            ev_int_dots = f"{int(round(ev_target)):,}".replace(",", ".")
                            if cv_int_dots in claim_clause and cv >= 1000:
                                _add_edit(
                                    cv_int_dots,
                                    ev_int_dots,
                                    "NEWS_NUMERICAL_REPAIR",
                                    f"Đính chính số liệu định lượng ({unit_key}) theo nguồn chính thống",
                                )
                            else:
                                cv_str_comma = str(cv).replace(".", ",")
                                ev_str_comma = f"{ev_target:g}".replace(".", ",")
                                if cv_str_comma in claim_clause:
                                    _add_edit(cv_str_comma, ev_str_comma, "NEWS_NUMERICAL_REPAIR", f"Đính chính số liệu ({unit_key})")
    except Exception:
        pass

    # 6. Kiểm tra chuyên sâu Toán học & SGK THPT (SymPy Equation, KG Triple, Lexicon Antonyms)
    try:
        from nlp_engine.formula_equivalence import claims_formula_contradiction, extract_equation
        from nlp_engine.textbook_kg import claims_kg_contradiction, extract_kg_triple
        from nlp_engine.lexicon_contrast import lexical_contrast, ANTONYM_PAIRS

        if claims_formula_contradiction(evidence_text, claim_clause) is True:
            eq_ev = extract_equation(evidence_text)
            eq_cl = extract_equation(claim_clause)
            if eq_ev and eq_cl:
                cl_rhs = eq_cl[1].strip()
                ev_rhs = eq_ev[1].strip()
                if cl_rhs in claim_clause and cl_rhs != ev_rhs:
                    _add_edit(cl_rhs, ev_rhs, "SYMPY_FORMULA_REPAIR", "Sửa vế phải công thức đại số theo SGK Bộ GD&ĐT")
                else:
                    cl_full = f"{eq_cl[0]} = {eq_cl[1]}"
                    ev_full = f"{eq_ev[0]} = {eq_ev[1]}"
                    _add_edit(cl_full, ev_full, "SYMPY_FORMULA_REPAIR", "Sửa phương trình đại số theo SGK Bộ GD&ĐT")

        if claims_kg_contradiction(evidence_text, claim_clause) is True:
            t_ev = extract_kg_triple(evidence_text)
            t_cl = extract_kg_triple(claim_clause)
            if t_ev and t_cl and t_ev[2] != t_cl[2]:
                _add_edit(t_cl[2], t_ev[2], "TEXTBOOK_KG_REPAIR", f"Sửa thuộc tính khái niệm toán học ({t_cl[0]}) theo SGK")

        if lexical_contrast(evidence_text, claim_clause) is True:
            ev_words = set(re.findall(r"[0-9A-Za-zÀ-ỹà-ỹ_]+", evidence_text.lower()))
            cl_words = re.findall(r"[0-9A-Za-zÀ-ỹà-ỹ_]+", claim_clause.lower())
            for pair in ANTONYM_PAIRS:
                p_list = list(pair)
                if len(p_list) == 2:
                    w1, w2 = p_list[0], p_list[1]
                    if w1 in ev_words and w2 in cl_words and w1 not in cl_words:
                        _add_edit(w2, w1, "TEXTBOOK_LEXICON_REPAIR", f"Sửa từ trái nghĩa sư phạm ('{w2}' -> '{w1}') theo SGK")
                    elif w2 in ev_words and w1 in cl_words and w2 not in cl_words:
                        _add_edit(w1, w2, "TEXTBOOK_LEXICON_REPAIR", f"Sửa từ trái nghĩa sư phạm ('{w1}' -> '{w2}') theo SGK")
    except Exception:
        pass

    return edits


def build_minimum_edit_span_repair(
    claim: str,
    evidence_text: str = "",
    evidence_sources: Optional[List[Dict]] = None,
    domain: str = "news",
) -> Dict:
    """
    HƯỚNG 5 — Bộ Sửa Chữa Phát Biểu Tối Thiểu (Minimum-Edit Factual Post-Editor — RARR, ACL 2023 & FAVA, ICLR 2024).
    Thiết kế hiển thị 3 tầng theo đúng yêu cầu:
      1. LÊN ĐẦU LUÔN (`source_attribution_header`): Ghi rõ đề xuất sửa lỗi này được trích xuất từ những nguồn chuẩn nào
         (ưu tiên Tier 1 Cổng TTĐT Chính phủ / Bộ ngành / SGK Bộ GD&ĐT, sau đó tới Báo chí Tier 2).
      2. NGAY BÊN DƯỚI (`inline_diff_markdown`, `inline_diff_html`, `repaired_claim_text`):
         Hiển thị trực tiếp câu phát biểu với phần sai bị gạch ngang (`~~sai~~` / `<del>sai</del>`) và phần đúng tô nổi (`**đúng**` / `<ins>đúng</ins>`).
      3. GIỮ NGUYÊN TRÍCH DẪN NGUYÊN VĂN 1–2 CÂU TIER 1 (`tier1_verbatim_quotes`):
         Trích nguyên văn 1–2 câu từ nguồn chuẩn Tier 1 (hoặc nguồn cao nhất) để đối chứng tận mắt.
    """
    sources_list = list(evidence_sources or [])
    if not sources_list and evidence_text:
        sub_info = classify_vn_subdomain(claim)
        default_org = (sub_info.get("official_party_state_sources") or ["Nguồn chính thống Tier 1"])[0]
        sources_list = [{
            "text": evidence_text,
            "domain": default_org,
            "tier": 1,
            "url": "",
            "textbook_name": default_org if domain == "textbook" else "",
        }]

    # Sắp xếp ưu tiên Tier 1 lên đầu
    sources_sorted = sorted(sources_list, key=lambda s: (s.get("tier") or 99))

    # Xây dựng danh sách nguồn đề xuất (Attribution Badges) & Trích dẫn nguyên văn 1-2 câu Tier 1
    attribution_badges: List[str] = []
    tier1_verbatim_quotes: List[Dict] = []
    seen_labels = set()

    for s in sources_sorted:
        s_tier = s.get("tier") or 1
        s_label = s.get("textbook_name") or s.get("domain") or s.get("url") or "Nguồn chuẩn"
        if s_label.startswith("http"):
            try:
                from urllib.parse import urlparse
                s_label = urlparse(s_label).hostname or s_label
            except Exception:
                pass
        s_label_clean = s_label.replace("www.", "")
        badge_str = f"{s_label_clean} (Tier {s_tier})"
        if badge_str not in seen_labels:
            seen_labels.add(badge_str)
            attribution_badges.append(badge_str)

        s_text = (s.get("text") or "").strip()
        if s_text and len(tier1_verbatim_quotes) < 2 and s_tier in (1, 2):
            verbatim_1_2 = extract_tier1_verbatim_sentences(s_text, max_sentences=2)
            if verbatim_1_2:
                tier1_verbatim_quotes.append({
                    "source_label": s_label_clean,
                    "origin": s_label_clean,
                    "tier": s_tier,
                    "tier_badge": f"Tier {s_tier}",
                    "url": s.get("url") or "",
                    "verbatim_quote": verbatim_1_2,
                    "verbatim_1_2_sentences": verbatim_1_2,
                })

    if not tier1_verbatim_quotes and evidence_text:
        fallback_badge = attribution_badges[0] if attribution_badges else "Nguồn chuẩn Tier 1"
        fallback_quote = extract_tier1_verbatim_sentences(evidence_text, max_sentences=2)
        tier1_verbatim_quotes.append({
            "source_label": fallback_badge,
            "origin": fallback_badge,
            "tier": 1,
            "tier_badge": "Tier 1",
            "url": "",
            "verbatim_quote": fallback_quote,
            "verbatim_1_2_sentences": fallback_quote,
        })

    primary_ev_text = evidence_text or (sources_sorted[0].get("text", "") if sources_sorted else "")
    top_badge = attribution_badges[0] if attribution_badges else "Nguồn chuẩn Tier 1"

    # Thu thập toàn bộ các phép sửa span tối thiểu
    edits = _extract_atomic_span_edits(primary_ev_text, claim, source_badge=top_badge)
    if not edits and len(sources_sorted) > 1:
        for alt_s in sources_sorted[1:3]:
            alt_text = alt_s.get("text") or ""
            if alt_text:
                alt_label = (alt_s.get("textbook_name") or alt_s.get("domain") or "Nguồn chuẩn").replace("www.", "")
                edits = _extract_atomic_span_edits(alt_text, claim, source_badge=f"{alt_label} (Tier {alt_s.get('tier', 1)})")
                if edits:
                    break

    # Áp dụng phép chiếu khoảng cách sửa tối thiểu lên câu gốc
    repaired_text = claim
    inline_md = claim
    inline_html = claim

    # Sắp xếp các span theo vị trí xuất hiện từ phải sang trái để thay thế không làm lệch index
    positioned_edits = []
    for ed in edits:
        pos = _find_case_insensitive_span(claim, ed["wrong_span"])
        if pos:
            positioned_edits.append((pos[0], pos[1], pos[2], ed))

    positioned_edits.sort(key=lambda x: x[0], reverse=True)
    non_overlapping_edits = []
    last_start = len(claim) + 1
    for start_idx, end_idx, orig_sub, ed in positioned_edits:
        if end_idx <= last_start:
            non_overlapping_edits.append((start_idx, end_idx, orig_sub, ed))
            last_start = start_idx

    for start_idx, end_idx, orig_sub, ed in non_overlapping_edits:
        corr = ed["correct_span"]
        repaired_text = repaired_text[:start_idx] + corr + repaired_text[end_idx:]
        inline_md = inline_md[:start_idx] + f"~~{orig_sub}~~ **{corr}**" + inline_md[end_idx:]
        inline_html = (
            inline_html[:start_idx]
            + f'<del style="color:#f38ba8;background:rgba(243,139,168,0.18);padding:1px 4px;border-radius:3px;text-decoration:line-through;">{orig_sub}</del> '
            + f'<ins style="color:#a6e3a1;background:rgba(166,227,161,0.18);padding:1px 5px;border-radius:3px;font-weight:700;text-decoration:none;">{corr}</ins>'
            + inline_html[end_idx:]
        )

    ordered_edits = [dict(edit, start=a, end=b) for a, b, _, edit in reversed(non_overlapping_edits)]
    sources_str = ", ".join(attribution_badges[:3]) if attribution_badges else "Nguồn chính thống Tier 1"
    source_attribution_header = f"📌 Đề xuất sửa lỗi trực tiếp căn cứ theo nguồn: {sources_str}"

    return {
        "has_repair": len(ordered_edits) > 0,
        "source_attribution_header": source_attribution_header,
        "recommended_by_sources": attribution_badges[:3],
        "original_claim": claim,
        "repaired_claim_text": repaired_text,
        "inline_diff_markdown": inline_md,
        "inline_diff_html": inline_html,
        "edits_applied": ordered_edits,
        "tier1_verbatim_quotes": tier1_verbatim_quotes,
    }


def decompose_and_pinpoint_vietnamese_claim(
    evidence_text: str,
    compound_claim: str,
    evidence_sources: Optional[List[Dict]] = None,
    domain: str = "news",
) -> Dict:
    """
    Hàm tổng hợp thực thi toàn bộ Cây Phân Rã 4 Cấp Độ Sâu + Hướng 1 (SW-FActScore & Half-Truth) + Hướng 5 (Minimum-Edit Span Repair):
      - Cấp 1: Tách Mệnh đề nguyên tử + Khôi phục Chủ ngữ tỉnh lược (Zero Anaphora) & Đồng tham chiếu chỉ định.
      - Cấp 2 & 3: Định tuyến 10 Tiểu miền VN & Nguồn Đảng/Nhà nước.
      - Cấp 4: Soi 10 Khe Từ vựng Tiếng Việt + Khung Hoàn cảnh 5 Chiều + Chuẩn hóa Đơn vị & Phủ định kép.
      - Hướng 1 (SW-FActScore — Min et al., EMNLP 2023 & SAFE — Wei et al., NeurIPS 2024):
        Chấm điểm từng mệnh đề nguyên tử a_j với trọng số mức độ quan trọng ω(a_j) và phát hiện câu phức Đúng Một Nửa (HALF_TRUTH_PARTIAL_HALLUCINATION).
      - Hướng 5 (Minimum-Edit Span Repair — RARR, ACL 2023 & FAVA, ICLR 2024):
        Đưa danh sách nguồn đề xuất lên đầu, hiển thị câu đã gạch ngang cụm sai / tô xanh cụm đúng, và giữ nguyên trích dẫn 1–2 câu nguồn chuẩn Tier 1 ở dưới.
    """
    propositions = split_into_atomic_propositions(compound_claim)
    prop_reports = []
    any_hallucination = False

    total_weight = 0.0
    true_weight = 0.0
    unknown_weight = 0.0
    def norm(text):
        return " ".join(text.casefold().split()).strip(" ,.;!?")
    evidence_clauses = {norm(s) for s in re.split(r"[;!?]|\.(?:\s+|$)", evidence_text or "")}
    true_count = 0
    false_count = 0

    for idx, prop in enumerate(propositions, start=1):
        syntax_info = parse_vietnamese_sentence_structure(prop)
        sub_info = classify_vn_subdomain(prop)
        slot_report = verify_vietnamese_micro_slots(evidence_text, prop)
        ctx_shift = check_circumstantial_context_shift(evidence_text, prop)
        unit_check = check_canonical_unit_equivalence(evidence_text, prop)
        dn_info = resolve_vietnamese_double_negation(prop)
        prop_repair = build_minimum_edit_span_repair(
            prop,
            evidence_text=evidence_text,
            evidence_sources=evidence_sources,
            domain=domain,
        )

        is_prop_hallucinated = (
            slot_report["is_hallucinated"]
            or bool(ctx_shift and ctx_shift.get("is_context_shift"))
            or bool(unit_check.get("is_multiplier_mismatch"))
            or prop_repair["has_repair"]
        )
        salience_w = compute_proposition_salience_weight(prop)
        total_weight += salience_w

        if is_prop_hallucinated:
            any_hallucination = True
            false_count += 1
            prop_verdict = "FALSE"
        else:
            true_count += 1
            true_weight += salience_w
            prop_verdict = "TRUE"

        # Keep the original binary diagnostic for longitudinal comparison.
        # Direct support needs a match to a complete evidence clause.
        support = "FALSE" if is_prop_hallucinated else "UNKNOWN"
        if support == "UNKNOWN" and norm(prop) and norm(prop) in evidence_clauses:
            support = "TRUE"
        if support == "UNKNOWN":
            unknown_weight += salience_w
        prop_reports.append({
            "evidence_verdict": support,
            "proposition_index": idx,
            "proposition": prop,
            "proposition_text": prop,
            "proposition_verdict": prop_verdict,
            "salience_weight": salience_w,
            "syntax_structure": syntax_info,
            "subdomain": sub_info,
            "micro_slot_verification": slot_report,
            "circumstantial_context_shift": ctx_shift,
            "canonical_unit_check": unit_check,
            "double_negation_analysis": dn_info,
            "span_repair": prop_repair,
        })

    sw_factscore = round(100.0 * (true_weight / total_weight), 1) if total_weight > 0 else 100.0
    if true_count > 0 and false_count > 0:
        compound_status = "HALF_TRUTH_PARTIAL_HALLUCINATION"
        compound_status_vn = (
            f"Bán sự thật / Đúng một phần ({true_count}/{len(propositions)} mệnh đề đúng, "
            f"{false_count}/{len(propositions)} mệnh đề ảo giác — SW-FActScore = {sw_factscore}%)"
        )
    elif false_count > 0 and true_count == 0:
        compound_status = "FULL_HALLUCINATION"
        compound_status_vn = f"Ảo giác toàn phần ({false_count}/{len(propositions)} mệnh đề sai — SW-FActScore = 0.0%)"
    else:
        compound_status = "FULL_TRUTH"
        compound_status_vn = f"Đồng thuận toàn phần ({true_count}/{len(propositions)} mệnh đề đúng — SW-FActScore = 100.0%)"

    full_claim_repair = build_minimum_edit_span_repair(
        compound_claim,
        evidence_text=evidence_text,
        evidence_sources=evidence_sources,
        domain=domain,
    )

    return {
        "original_claim": compound_claim,
        "num_propositions": len(propositions),
        "overall_hallucinated": any_hallucination,
        "true_propositions_count": true_count,
        "false_propositions_count": false_count,
        "sw_factscore_percent": sw_factscore,
        "direct_support_pct": round(100 * (true_weight - unknown_weight) / total_weight, 1) if total_weight else None,
        "unknown_weight_pct": round(100 * unknown_weight / total_weight, 1) if total_weight else None,
        "compound_factuality_status": compound_status,
        "compound_factuality_status_vn": compound_status_vn,
        "minimum_edit_repair": full_claim_repair,
        "propositions": prop_reports,
        "proposition_analyses": prop_reports,
    }
