"""
Cấu hình nguồn văn bản quy phạm pháp luật và án lệ cho case study LAW
====================================================================
Kế thừa tinh thần phân tầng nguồn tin (Tiered-Trust Framework) của TSCV,
nhưng chuyên biệt hóa tuyệt đối cho lĩnh vực Pháp luật Việt Nam.

CƠ SỞ KHOA HỌC & PHÁP LÝ CHO PHÂN TẦNG VÀ TRỌNG SỐ:
1. Thang bậc hiệu lực pháp lý (Legal Hierarchy):
   Căn cứ Luật Ban hành văn bản quy phạm pháp luật 2015 (sửa đổi, bổ sung 2020),
   văn bản do cơ quan nhà nước có thẩm quyền ban hành (Hiến pháp, Luật, Nghị định,
   Thông tư đăng tải trên Cổng công báo / CSDL Quốc gia về Pháp luật) có giá trị
   pháp lý cao nhất (Primary Sources) -> Tier 1.
2. Tiêu chuẩn quốc tế về phân loại nguồn tin cậy:
   Tham khảo tiêu chuẩn CWA 17493 / Journalism Trust Initiative (JTI - RSF & AFNOR):
   - Tier 1 (w = 1.0): Cổng thông tin cơ quan lập pháp, hành pháp, tư pháp chính thức
     (vbpl.vn, congbao.chinhphu.vn, toaan.gov.vn, quochoi.vn).
   - Tier 2 (w = 0.6): Báo chí chuyên ngành pháp luật có giấy phép hoạt động báo chí
     chính thức, tuân thủ quy trình biên tập nghiêm ngặt (baophapluat.vn, plo.vn,
     cand.com.vn, tapchitoaan.vn). Trọng số 0.6 tương ứng nhóm 2b/2a trong TSCV.
   - Tier 3 (w = 0.2): Nguồn tin tức thứ cấp, báo chí tổng hợp phản ánh lại (Secondary/
     Tertiary sources). Trọng số 0.2 đóng vai trò bổ trợ, không đủ tự kết luận.
3. Thuật toán tổng hợp điểm chứng cứ (Evidence Aggregation):
   Áp dụng công thức MAFC Log-score (Dong & Ito, 2026):
     CS(c) = log2(|group| + 1) * avg_w
   Trọng số w(tier) in {1.0, 0.6, 0.2} đảm bảo tính tương thích toán học và kế thừa
   trọn vẹn ngưỡng đồng thuận (Consensus Threshold = log2(2 + 1) * 1.0 = 1.585)
   đã được chuẩn hóa trong TSCV.
"""

from typing import List, Dict

# Trọng số nguồn chuẩn hóa theo khung lý thuyết JTI và MAFC log-score (Dong & Ito, 2026)
LAW_TIER_WEIGHTS: Dict[int, float] = {
    1: 1.0,  # Văn bản quy phạm pháp luật gốc / Cổng công báo / Tòa án tối cao
    2: 0.6,  # Báo Pháp luật chuyên ngành & Cơ quan thực thi (chủ quản Bộ Tư pháp, Công an, TAND)
    3: 0.2,  # Báo chí tổng hợp (thông tin phản ánh thứ cấp)
    0: 0.0,  # Nguồn bị người dùng chặn (Blocked / Không tin cậy)
}

# Tier 1: Cổng cơ quan lập pháp, hành pháp và tư pháp chính thức
LAW_TIER_1_DOMAINS: List[str] = [
    "vbpl.vn",                 # Cổng Cơ sở dữ liệu Quốc gia về Văn bản Pháp luật (Bộ Tư pháp)
    "congbao.chinhphu.vn",     # Công báo Nước CHXHCN Việt Nam
    "thuvienphapluat.vn",      # Cơ sở dữ liệu số hóa văn bản luật lớn nhất VN
    "moj.gov.vn",              # Bộ Tư pháp
    "quochoi.vn",              # Cổng thông tin Quốc hội (Cơ quan lập pháp ban hành Luật)
    "toaan.gov.vn",            # Tòa án Nhân dân Tối cao (Án lệ, Quyết định tư pháp)
    "vksndtc.gov.vn",          # Viện Kiểm sát Nhân dân Tối cao
    "chinhphu.vn",             # Cổng Thông tin điện tử Chính phủ (Nghị định, Nghị quyết, Xây dựng chính sách)
    "baochinhphu.vn",          # Báo điện tử Chính phủ
    "mps.gov.vn",              # Bộ Công an (Thông tư, Nghị định giao thông, ANTT)
    "moh.gov.vn",              # Bộ Y tế (Luật, Nghị định, Thông tư chuyên ngành Y tế & Sinh y học)
]

# Tier 2: Báo chí pháp luật / chuyên ngành bộ chủ quản & Cổng tra cứu pháp lý
LAW_TIER_2_DOMAINS: List[str] = [
    "baophapluat.vn",          # Báo Pháp luật Việt Nam (Cơ quan ngôn luận Bộ Tư pháp)
    "plo.vn",                  # Báo Pháp Luật TP.HCM (lưu ý: từ 30/6/2026 sáp nhập tòa soạn với tuoitre.vn -> canonical_editorial_domain gộp chung khi đếm độc lập)
    "cand.com.vn",             # Báo Công an Nhân dân (tên miền cũ)
    "cand.vn",                 # Báo Công an Nhân dân (tên miền mới redirect 302 từ cand.com.vn, phát hiện qua pilot vòng 10)
    "tapchitoaan.vn",          # Tạp chí Tòa án Nhân dân
    "kiemsat.vn",              # Báo Bảo vệ Pháp luật (Viện Kiểm sát Nhân dân Tối cao)
    "luatvietnam.vn",          # Cổng tra cứu văn bản luật
    "suckhoedoisong.vn",       # Báo Sức khỏe & Đời sống (Cơ quan ngôn luận Bộ Y tế — chuyên mục Chính sách/Pháp luật Y tế)
]

# Bản đồ phân tầng mở rộng cho các cổng Cục/Bộ chuyên ngành khi định tuyến luật liên ngành (Sectoral Law Routing)
SECTORAL_LAW_TIER_MAP: Dict[str, int] = {
    "kcb.vn": 1,               # Cục Quản lý Khám, chữa bệnh (Bộ Y tế)
    "dav.gov.vn": 1,           # Cục Quản lý Dược (Bộ Y tế)
    "vnhot.vn": 1,             # Trung tâm Điều phối Quốc gia về ghép bộ phận cơ thể người (Bộ Y tế)
    "moet.gov.vn": 1,          # Bộ Giáo dục và Đào tạo
    "giaoducthoidai.vn": 2,    # Báo Giáo dục và Thời đại (Bộ GD&ĐT)
    "moha.gov.vn": 1,          # Bộ Nội vụ (Lao động, Tiền lương, Tín ngưỡng)
    "baohiemxahoi.gov.vn": 1,  # Bảo hiểm xã hội Việt Nam
    "mof.gov.vn": 1,           # Bộ Tài chính
    "sbv.gov.vn": 1,           # Ngân hàng Nhà nước Việt Nam
    "thoibaotaichinhvietnam.vn": 2,
    "mae.gov.vn": 1,           # Bộ Nông nghiệp và Môi trường (Đất đai, Môi trường)
    "moc.gov.vn": 1,           # Bộ Xây dựng (Nhà ở, Kinh doanh BĐS, Giao thông hạ tầng)
    "btgcp.gov.vn": 1,         # Ban Tôn giáo Chính phủ (CHỈ kích hoạt khi câu hỏi thuộc chủ đề tôn giáo/tín ngưỡng)
}

SECTORAL_LAW_ROUTING_RULES = [
    (
        "health_medical",
        [
            "y tế", "khám bệnh", "chữa bệnh", "bệnh viện", "dược", "thuốc", "vắc xin", "vaccine",
            "bảo hiểm y tế", "bhyt", "ghép mô", "ghép tạng", "hiến tạng", "bộ phận cơ thể",
            "hiến xác", "lấy xác", "hiến, lấy", "chết não", "dịch bệnh", "phòng, chống bệnh",
            "an toàn thực phẩm", "sinh sản", "thụ tinh", "máu",
        ],
        ["moh.gov.vn", "suckhoedoisong.vn", "kcb.vn", "vnhot.vn", "dav.gov.vn"],
    ),
    (
        "education",
        [
            "giáo dục", "nhà giáo", "đại học", "học phí", "học sinh", "sinh viên",
            "thi tốt nghiệp", "tuyển sinh", "sách giáo khoa", "trường công lập",
        ],
        ["moet.gov.vn", "giaoducthoidai.vn"],
    ),
    (
        "labor_social_insurance",
        [
            "lao động", "tuổi nghỉ hưu", "nghỉ hưu", "tiền lương", "lương tối thiểu",
            "bảo hiểm xã hội", "bhxh", "bảo hiểm thất nghiệp", "công đoàn", "việc làm",
        ],
        ["moha.gov.vn", "baohiemxahoi.gov.vn", "laodong.vn"],
    ),
    (
        "finance_tax_banking",
        [
            "thuế", "ngân sách", "chứng khoán", "tín dụng", "ngân hàng", "lãi suất",
            "kế toán", "kiểm toán", "hải quan", "kinh doanh bảo hiểm",
        ],
        ["mof.gov.vn", "sbv.gov.vn", "thoibaotaichinhvietnam.vn"],
    ),
    (
        "land_housing_construction",
        [
            "đất đai", "nhà ở", "kinh doanh bất động sản", "bất động sản", "xây dựng",
            "quy hoạch", "chung cư", "sổ đỏ", "thu hồi đất",
        ],
        ["mae.gov.vn", "moc.gov.vn"],
    ),
    (
        "religion_belief",
        [
            "tín ngưỡng", "tôn giáo", "chức sắc", "chức việc", "nhà tu hành",
            "cơ sở tôn giáo", "tổ chức tôn giáo", "giáo hội",
        ],
        ["btgcp.gov.vn", "moha.gov.vn"],
    ),
]


def sectoral_law_domains_for_claim(claim: str) -> List[str]:
    """
    Xác định danh sách cổng Bộ/Ngành chủ quản chuyên biệt cần truy vấn bổ sung
    khi câu hỏi pháp luật thuộc lĩnh vực chuyên ngành (Y tế, Giáo dục, Lao động, Tài chính, Đất đai, Tôn giáo).
    """
    if not claim:
        return []
    cl_l = claim.lower()
    matched_domains: List[str] = []
    for _sector_name, kws, doms in SECTORAL_LAW_ROUTING_RULES:
        if any(kw in cl_l for kw in kws):
            for d in doms:
                if d not in matched_domains:
                    matched_domains.append(d)
    return matched_domains

# Tier 3: Báo chí chính thống đa lĩnh vực (có chuyên mục pháp luật)
LAW_TIER_3_DOMAINS: List[str] = [
    "vnexpress.net",
    "tuoitre.vn",
    "thanhnien.vn",
    "laodong.vn",
    "dantri.com.vn",
]

def recommended_law_domains() -> dict:
    """Trả về dict {domain: tier} chuẩn GỢI Ý MẶC ĐỊNH cho lĩnh vực Pháp luật."""
    out = {}
    for d in LAW_TIER_1_DOMAINS:
        out[d] = 1
    for d in LAW_TIER_2_DOMAINS:
        out[d] = 2
    for d in LAW_TIER_3_DOMAINS:
        out[d] = 3
    return out


def all_law_domains() -> dict:
    """Trả về dict {domain: tier} ĐÃ HỢP NHẤT giữa Bộ Gợi Ý Mặc Định Pháp Luật và Tùy Chỉnh Người Dùng.
    Lưu ý: Nếu người dùng chặn (custom_tier == 0), giữ giá trị 0 để tier_of_law() trả về 0."""
    out = recommended_law_domains()
    try:
        from configs.user_trust_profile import get_custom_overrides
        overrides = get_custom_overrides("law")
        for dom, custom_tier in overrides.items():
            if custom_tier in (0, 1, 2, 3):
                out[dom] = custom_tier
    except Exception:
        pass
    return out


def tier_of_law(domain: str) -> int:
    """Xác định tier của một domain trong bối cảnh tra cứu Pháp luật (0 = bị chặn, 1/2/3)."""
    if not domain:
        return 3
    domain = domain.lower().replace("www.", "")
    tiers = dict(SECTORAL_LAW_TIER_MAP)
    tiers.update(all_law_domains())
    if domain in tiers:
        return tiers[domain]
    for registered_domain, tier in tiers.items():
        if domain.endswith("." + registered_domain):
            return tier
    return 3


def law_search_domains(query_text: str = "") -> List[str]:
    """Các domain ưu tiên search cao nhất cho Law (Tier 1 + Tier 2 đã hợp nhất tùy chỉnh,
    đặt các domain do người dùng thêm/nâng hạng phù hợp chủ đề lên đầu danh sách)."""
    from configs.user_trust_profile import get_priority_custom_domains, is_niche_domain_relevant
    tiers = all_law_domains()
    default_12 = [
        d for d, t in tiers.items()
        if t in (1, 2) and is_niche_domain_relevant(d, query_text)
    ]
    try:
        custom_prio = get_priority_custom_domains("law", query_text=query_text)
        ordered = list(custom_prio)
        for d in default_12:
            if d not in ordered:
                ordered.append(d)
        return ordered
    except Exception:
        return default_12



