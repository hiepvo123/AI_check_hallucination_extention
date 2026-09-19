"""
Danh sách nguồn tin tức đã phân tầng (Tier 1/2/3) cho TSCV
=============================================================
Sửa file này để thêm/bớt nguồn — KHÔNG cần đụng vào news_verifier.py.
Trọng số w(tier) dùng làm W(a) trong công thức MAFC log-score (xem
news_verifier.py::decide(), cập nhật 2026-09-12) — trước đó dùng trực tiếp
trong tổng tuyến tính, nay vẫn dùng nguyên trọng số này nhưng qua công thức
có log-diminishing-return.

CƠ SỞ CHO CÁCH PHÂN TẦNG (không tự đặt tuỳ ý): tiêu chí "cơ quan nhà nước/
thông tấn chính thức > báo có giấy phép uy tín rộng > còn lại" tham khảo các
tiêu chí minh bạch sở hữu/tài chính + tuân thủ chuẩn biên tập của Journalism
Trust Initiative (RSF + AFNOR, chuẩn CWA 17493 — tiền đề ISO/PAS 24392).
https://rsf.org/en/journalism-trust-initiative — JTI không cho công thức số,
chỉ cho tiêu chí ĐỊNH TÍNH để xếp tier; trọng số SỐ (1.0/0.6/0.2) vẫn là giá
trị khởi điểm, cần validate lại bằng thực nghiệm (xem
claude/co-so-khoa-hoc-trong-so-nguon-tscv.md trong project Thesis) trước khi
dùng số liệu chính thức cho luận văn.
"""

TIER_WEIGHTS = {
    1: 1.0,
    2: 0.6,
    3: 0.2,
}

# Tier 1: cơ quan nhà nước / thông tấn chính thức
#
# CẬP NHẬT 2026-09-19: mở rộng từ 1 Cổng Chính phủ + 2 TTXVN + 1 Bộ (GD&ĐT) lên
# đầy đủ cổng TTĐT của các Bộ hiện hành (14 Bộ sau đợt sáp nhập 2025, theo cơ
# cấu Chính phủ nhiệm kỳ 2021-2026) + vài cơ quan ngang Bộ hay được trích dẫn
# trong tin tức thời sự. Lý do mở rộng: trước đó hệ thống chỉ có 4 domain
# Tier 1 nên nhiều tin từ 1 Bộ cụ thể (vd Bộ VHTTDL đưa tin thể thao) không
# bao giờ được search thấy — KHÔNG PHẢI vì domain đó kém uy tín, mà vì
# GoogleCustomSearchBackend chỉ query đúng các domain có trong danh sách này
# (search có kiểm soát, không phải web mở — xem search_backends.py). Tất cả
# domain dưới đây đã tự kiểm tra bằng web search 2026-09-19, không suy đoán từ
# kiến thức cũ (vài Bộ đổi tên/domain sau đợt sáp nhập tháng 2/2025). Bộ Dân
# tộc và Tôn giáo CHƯA thêm vì domain chính thức chưa rõ ràng (có nhiều domain
# cũ/mới lẫn lộn: cema.gov.vn, bdttg.gov.vn, ubdt.gov.vn) — cần xác nhận lại
# trước khi thêm.
TIER_1_DOMAINS = [
    "chinhphu.vn",
    "vnanet.vn",       # TTXVN
    "baotintuc.vn",    # TTXVN
    "moet.gov.vn",     # Bộ Giáo dục và Đào tạo (dùng chéo cho domain textbook nếu cần)
    "bvhttdl.gov.vn",  # Bộ Văn hoá, Thể thao và Du lịch
    "mof.gov.vn",      # Bộ Tài chính (sáp nhập Tài chính + KH&ĐT)
    "moha.gov.vn",     # Bộ Nội vụ (sáp nhập Nội vụ + LĐTBXH)
    "moc.gov.vn",      # Bộ Xây dựng (sáp nhập Xây dựng + GTVT)
    "mst.gov.vn",      # Bộ Khoa học và Công nghệ (sáp nhập KH&CN + TT&TT)
    "mae.gov.vn",      # Bộ Nông nghiệp và Môi trường (sáp nhập NN&PTNT + TN&MT)
    "mps.gov.vn",      # Bộ Công an
    "moj.gov.vn",      # Bộ Tư pháp
    "mod.gov.vn",      # Bộ Quốc phòng
    "mofa.gov.vn",     # Bộ Ngoại giao
    "moh.gov.vn",      # Bộ Y tế
    "moit.gov.vn",     # Bộ Công Thương
    "sbv.gov.vn",      # Ngân hàng Nhà nước Việt Nam
    "thanhtra.gov.vn", # Thanh tra Chính phủ
]

# Tier 2: báo có giấy phép, uy tín rộng, lượng độc giả lớn
TIER_2_DOMAINS = [
    "thanhnien.vn",
    "tuoitre.vn",
    "vnexpress.net",
    "nhandan.vn",
    "laodong.vn",
]

# Tier 3: nguồn còn lại — CHỈ dùng làm dự phòng, không đủ để tự kết luận
# một mình (xem luật NEWS_MIN_INDEPENDENT_SRC trong config.py)
TIER_3_DOMAINS: list[str] = []   # để trống mặc định — mở rộng sau nếu cần


def all_tier_domains() -> dict:
    """Trả về dict {domain: tier} — dùng để tra tier của 1 URL/domain cụ thể."""
    out = {}
    for d in TIER_1_DOMAINS:
        out[d] = 1
    for d in TIER_2_DOMAINS:
        out[d] = 2
    for d in TIER_3_DOMAINS:
        out[d] = 3
    return out


def tier_of(domain: str) -> int:
    """Tra tier của 1 domain (vd 'vnexpress.net'). Không có trong danh sách -> Tier 3."""
    domain = domain.lower().replace("www.", "")
    return all_tier_domains().get(domain, 3)


def tier1_and_2_domains() -> list[str]:
    return TIER_1_DOMAINS + TIER_2_DOMAINS
