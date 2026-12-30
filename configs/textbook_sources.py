"""
Danh sách nguồn giáo dục/SGK chính thống đã phân tầng (Tier 1/2/3) — dùng làm
BACKUP tìm kiếm SỐNG cho CGV khi kho tĩnh (bảng textbook_passages) không có
passage nào đủ liên quan (verdict sẽ là OUT_OF_SCOPE nếu không có backup này).

Khác với TSCV (tin tức) — nơi search sống là nguồn CHÍNH — ở đây search sống
chỉ là phương án dự phòng, kho tĩnh đã seed trước (seed_from_textbook.py) vẫn
là nguồn ưu tiên số 1 vì đã được thẩm định sẵn nội dung. Xem thêm lý do tách
biệt TSCV/CGV trong framework-chi-tiet-tin-tuc-va-textbook.md mục 0.

Sửa file này để thêm/bớt nguồn — KHÔNG cần đụng vào textbook_verifier.py.

CẬP NHẬT 2026-09-19 (đồng bộ hoá cấu trúc tiered-trust với TSCV/news_sources.py,
theo yêu cầu "áp dụng luôn cho CGV"): thêm TIER_1_SUBTIER/TIER_2_SUBTIER +
TEXTBOOK_TIER_WEIGHTS_FINE — CHỈ dùng khi bật TEXTBOOK_USE_FINE_TIER=true
trong client_config.txt (mặc định false, không đổi hành vi/ngưỡng đã có).
Lưu ý khác TSCV: hàm fine_tier_of() ở đây chỉ có ý nghĩa cho evidence đến từ
TÌM KIẾM SỐNG (có domain thật) — passage lấy từ kho tĩnh textbook_passages
không có khái niệm "domain website", nên vẫn dùng tier thô (int, cột `tier`
trong DB) như cũ; xem textbook_verifier.py::decide().
"""

# Tier 1: cơ quan giáo dục nhà nước / SGK điện tử chính thức Việt Nam
#
# CẬP NHẬT 2026-09-19: thêm "nxbgd.vn" (Cổng TTĐT Nhà xuất bản Giáo dục Việt
# Nam — đơn vị xuất bản SGK chính thức, KHÁC với hoc10.vn là 1 trang con/dự án
# SGK điện tử của cùng NXB) — đã tự kiểm tra qua web search 2026-09-19 trước
# khi thêm (nxbgd.vn/bai-viet/... còn hoạt động, được nhiều báo lớn dẫn lại).
TIER_1_DOMAINS = [
    "moet.gov.vn",        # Bộ Giáo dục và Đào tạo
    "sachgiaokhoa.vn",
    "hoc10.vn",            # NXB Giáo dục Việt Nam - SGK điện tử
    "nxbgd.vn",            # NXB Giáo dục Việt Nam - cổng chính thức (thêm 2026-09-19)
]

# Tier 2: giáo trình / tổ chức giáo dục quốc tế được công nhận rộng rãi
#
# CẬP NHẬT 2026-09-19: thêm "ocw.mit.edu" (MIT OpenCourseWare — học liệu mở có
# kiểm duyệt học thuật, đã kiểm tra qua web search trước khi thêm).
TIER_2_DOMAINS = [
    "openstax.org",
    "khanacademy.org",
    "britannica.com",
    "ocw.mit.edu",         # thêm 2026-09-19
]

# Tier con (metadata) — CHỈ dùng khi TEXTBOOK_USE_FINE_TIER=true và evidence
# đến từ tìm kiếm sống (có domain thật):
#   1a = nội dung SGK/học liệu điện tử trực tiếp
#   1b = cổng thông tin cơ quan quản lý (phạm vi rộng hơn, không phải lúc nào
#        cũng là nội dung SGK trực tiếp — vd trang chính sách của moet.gov.vn)
#   2a = học liệu mở có kiểm duyệt biên tập/học thuật theo giáo trình
#   2b = bách khoa toàn thư tổng quát (không biên soạn riêng theo chương trình
#        học cụ thể — độ "khớp giáo trình" thấp hơn 2a dù vẫn uy tín)
TIER_1_SUBTIER = {
    "sachgiaokhoa.vn": "1a",
    "hoc10.vn": "1a",
    "nxbgd.vn": "1a",
    "moet.gov.vn": "1b",
}

TIER_2_SUBTIER = {
    "openstax.org": "2a",
    "khanacademy.org": "2a",
    "ocw.mit.edu": "2a",
    "britannica.com": "2b",
}

# Trọng số tier con — giả định khởi điểm, CẦN validate lại bằng thực nghiệm
# trước khi dùng chính thức (cùng tinh thần TIER_WEIGHTS_FINE bên news_sources.py).
TEXTBOOK_TIER_WEIGHTS_FINE = {
    "1a": 1.0,
    "1b": 0.85,
    "2a": 0.6,
    "2b": 0.45,
    3: 0.3,
}

# Tier 3: nguồn tham khảo thứ cấp — CHỈ dùng dự phòng thêm, không đủ tự kết luận
TIER_3_DOMAINS: list[str] = []


def all_tier_domains() -> dict:
    """Trả về dict {domain: tier}."""
    out = {}
    for d in TIER_1_DOMAINS:
        out[d] = 1
    for d in TIER_2_DOMAINS:
        out[d] = 2
    for d in TIER_3_DOMAINS:
        out[d] = 3
    return out


def tier_of(domain: str) -> int:
    domain = domain.lower().replace("www.", "")
    return all_tier_domains().get(domain, 3)


def fine_tier_of(domain: str) -> "str | int":
    """Tra tier CON ('1a'/'1b'/'2a'/'2b'/3) — chỉ có ý nghĩa cho evidence từ
    tìm kiếm sống (có domain thật) khi TEXTBOOK_USE_FINE_TIER=true."""
    if domain is None:
        return 3
    domain = domain.lower().replace("www.", "")
    coarse = tier_of(domain)
    if coarse == 1:
        return TIER_1_SUBTIER.get(domain, "1b")
    if coarse == 2:
        return TIER_2_SUBTIER.get(domain, "2b")
    return coarse


def tier1_and_2_domains() -> list[str]:
    return TIER_1_DOMAINS + TIER_2_DOMAINS
