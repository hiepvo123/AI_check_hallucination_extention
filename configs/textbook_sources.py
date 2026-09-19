"""
Danh sách nguồn giáo dục/SGK chính thống đã phân tầng (Tier 1/2/3) — dùng làm
BACKUP tìm kiếm SỐNG cho CGV khi kho tĩnh (bảng textbook_passages) không có
passage nào đủ liên quan (verdict sẽ là OUT_OF_SCOPE nếu không có backup này).

Khác với TSCV (tin tức) — nơi search sống là nguồn CHÍNH — ở đây search sống
chỉ là phương án dự phòng, kho tĩnh đã seed trước (seed_from_textbook.py) vẫn
là nguồn ưu tiên số 1 vì đã được thẩm định sẵn nội dung. Xem thêm lý do tách
biệt TSCV/CGV trong framework-chi-tiet-tin-tuc-va-textbook.md mục 0.

Sửa file này để thêm/bớt nguồn — KHÔNG cần đụng vào textbook_verifier.py.
"""

# Tier 1: cơ quan giáo dục nhà nước / SGK điện tử chính thức Việt Nam
TIER_1_DOMAINS = [
    "moet.gov.vn",        # Bộ Giáo dục và Đào tạo
    "sachgiaokhoa.vn",
    "hoc10.vn",            # NXB Giáo dục Việt Nam - SGK điện tử
]

# Tier 2: giáo trình / tổ chức giáo dục quốc tế được công nhận rộng rãi
TIER_2_DOMAINS = [
    "openstax.org",
    "khanacademy.org",
    "britannica.com",
]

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


def tier1_and_2_domains() -> list[str]:
    return TIER_1_DOMAINS + TIER_2_DOMAINS
