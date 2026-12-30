import sys, os
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
if _EDGE_NODE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_NODE_DIR)
nlp_engine_path = os.path.join(_EDGE_NODE_DIR, "nlp_engine")
if nlp_engine_path not in sys.path:
    sys.path.insert(0, nlp_engine_path)
fl_basic_path = os.path.dirname(_EDGE_NODE_DIR)
if fl_basic_path not in sys.path:
    sys.path.insert(0, fl_basic_path)

"""
Unit test cho bản vá tier_of()/fine_tier_of() (2026-09-26, lần 4) — khớp
SUBDOMAIN, không chỉ khớp đúng tuyệt đối domain.

Phát hiện qua ảnh chụp màn hình THẬT của người dùng (test claim "luật mới
nhất về an toàn giao thông"): "xaydungchinhsach.chinhphu.vn" (subdomain THẬT
của chinhphu.vn — Cổng TTĐT Chính phủ, chuyên mục lấy ý kiến/xây dựng chính
sách) hiển thị nhãn "Tier 3" trong kết quả, dù chinhphu.vn đã có sẵn Tier 1
trong configs/news_sources.py — tức là bug thật, không phải suy đoán.

Test bao gồm:
  1. Domain khớp đúng tuyệt đối vẫn hoạt động như cũ (không regression).
  2. Case thật từ ảnh chụp: xaydungchinhsach.chinhphu.vn -> phải là Tier 1.
  3. Domain KHÔNG có trong danh sách -> vẫn Tier 3 (hành vi mặc định giữ nguyên).
  4. AN TOÀN CHỐNG DƯƠNG TÍNH GIẢ: domain chỉ chứa tên 1 domain đã đăng ký
     như 1 CHUỖI CON (không phải quan hệ cha-con thật, không có dấu "." ngăn
     cách) -> KHÔNG được khớp nhầm thành tier của domain đó.
  5. fine_tier_of() cũng phải hưởng lợi từ bản vá (vì gọi tier_of() bên trong).
  6. Subdomain của 1 domain Tier 2 cũng phải được nhận đúng (không chỉ Tier 1).
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

from configs.news_sources import tier_of, fine_tier_of


# ============================================================
# 1. Khop dung tuyet doi - khong regression
# ============================================================

assert tier_of("chinhphu.vn") == 1, "khop dung tuyet doi Tier 1 phai con hoat dong"
assert tier_of("vnexpress.net") == 2, "khop dung tuyet doi Tier 2 phai con hoat dong"
assert tier_of("cafef.vn") == 3, "khop dung tuyet doi Tier 3 phai con hoat dong"
assert tier_of("www.chinhphu.vn") == 1, "tien to www. van phai duoc bo dung nhu cu"

print("1. Khop dung tuyet doi (khong regression): OK")


# ============================================================
# 2. Case THAT tu anh chup man hinh nguoi dung: subdomain cua chinhphu.vn
# ============================================================

assert tier_of("xaydungchinhsach.chinhphu.vn") == 1, (
    "xaydungchinhsach.chinhphu.vn la subdomain THAT cua chinhphu.vn (da Tier 1) "
    "-> phai duoc tinh la Tier 1, khong phai Tier 3 mac dinh"
)

print("2. Case that: xaydungchinhsach.chinhphu.vn -> Tier 1 (dung): OK")


# ============================================================
# 3. Domain khong co trong danh sach -> van Tier 3 (hanh vi mac dinh)
# ============================================================

assert tier_of("mot-blog-ca-nhan-khong-lien-quan.com") == 3, (
    "domain hoan toan khong lien quan phai van la Tier 3 mac dinh"
)

print("3. Domain khong co trong danh sach -> van Tier 3: OK")


# ============================================================
# 4. AN TOAN CHONG DUONG TINH GIA: chuoi con nhung KHONG phai subdomain that
# ============================================================

# "notchinhphu.vn" CHUA chuoi "chinhphu.vn" nhu 1 chuoi con, nhung KHONG phai
# subdomain that (khong co dau "." ngay truoc "chinhphu.vn") -> phai la Tier 3,
# KHONG duoc an theo Tier 1 cua chinhphu.vn.
assert tier_of("notchinhphu.vn") == 3, (
    "notchinhphu.vn CHI la 1 domain khac co chua chuoi 'chinhphu.vn', KHONG "
    "phai subdomain that cua chinhphu.vn -> phai la Tier 3, khong duoc an theo "
    "Tier 1 (day la truong hop duong tinh gia can tranh)"
)

# Tuong tu voi domain gia mao dang subdomain: "chinhphu.vn.fake-domain.com" -
# day la 1 domain KHAC hoan toan (fake-domain.com), chi TIEN TO co chua
# "chinhphu.vn." - .endswith(".chinhphu.vn") phai tra ve False vi chuoi nay
# KET THUC bang "fake-domain.com", khong phai "chinhphu.vn".
assert tier_of("chinhphu.vn.fake-domain.com") == 3, (
    "chinhphu.vn.fake-domain.com la domain gia mao (chinhphu.vn chi la TIEN TO, "
    "domain that ket thuc bang fake-domain.com) -> phai la Tier 3, KHONG duoc "
    "an theo Tier 1 cua chinhphu.vn (day la truong hop duong tinh gia nguy hiem "
    "hon vi co the bi loi dung de gia mao nguon uy tin)"
)

print("4. An toan chong duong tinh gia (chuoi con khong phai subdomain that): OK")


# ============================================================
# 5. fine_tier_of() cung phai huong loi tu ban va (goi tier_of() ben trong)
# ============================================================

assert fine_tier_of("xaydungchinhsach.chinhphu.vn") == 1, (
    "fine_tier_of() goi tier_of() ben trong nen cung phai nhan dung Tier 1 "
    "cho subdomain that cua chinhphu.vn"
)

print("5. fine_tier_of() cung duoc huong loi tu ban va: OK")


# ============================================================
# 6. Subdomain cua 1 domain Tier 2 cung phai duoc nhan dung (khong chi Tier 1)
# ============================================================

assert tier_of("dcs.nhandan.vn") == 2, (
    "dcs.nhandan.vn la subdomain that cua nhandan.vn (da Tier 2) -> phai la "
    "Tier 2, khong chi ap dung logic subdomain rieng cho Tier 1"
)

print("6. Subdomain cua domain Tier 2 (dcs.nhandan.vn) cung duoc nhan dung: OK")

print("\n" + "=" * 70)
print("TAT CA UNIT TEST tier_of()/fine_tier_of() subdomain fix (lan 4) PASSED")
print("LUU Y: ban va nay chi sua LOI KHOP CHUOI (subdomain), khong doi cach")
print("phan tier hien co (TIER_1/2/3_DOMAINS) - cac domain moi van can tu xac")
print("minh truoc khi them vao danh sach goc, dung nguyen tac da theo xuyen")
print("suot he thong.")
print("=" * 70)
