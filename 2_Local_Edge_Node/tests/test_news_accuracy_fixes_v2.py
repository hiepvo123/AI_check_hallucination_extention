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
Unit test cho bản mở rộng _extract_published_at() (2026-09-26, lần 3) — phát
hiện qua LƯỢT TEST TAY THỨ 2 của người dùng trên đúng claim "giá bạc hôm nay"
(sau khi đã áp bản vá lần 2 — commodity mismatch + absolute staleness): kết
quả đối chiếu chi tiết cho thấy NHIỀU bài KHÔNG trích được ngày (URL không
theo quy ước YYYYMMDD, title/snippet không có d/m/YYYY đầy đủ năm), nên vẫn
bị coi là "không đủ căn cứ để lọc" dù thực tế nhiều bài đã vài tháng cũ.

Toàn bộ URL/snippet dưới đây COPY NGUYÊN VĂN từ ảnh chụp màn hình người dùng
gửi (không phải dữ liệu tự bịa) — đúng nguyên tắc đã dùng cho
test_temporal_validity_news.py.

Kiểm tra 3 mẫu MỚI (không có năm, phải tự suy năm qua _infer_year_with_rollover()):
  1. Slug "hom-nay-DD-M" / "ngay-DD-M" trong URL (qdnd.vn).
  2. "DD/M," ở đầu câu snippet (nhandan.vn).
  3. "ngày DD.M" trong snippet (laodong.vn).
Và xử lý LẶP NĂM (rollover) khi ngày suy ra rơi vào tương lai so với `now`.
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

from datetime import datetime
from nlp_engine.news_verifier import _extract_published_at

NOW = datetime(2026, 9, 26, 10, 0)  # co dinh, khop voi ngay cac URL/snippet that ben duoi

# ============================================================
# 1. Slug "hom-nay-DD-M" / "ngay-DD-M" trong URL (khong nam) - qdnd.vn
# ============================================================

d1 = _extract_published_at(
    "https://www.qdnd.vn/kinh-te/tin-tuc/gia-vang-hom-nay-25-9-dong-loat-lao-doc-1058227",
    "", None, now=NOW,
)
assert d1 == datetime(2026, 9, 25), f"phai suy dung 2026-09-25 tu slug 'hom-nay-25-9', duoc {d1}"

d2 = _extract_published_at(
    "https://www.qdnd.vn/kinh-te/tin-tuc/gia-vang-hom-nay-26-9-vang-mieng-ban-ra-o-muc-144-4-trieu-dong-luong-1058374",
    "", None, now=NOW,
)
assert d2 == datetime(2026, 9, 26), f"phai suy dung 2026-09-26 (hom nay) tu slug, duoc {d2}"

print("1. Slug 'hom-nay-DD-M'/'ngay-DD-M' trong URL (qdnd.vn, khong nam): OK")


# ============================================================
# 2. "DD/M," dau cau trong snippet (khong nam) - nhandan.vn
# ============================================================

d3 = _extract_published_at(
    "https://nhandan.vn/sang-246-gia-bac-the-gioi-giam-ve-duoi-61-usdounce-post971078.html",
    "", None,
    snippet=("Sáng 24/6, giá bạc trong nước và thế giới nối dài đà giảm khi đồng USD duy trì "
              "ở mức cao nhất trong năm và khả năng Cục Dự trữ Liên bang Mỹ"),
    now=NOW,
)
assert d3 == datetime(2026, 6, 24), f"phai suy dung 2026-06-24 tu 'Sang 24/6,' trong snippet, duoc {d3}"

d4 = _extract_published_at(
    "https://nhandan.vn/ngay-132-gia-bac-the-gioi-lao-doc-giao-dich-quanh-nguong-7698-usdounce-post943078.html",
    "", None,
    snippet=("Ngày 13/2, giá bạc thế giới \"lao dốc\", giao dịch quanh ngưỡng 76,98 USD/ounce · "
              "Ngày 12/2, giá bạc thế giới giữ nhịp tăng sau nhiều phiên ảm"),
    now=NOW,
)
assert d4 == datetime(2026, 2, 13), f"phai suy dung 2026-02-13 tu 'Ngay 13/2,' trong snippet, duoc {d4}"

print("2. 'DD/M,' dau cau trong snippet (nhandan.vn, khong nam): OK")


# ============================================================
# 3. "ngay DD.M" trong snippet (khong nam, dau CHAM) - laodong.vn
# ============================================================

d5 = _extract_published_at(
    "https://laodong.vn/tien-te-dau-tu/bien-dong-gia-bac-249-bac-trong-nuoc-giam-den-17-trieu-dongkg-1771253.ldo",
    "", None,
    snippet=("Trên thị trường thế giới, tính đến 9h00 ngày 24.9 (theo giờ Việt Nam), giá bạc "
              "thế giới niêm yết ở ngưỡng 63,82 USD/ounce, giảm 2,62 USD/oun"),
    now=NOW,
)
assert d5 == datetime(2026, 9, 24), f"phai suy dung 2026-09-24 tu 'ngay 24.9' (dau cham), duoc {d5}"

d6 = _extract_published_at(
    "https://laodong.vn/tien-te-dau-tu/gia-bac-tang-len-65-usdounce-khi-ap-luc-lai-suat-ha-nhiet-1768586.ldo",
    "", None,
    snippet=("Tại thời điểm 8h18 ngày 18.9 (giờ Việt Nam), giá bạc thế giới niêm yết quanh mức "
              "65,62 USD/ounce, tăng khoảng 0,8% so với phiên trước. Đây l"),
    now=NOW,
)
assert d6 == datetime(2026, 9, 18), f"phai suy dung 2026-09-18 tu 'ngay 18.9', duoc {d6}"

print("3. 'ngay DD.M' trong snippet (laodong.vn, dau cham, khong nam): OK")


# ============================================================
# 4. Xu ly LAP NAM (rollover) - ngay dau nam, bai bao ghi ngay cuoi nam truoc
# ============================================================

# Hom nay la 2/1/2027, bai bao ghi "ngay 30/12" (khong nam) -> phai la
# 30/12/2026 (nam TRUOC), KHONG PHAI 30/12/2027 (chua toi, vo ly cho 1 bai da
# dang).
d7 = _extract_published_at(
    "https://vidu.vn/bai-viet-cuoi-nam.htm", "", None,
    snippet="Ngày 30/12, thị trường ghi nhận diễn biến bất ngờ",
    now=datetime(2027, 1, 2),
)
assert d7 == datetime(2026, 12, 30), f"phai lap nam ve 2026 (khong phai 2027 chua toi), duoc {d7}"

print("4. Xu ly lap nam (rollover) dau nam moi: OK")


# ============================================================
# 5. Van tra None khi khong co pattern nao khop (khong doan bua) - hanh vi cu
#    khong doi
# ============================================================

d8 = _extract_published_at(
    "https://laodong.vn/tien-te-dau-tu/gia-vang-bac-chiu-ap-luc-sau-dong-thai-moi-tu-fed-1768009.ldo",
    "", None,
    snippet="... USD/ounce. Giá bạc thế giới đạt 63,66 USD/ounce, trong khi platinum giao dịch ở mức 1.771 USD/ounce",
    now=NOW,
)
assert d8 is None, f"khong co pattern ngay nao trong doan snippet nay -> phai None (khong doan bua), duoc {d8}"

print("5. Van tra None khi khong co pattern nao khop (khong doan bua): OK")

print("\n" + "=" * 70)
print("TAT CA UNIT TEST mo rong _extract_published_at() (lan 3) PASSED")
print("LUU Y: 3 mau moi (slug hom-nay-D-M, 'D/M,' dau cau, 'ngay D.M') deu")
print("CHUA kiem chung tren mau lon, va van con truong hop KHONG trich duoc gi")
print("(vd item 4/8 that trong pilot - snippet qua ngan, khong co pattern ngay)")
print("- nhung o do he thong GIU AN TOAN (giu nguyen evidence) thay vi doan bua,")
print("dung nguyen tac da theo xuyen suot he thong.")
print("=" * 70)
