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
Unit test cho _fetch_article_metadata_date() (2026-09-26, lần 3, TÙY CHỌN —
mặc định TẮT qua NEWS_FETCH_ARTICLE_METADATA=false trong config.py) — trả lời
câu hỏi người dùng "tự làm search backend cho chuẩn hơn không?": thay vì tự
xây search engine riêng, hàm này tải THẲNG trang bài viết (đã có URL từ search
backend hiện có) để đọc ngày đăng CHUẨN do chính toà soạn khai báo (Open Graph
/ JSON-LD), thay vì đoán từ URL/title/snippet.

Dùng unittest.mock để giả lập response HTTP — KHÔNG gọi mạng thật trong test
này (môi trường phát triển không có mạng ổn định để test lặp lại được), nhưng
2 mẫu HTML dùng để test (Open Graph meta tag + JSON-LD NewsArticle) là 2 quy
ước THẬT, phổ biến, theo đúng tài liệu chính thức của Open Graph protocol
(ogp.me) và schema.org/NewsArticle — không phải tự bịa cấu trúc.

LƯU Ý QUAN TRỌNG: test này xác nhận LOGIC PARSE đúng khi có response giả lập
đúng cấu trúc — KHÔNG xác nhận rằng các domain thật trong configs/news_sources.py
thực sự nhúng đúng 1 trong 2 dạng này (cần bạn tự bật thử NEWS_FETCH_ARTICLE_METADATA=true
và log lại kết quả thật trên vài URL cụ thể trước khi tin tưởng số liệu chính
thức cho luận văn — giống mọi heuristic khác trong hệ thống).
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

from datetime import datetime
from unittest.mock import patch, MagicMock

from nlp_engine.news_verifier import _fetch_article_metadata_date


def _fake_response(html: str, status_ok: bool = True):
    resp = MagicMock()
    resp.text = html
    if status_ok:
        resp.raise_for_status = MagicMock(return_value=None)
    else:
        resp.raise_for_status = MagicMock(side_effect=Exception("HTTP 404"))
    return resp


# ============================================================
# 1. Open Graph "article:published_time" meta tag (ogp.me — quy uoc THAT)
# ============================================================

html_og = '''<html><head>
<meta property="og:title" content="Giá bạc hôm nay tăng mạnh">
<meta property="article:published_time" content="2026-09-24T09:00:00+07:00">
</head><body>...</body></html>'''

with patch("requests.get", return_value=_fake_response(html_og)):
    d1 = _fetch_article_metadata_date("https://vidu.vn/bai-viet.htm")
assert d1 == datetime(2026, 9, 24, 9, 0), f"phai doc dung ngay tu meta article:published_time, duoc {d1}"

print("1. Doc dung ngay tu <meta property='article:published_time'> (Open Graph): OK")


# ============================================================
# 2. JSON-LD NewsArticle "datePublished" (schema.org - quy uoc THAT)
# ============================================================

html_jsonld = '''<html><head>
<script type="application/ld+json">
{"@context":"https://schema.org","@type":"NewsArticle","headline":"Gia bac hom nay",
 "datePublished":"2026-09-18T08:18:00+07:00","author":{"@type":"Organization","name":"Lao Dong"}}
</script>
</head><body>...</body></html>'''

with patch("requests.get", return_value=_fake_response(html_jsonld)):
    d2 = _fetch_article_metadata_date("https://vidu.vn/bai-viet-2.htm")
assert d2 == datetime(2026, 9, 18, 8, 18), f"phai doc dung ngay tu JSON-LD datePublished, duoc {d2}"

print("2. Doc dung ngay tu JSON-LD NewsArticle 'datePublished' (schema.org): OK")


# ============================================================
# 3. Khong co field ngay nao trong trang -> None (khong doan bua)
# ============================================================

html_no_date = "<html><head><title>Bai khong co metadata ngay</title></head><body>...</body></html>"
with patch("requests.get", return_value=_fake_response(html_no_date)):
    d3 = _fetch_article_metadata_date("https://vidu.vn/bai-viet-3.htm")
assert d3 is None, f"khong co field ngay nao -> phai None, duoc {d3}"

print("3. Khong co field ngay nao trong trang -> None (khong doan bua): OK")


# ============================================================
# 4. Fetch loi (timeout/bi chan/404...) -> None, KHONG raise ra ngoai pipeline
# ============================================================

with patch("requests.get", side_effect=Exception("Connection timeout")):
    d4 = _fetch_article_metadata_date("https://vidu.vn/bai-loi.htm")
assert d4 is None, f"fetch loi phai tra None an toan, duoc {d4}"

with patch("requests.get", return_value=_fake_response("", status_ok=False)):
    d5 = _fetch_article_metadata_date("https://vidu.vn/bai-404.htm")
assert d5 is None, f"HTTP loi (vd 404) phai tra None an toan, duoc {d5}"

print("4. Fetch loi (timeout/HTTP loi) -> None an toan, khong raise: OK")

print("\n" + "=" * 70)
print("TAT CA UNIT TEST _fetch_article_metadata_date() PASSED (dung HTTP gia lap)")
print("LUU Y: day la tinh nang TUY CHON, MAC DINH TAT (NEWS_FETCH_ARTICLE_METADATA=false).")
print("Test nay xac nhan LOGIC PARSE dung, CHUA xac nhan cac domain THAT trong")
print("configs/news_sources.py co thuc su nhung dung 1 trong 2 dang tren hay khong -")
print("can tu bat thu tren mang that va kiem tra lai truoc khi dung cho luan van.")
print("=" * 70)
