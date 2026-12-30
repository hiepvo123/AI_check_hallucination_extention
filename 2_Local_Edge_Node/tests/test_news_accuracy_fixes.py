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
Unit test cho 2 sửa lỗi độ chính xác (2026-09-26, lần 2) — phát hiện qua test
tay thật của người dùng trên claim "giá bạc hôm nay" (silver), extension trả
INSUFFICIENT_EVIDENCE dựa trên 2 nguồn tuoitre.vn: 1 bài về GIÁ VÀNG (sai mặt
hàng) và 1 bài về giá bạc nhưng ~8 tháng cũ. WebSearch xác nhận giá thật lúc
đó ($63.82/oz) TRÙNG với claim ban đầu — nghĩa là hệ thống có bằng chứng sai/
cũ nhưng KHÔNG có cơ chế nhận ra điều đó một cách minh bạch.

Kiểm tra:
  1. _commodity_mismatch() phân biệt đúng "giá vàng" vs "giá bạc", KHÔNG bị
     nhầm bởi "huy chương vàng" (thiết kế chủ ý dùng cụm "giá X" thay vì từ
     đơn lẻ — xem docstring _COMMODITY_GROUPS trong news_verifier.py).
  2. NewsVerifier.match() loại đúng evidence sai mặt hàng dù NLI cho điểm cao
     (mô phỏng đúng lỗi NLI cross-encoder nhỏ đã quan sát), tăng đúng
     last_commodity_mismatch_count.
  3. _filter_superseded_evidence() với mốc TUYỆT ĐỐI (now): khi TẤT CẢ
     evidence tìm được đều cũ (tái hiện đúng case "giá bạc" — không có gì
     "mới" để so sánh nội bộ), giờ vẫn bị lọc đúng thay vì được giữ oan.
  4. Test tích hợp end-to-end match()+decide() tái hiện chính xác case người
     dùng gặp: sau khi sửa, hệ thống KHÔNG còn "xác nhận" dựa trên 1 nguồn
     sai mặt hàng + 1 nguồn siêu cũ, mà thành thật báo INSUFFICIENT_EVIDENCE
     với giải trình rõ ràng đã loại bao nhiêu nguồn vì lý do gì.

LƯU Ý QUAN TRỌNG (đọc trước khi mừng): test này chứng minh hệ thống KHÔNG còn
tự tin SAI dựa trên bằng chứng sai/cũ — nó KHÔNG chứng minh hệ thống đã tìm
được bằng chứng ĐÚNG. Muốn thực sự trả lời đúng câu "giá bạc hôm nay bao
nhiêu", còn cần thêm nguồn tài chính chuyên biệt trong configs/news_sources.py
(đã bổ sung cùng đợt — xem thoibaotaichinhvietnam.vn/baodautu.vn/vneconomy.vn/
cafef.vn) để có CƠ HỘI tìm được 1 nguồn vừa đúng mặt hàng vừa đủ mới.
"""
import sys, os
# Đường dẫn TƯƠNG ĐỐI theo vị trí file thật (không phải sandbox cứng) — để
# chạy được trực tiếp trên máy bạn (python3 test_news_accuracy_fixes.py từ
# đúng thư mục nlp_engine).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

import tempfile
from datetime import datetime, timedelta

import nlp_engine.news_verifier as news_verifier
import nlp_engine.detector as detector_module
from nlp_engine.base_verifier import Evidence, MatchResult
from nlp_engine.news_verifier import NewsVerifier, _commodity_mismatch


# ============================================================
# 1. _commodity_mismatch() — pure function
# ============================================================

assert _commodity_mismatch(
    "Giá bạc hôm nay dao động quanh 63.82 USD/ounce",
    "Giá vàng thế giới hôm nay lập đỉnh mới, vượt 4300 USD/ounce"
) is True, "phai phat hien MISMATCH: claim ve BAC, evidence ve VANG"

assert _commodity_mismatch(
    "Giá bạc hôm nay dao động quanh 63.82 USD/ounce",
    "Giá bạc trong nước hôm nay giảm nhẹ, còn khoảng 63 USD/ounce"
) is False, "CUNG mat hang (bac vs bac) -> khong duoc coi la mismatch"

# Thiet ke chu y: "huy chuong vang" KHONG duoc tinh la nhac toi mat hang "vang"
# (chi cac cum gan voi GIA CA moi tinh) -> khong bi chan oan.
assert _commodity_mismatch(
    "Giá bạc hôm nay ra sao",
    "Đội tuyển Việt Nam giành huy chương vàng tại SEA Games 33"
) is False, "'huy chuong vang' (the thao) KHONG duoc coi la mat hang 'vang' -> khong mismatch oan"

# Khong ben nao nhac toi mat hang nao trong danh sach -> khong du can cu -> False
assert _commodity_mismatch(
    "Việt Nam vô địch AFF Cup 2026", "Đội tuyển thắng 2-1 trong trận chung kết"
) is False

print("1. _commodity_mismatch() phan biet dung mat hang, khong bi 'huy chuong vang' danh lua: OK")


# ============================================================
# 2. NewsVerifier.match() — loai dung evidence sai mat hang du NLI diem cao
#    (dung FakeDetector de mo phong dung loi NLI cross-encoder nho da quan sat:
#    cho ENTAILMENT diem cao ngay ca voi bai SAI mat hang)
# ============================================================

class _FakeDetector:
    """Mo phong HallucinationDetector — luon tra ENTAILMENT diem cao cho MOI
    cap, dung de test rieng logic commodity_mismatch (tach bach khoi hanh vi
    NLI that, giong FakeNLIModel trong test_domain_router.py)."""
    def detect_batch(self, pairs):
        return [{"label": "ENTAILMENT", "score": 0.9, "is_hallucination": False,
                  "contradiction_score": 0.05} for _ in pairs]


_ORIGINAL_DETECTOR_CLASS = detector_module.HallucinationDetector
detector_module.HallucinationDetector = _FakeDetector

tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
nv = NewsVerifier(tmp_db)
nv.relevance_threshold = 0.6

ev_gold = Evidence(text="Giá vàng thế giới hôm nay lập đỉnh mới, vượt 4300 USD/ounce",
                    source_url="https://tuoitre.vn/gia-vang-1.htm", tier=2, origin="news_search",
                    domain_name="tuoitre.vn", published_at=datetime(2026, 9, 26))
ev_silver = Evidence(text="Giá bạc trong nước hôm nay đạt khoảng 63.82 USD/ounce",
                      source_url="https://tuoitre.vn/gia-bac-2.htm", tier=2, origin="news_search",
                      domain_name="tuoitre.vn", published_at=datetime(2026, 9, 26))

matches = nv.match("Giá bạc hôm nay là bao nhiêu", [ev_gold, ev_silver])

assert len(matches) == 1, f"phai loai dung 1 nguon sai mat hang (vang), chi con lai 1 (bac), duoc {len(matches)}"
assert matches[0].evidence.domain_name == "tuoitre.vn" and "bạc" in matches[0].evidence.text
assert nv.last_commodity_mismatch_count == 1, f"phai dem dung 1 nguon bi loai vi sai mat hang, duoc {nv.last_commodity_mismatch_count}"

gold_candidate = next(c for c in nv.last_candidates if "vàng" in c["text"])
assert gold_candidate["commodity_mismatch"] is True
assert gold_candidate["passed_threshold"] is False, "du NLI diem 0.9 (>= threshold) van phai bao passed_threshold=False vi sai mat hang"

print("2. NewsVerifier.match() loai dung evidence sai mat hang du NLI diem cao (0.9), dem dung so luong: OK")


# ============================================================
# 3. _filter_superseded_evidence() voi moc TUYET DOI — tat ca evidence tim
#    duoc deu cu (khong co gi "moi" de so sanh noi bo, dung case that)
# ============================================================

NOW = datetime(2026, 9, 26, 12, 0)  # co dinh de test khong phu thuoc dong ho he thong that
old_a = MatchResult(
    evidence=Evidence(text="...", source_url="https://tuoitre.vn/a.htm", tier=2, origin="news_search",
                       domain_name="tuoitre.vn", published_at=NOW - timedelta(days=240, hours=1)),
    nli_label="ENTAILMENT", nli_score=0.9, relevance_score=0.9,
)
old_b = MatchResult(
    evidence=Evidence(text="...", source_url="https://tuoitre.vn/b.htm", tier=2, origin="news_search",
                       domain_name="tuoitre.vn", published_at=NOW - timedelta(days=239)),
    nli_label="ENTAILMENT", nli_score=0.85, relevance_score=0.85,
)

# Voi logic CU (chi so noi bo): cutoff = newest_trong_tap(old_b) - 24h = van la
# ~239 ngay TRUOC now -> old_b (chinh no la "moi nhat") KHONG BAO GIO bi loai,
# du thuc te no da 239 ngay cu so voi HOM NAY -> day chinh la lo hong da phat hien.
filtered = nv._filter_superseded_evidence([old_a, old_b], now=NOW)
assert filtered == [], (
    f"CA 2 nguon deu ~8 thang cu so voi NOW -> phai bi loai HET boi moc TUYET DOI, "
    f"con lai {len(filtered)}"
)
assert nv.last_superseded_count == 2, f"phai dem dung 2 nguon bi loai, duoc {nv.last_superseded_count}"

# Doi chung: neu co 1 nguon THAT SU moi (trong 24h gan NOW) thi van duoc giu,
# hanh vi tot cua ban dau (muc 2/3 trong test_temporal_validity_news.py) khong doi.
fresh = MatchResult(
    evidence=Evidence(text="...", source_url="https://tuoitre.vn/c.htm", tier=2, origin="news_search",
                       domain_name="tuoitre.vn", published_at=NOW - timedelta(hours=2)),
    nli_label="ENTAILMENT", nli_score=0.9, relevance_score=0.9,
)
filtered2 = nv._filter_superseded_evidence([old_a, old_b, fresh], now=NOW)
assert filtered2 == [fresh], f"nguon THAT SU moi phai duoc giu, cac nguon cu van bi loai, duoc {filtered2}"
assert nv.last_superseded_count == 2

print("3. _filter_superseded_evidence() voi moc TUYET DOI loai dung khi TOAN BO evidence deu cu: OK")


# ============================================================
# 4. Tich hop end-to-end: match() + decide() tai hien DUNG case nguoi dung
#    gap (claim "gia bac hom nay", 1 nguon sai mat hang + 1 nguon dung mat
#    hang nhung sieu cu) -> phai thanh that INSUFFICIENT_EVIDENCE, KHONG con
#    "xac nhan" dua tren bang chung sai/cu.
# ============================================================

nv2 = NewsVerifier(tempfile.NamedTemporaryFile(suffix=".db", delete=False).name)
nv2.relevance_threshold = 0.6
nv2.min_independent_src = 2

ev_gold_fresh_wrong_commodity = Evidence(
    text="Giá vàng thế giới hôm nay lập đỉnh mới, vượt 4300 USD/ounce",
    source_url="https://tuoitre.vn/gia-vang-hom-nay.htm", tier=2, origin="news_search",
    domain_name="tuoitre.vn", published_at=NOW,
)
ev_silver_stale = Evidence(
    text="Giá bạc trong nước hôm nay ở mức 63.82 USD/ounce",
    source_url="https://tuoitre.vn/gia-bac-cu.htm", tier=2, origin="news_search",
    domain_name="tuoitre.vn", published_at=NOW - timedelta(days=240),
)

matches2 = nv2.match("Giá bạc hôm nay là bao nhiêu", [ev_gold_fresh_wrong_commodity, ev_silver_stale])
assert len(matches2) == 1, "nguon vang phai bi loai o buoc match() vi sai mat hang"
assert nv2.last_commodity_mismatch_count == 1

# decide() dung datetime.now() that (khong truyen now) - vi ev_silver_stale da
# ~240 ngay cu, dam bao van bi loai boi moc tuyet doi bat ke ngay chay test that
# la ngay nao (240 ngay >> 24h nguong).
result = nv2.decide("Giá bạc hôm nay là bao nhiêu", matches2)

assert result.verdict == "INSUFFICIENT_EVIDENCE", (
    f"sau khi loai ca nguon sai mat hang (match()) lan nguon con lai qua cu "
    f"(decide()), KHONG duoc con bang chung nao de 'xac nhan' -> phai la "
    f"INSUFFICIENT_EVIDENCE, duoc {result.verdict}"
)
assert nv2.last_superseded_count == 1, "nguon bac con lai (240 ngay cu) phai bi loai boi moc tuyet doi trong decide()"
assert "BIẾN ĐỘNG" in result.explanation
assert "Kiểm tra mặt hàng" in result.explanation and "1 nguồn" in result.explanation

print("4. End-to-end (match+decide) tai hien dung case that: he thong gio THANH THAT bao")
print("   INSUFFICIENT_EVIDENCE thay vi ngam an dua tren nguon sai mat hang/qua cu: OK")

detector_module.HallucinationDetector = _ORIGINAL_DETECTOR_CLASS  # don dep, tranh anh huong test khac

print("\n" + "=" * 70)
print("TAT CA UNIT TEST 2 sua loi do chinh xac (commodity + absolute staleness) PASSED")
print("LUU Y: _COMMODITY_GROUPS moi phu 6 mat hang pho bien nhat, CHUA day du; va")
print("moc tuyet doi 24h van la so KHOI DIEM (NEWS_VOLATILE_STALE_HOURS, config.py),")
print("CAN validate bang du lieu that truoc khi dung chinh thuc cho luan van.")
print("=" * 70)



def test_opening_hours_need_matching_evidence():
    from nlp_engine.news_contrast import claims_news_contradiction, has_unsubstantiated_numbers

    claim = "Bến xe An Phúc đổi giờ mở cửa thành 6 giờ sáng."
    assert claims_news_contradiction(
        "Bản tin về bến xe An Phúc nói giờ mở cửa mới là 8 giờ sáng.", claim
    ) is True
    assert has_unsubstantiated_numbers(
        "Bến xe An Phúc đổi giờ mở cửa và công bố lịch trình.", claim
    )
    assert not has_unsubstantiated_numbers(
        "Bến xe An Phúc thông báo giờ mở cửa mới là 6 giờ sáng.", claim
    )
