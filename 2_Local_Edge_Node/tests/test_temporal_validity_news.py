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
Unit test cho trục Temporal Validity vừa nối vào news_verifier.py thật
(2026-09-26) — tái hiện đúng case người dùng gặp phải khi test tay claim
"giá vàng hôm nay" trên extension (bài cũ 25/2/2026, 12/6/2026 bị tính lẫn
vào cùng bài mới 26/9/2026), để xác nhận:
  1. classify_volatility() xếp đúng loại claim thời sự-biến động vs ổn định.
  2. _extract_published_at() trích đúng ngày từ URL/title THẬT lấy từ ảnh
     chụp màn hình người dùng gửi (không phải dữ liệu tự bịa).
  3. _filter_superseded_evidence() loại đúng evidence cũ, GIỮ NGUYÊN evidence
     không trích được ngày.
  4. decide(claim, matches) cho claim VOLATILE thật sự khác đi (không còn bị
     kéo về CONTESTED bởi bài cũ) so với cùng bộ evidence nhưng claim STABLE
     (hành vi cũ, không đổi) — đây là bằng chứng trực tiếp cho việc sửa lỗi.
"""
import sys, os
# CẬP NHẬT 2026-09-26: đổi từ đường dẫn sandbox cứng (/tmp/repo_simN/...) sang
# đường dẫn TƯƠNG ĐỐI theo vị trí file thật — để chạy được trực tiếp trên máy
# bạn (python3 test_temporal_validity_news.py từ đúng thư mục nlp_engine),
# không chỉ trong sandbox kiểm thử nội bộ lúc phát triển.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

import tempfile
from datetime import datetime, timezone

import nlp_engine.temporal_validity as tv
import nlp_engine.news_verifier as news_verifier
from nlp_engine.base_verifier import Evidence, MatchResult
from nlp_engine.news_verifier import NewsVerifier, _extract_published_at


# ============================================================
# 1. classify_volatility()
# ============================================================

assert tv.classify_volatility("Giá vàng hôm nay dao động quanh 4.285 USD/ounce") == tv.Volatility.VOLATILE
assert tv.classify_volatility("Tỷ số trận đấu tối qua là 2-1") == tv.Volatility.VOLATILE
assert tv.classify_volatility("GDP quý I/2026 của Việt Nam ước tăng 7,83% so với cùng kỳ") == tv.Volatility.STABLE
assert tv.classify_volatility("Định lý Pytago phát biểu rằng bình phương cạnh huyền...") == tv.Volatility.STABLE

print("1. classify_volatility() phan loai dung STABLE/VOLATILE: OK")


# ============================================================
# 2. _extract_published_at() — dung DUNG URL/title THAT tu anh chup nguoi
#    dung gui (khong bia du lieu)
# ============================================================

dantri_url = ("https://dantri.com.vn/kinh-doanh/gia-vang-dao-chieu-lay-lai-moc-4200-"
              "usdounce-20260612054757791.htm")
d1 = _extract_published_at(dantri_url, "", None)
assert d1 == datetime(2026, 6, 12), f"phai trich duoc 2026-06-12 tu URL dantri, duoc {d1}"

vnexpress_title = ("Giá vàng hôm nay ngày 25/2: Giá vàng thế giới tăng trở lại VnExpress - "
                    "Bao tieng Viet nhieu nguoi xem nhat Thứ tư, 25/2/2026.")
d2 = _extract_published_at("https://vnexpress.net/gia-vang-the-gioi-tang-tro-lai-5043775.html",
                            vnexpress_title, None)
assert d2 == datetime(2026, 2, 25), f"phai trich duoc 2026-02-25 tu title vnexpress, duoc {d2}"

# URL/title khong co pattern ngay nao -> None (khong doan bua)
d3 = _extract_published_at("https://laodong.vn/tien-te-dau-tu/gia-vang-the-gioi-dao-chieu-1763291.ldo",
                            "Giá vàng thế giới đảo chiều hồi phục sau cú giảm sâu", None)
assert d3 is None, f"khong co pattern ngay nao thi phai None, duoc {d3}"

# backend_value (field ngay do chinh search API tra ve) duoc UU TIEN hon heuristic
d4 = _extract_published_at(dantri_url, "", "2026-09-26T08:00:00Z")
assert d4 == datetime(2026, 9, 26, 15, 0), (
    f"phai uu tien backend_value (doi UTC sang gio Viet Nam), duoc {d4}"
)

print("2. _extract_published_at() trich dung ngay tu URL/title THAT + uu tien backend_value: OK")


# ============================================================
# 3 & 4. NewsVerifier._filter_superseded_evidence() + decide() —
#    tai hien MINI case that cua nguoi dung: 1 nguon MOI (hom nay, 26/9,
#    ENTAILMENT ~4285 USD) + 2 nguon CU (25/2 va 12/6, CONTRADICTION vi noi
#    gia khac) + 1 nguon KHONG trich duoc ngay (van la ENTAILMENT).
# ============================================================

tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
nv = NewsVerifier(tmp_db)
nv.consensus_threshold = 1.0  # ha thap de vi du gon (khong doi gi ban chat dang test)
nv.min_independent_src = 2

def _ev(domain, tier, published_at):
    return Evidence(text="...", source_url=f"https://{domain}/x", tier=tier,
                     origin="news_search", domain_name=domain, published_at=published_at)

fresh_entail = MatchResult(evidence=_ev("laodong.vn", 2, datetime(2026, 9, 26, 7, 0)),
                            nli_label="ENTAILMENT", nli_score=0.9, relevance_score=0.9)
fresh_entail_2 = MatchResult(evidence=_ev("dantri.com.vn", 2, datetime(2026, 9, 26, 6, 30)),
                              nli_label="ENTAILMENT", nli_score=0.85, relevance_score=0.85)
stale_contra_feb = MatchResult(evidence=_ev("vnexpress.net", 2, datetime(2026, 2, 25)),
                                nli_label="CONTRADICTION", nli_score=0.7, relevance_score=0.7)
stale_contra_jun = MatchResult(evidence=_ev("dantri.com.vn", 2, datetime(2026, 6, 12)),
                                nli_label="CONTRADICTION", nli_score=0.65, relevance_score=0.65)
no_date_entail = MatchResult(evidence=_ev("baochinhphu.vn", 1, None),
                              nli_label="ENTAILMENT", nli_score=0.8, relevance_score=0.8)

all_matches = [fresh_entail, fresh_entail_2, stale_contra_feb, stale_contra_jun, no_date_entail]

# CAP NHAT (2026-10-01, lan 5): "moc thoi gian hien tai" PHAI duoc co dinh
# tuong minh, KHONG duoc de _filter_superseded_evidence()/decide() tu dong
# dung datetime.now() THAT cua he thong. Ly do: cac evidence "moi" o tren
# hardcode ngay 26/9/2026 - neu khong co FIXED_NOW, test nay se TU DONG FAIL
# vao bat ky ngay nao sau 27/9/2026 (evidence "moi" hoa thanh "cu hon 24h" so
# voi dong ho THAT), du decide()/_filter_superseded_evidence() khong he co loi
# logic gi - day la loi THIET KE TEST (thieu dong bang thoi gian), da gap phai
# that khi chay tren may that (ngay he thong da sang 2026-10-01). Dung cung
# pattern FIXED NOW da dung o test_news_accuracy_fixes_v2.py.
FIXED_NOW = datetime(2026, 9, 26, 10, 0)  # sau ca 2 nguon "moi" (7:00 va 6:30) cung ngay

# --- 3a. _filter_superseded_evidence() truc tiep ---
filtered = nv._filter_superseded_evidence(all_matches, now=FIXED_NOW)
assert stale_contra_feb not in filtered, "nguon 25/2 (qua cu so voi 26/9) phai bi loai"
assert stale_contra_jun not in filtered, "nguon 12/6 (qua cu so voi 26/9) phai bi loai"
assert fresh_entail in filtered and fresh_entail_2 in filtered, "nguon moi (26/9) phai duoc giu"
assert no_date_entail in filtered, "nguon KHONG co ngay phai duoc GIU NGUYEN (khong du can cu de loai)"
assert nv.last_superseded_count == 2, f"phai dem dung 2 nguon bi loai, duoc {nv.last_superseded_count}"

print("3. _filter_superseded_evidence() loai dung nguon cu, giu nguon khong co ngay: OK")

# --- 4a. decide() voi claim VOLATILE ("gia vang HOM NAY") -> khong con bi keo
#     ve CONTESTED boi 2 nguon cu (da bi loai) ---
result_volatile = nv.decide("Giá vàng hôm nay dao động quanh 4.285 USD/ounce", all_matches, now=FIXED_NOW)
assert result_volatile.verdict != "CONTESTED", (
    f"claim VOLATILE: sau khi loai nguon cu, KHONG duoc con la CONTESTED, duoc {result_volatile.verdict}"
)
assert nv.last_superseded_count == 2
assert "BIẾN ĐỘNG" in result_volatile.explanation and "2 nguồn" in result_volatile.explanation

# --- 4b. CUNG BO evidence nay, nhung claim STABLE (khong co tu khoa bien dong)
#     -> HANH VI CU khong doi: 2 nguon cu van duoc tinh la "mau thuan that",
#     ra CONTESTED (dung tinh chinh xac la van de nguoi dung gap phai TRUOC
#     khi co ban va nay - chung minh ro rang before/after) ---
result_stable_wording = nv.decide("Giá vàng thế giới ở mức 4.285 USD/ounce", all_matches, now=FIXED_NOW)
assert result_stable_wording.verdict == "CONTESTED", (
    f"claim STABLE (khong co tu khoa bien dong) phai GIU HANH VI CU (khong loc gi ca) -> CONTESTED, "
    f"duoc {result_stable_wording.verdict}"
)
assert nv.last_superseded_count == 0, "claim STABLE khong duoc loc gi (hanh vi cu, khong doi)"

print("4. decide(): claim VOLATILE thoat CONTESTED sau khi loc nguon cu; claim STABLE giu HANH VI CU: OK")

os.unlink(tmp_db)

print("\n" + "=" * 70)
print("TAT CA UNIT TEST Temporal Validity (news_verifier.py) PASSED")
print("LUU Y: _extract_published_at() la heuristic THO (URL/title pattern),")
print("CHUA kiem chung tren mau lon - va NEWS_VOLATILE_STALE_HOURS=24h la so")
print("KHOI DIEM. Ca hai CAN duoc do/hieu chinh bang du lieu that truoc khi")
print("dung so lieu chinh thuc cho luan van (giong moi nguong khac trong he thong).")
print("=" * 70)
