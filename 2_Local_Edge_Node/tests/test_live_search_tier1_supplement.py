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
Unit test cho lượt tìm BỔ SUNG chỉ-Tier-1 trong _live_search() (2026-09-26,
lần 4) — xem docstring module đầu news_verifier.py, mục 6.

Bối cảnh THẬT (ảnh chụp màn hình người dùng gửi): claim dài về "luật mới nhất
về an toàn giao thông" ra INSUFFICIENT_EVIDENCE 0%, và nguồn Tier 1 đúng chủ
đề tuyệt đối "mps.gov.vn" (Bộ Công an, đã có sẵn trong TIER_1_DOMAINS) KHÔNG
hề xuất hiện trong candidate list — trong khi DuckDuckGoSearchBackend chỉ cho
mỗi domain 1 "suất" kết quả (per_domain_n=1 khi top_n=8 và ~37 domain Tier1+2
gộp chung 1 query) dùng NGUYÊN VĂN claim dài, nên nếu bài đúng không phải
top-1 cho query dài đó ở đúng domain đó, nó bị bỏ lỡ.

Test này dùng 1 FakeSearchBackend GHI LẠI mọi lời gọi search() (không gọi
mạng thật) để xác nhận:
  1. Claim DÀI (>8 từ), lượt đầu (expand=False): có thêm 1 lời gọi BỔ SUNG
     dùng biến thể câu hỏi RÚT GỌN, CHỈ với site_filter=TIER_1_DOMAINS.
  2. Candidate CHỈ được backend trả về ở lời gọi bổ sung đó (mô phỏng đúng
     tình huống thật: mps.gov.vn chỉ "lộ diện" khi query ngắn) VẪN xuất hiện
     trong kết quả cuối cùng của _live_search().
  3. Claim NGẮN (<=8 từ), lượt đầu: KHÔNG có lời gọi bổ sung nào (giữ nguyên
     hành vi cũ, không tốn thêm request cho các claim vốn đã ngắn/khớp tốt).
  4. expand=True (đã tự chạy _query_variants() cho MỌI domain rồi): KHÔNG có
     thêm lời gọi bổ sung nào ngoài hành vi cũ (tránh trùng lặp dư thừa).
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

import tempfile

from nlp_engine.news_verifier import NewsVerifier
from nlp_engine.search_backends import SearchCandidate
from configs.news_sources import TIER_1_DOMAINS, tier1_and_2_domains, TIER_3_DOMAINS

LONG_CLAIM = "luật mới nhất về an toàn giao thông mà nhà nước Việt Nam đã đề ra là gì"
SHORT_CLAIM = "giá vàng hôm nay"

assert len(LONG_CLAIM.split()) > 8, "claim test phai dai hon 8 tu de kich hoat luot bo sung"
assert len(SHORT_CLAIM.split()) <= 8, "claim test phai ngan de KHONG kich hoat luot bo sung"


class FakeSearchBackend:
    """Ghi lai moi loi goi search(query, site_filter, top_n) - KHONG goi mang that."""

    def __init__(self, mps_only_on_short_tier1=True):
        self.calls = []
        self.mps_only_on_short_tier1 = mps_only_on_short_tier1

    def search(self, query, site_filter=None, top_n=8):
        self.calls.append({"query": query, "site_filter": list(site_filter or []), "top_n": top_n})
        # Mo phong dung tinh huong that: candidate "mps.gov.vn" CHI xuat hien
        # khi query la BIEN THE NGAN va site_filter la dung TIER_1_DOMAINS
        # (khong phai tier1_and_2_domains() gop chung) - giong cach
        # per_domain_n=1 lam mat no o loi goi query dai/gop chung Tier 1+2.
        is_short_tier1_call = (
            query != LONG_CLAIM
            and site_filter == list(TIER_1_DOMAINS)
        )
        if self.mps_only_on_short_tier1 and is_short_tier1_call:
            return [SearchCandidate(
                url="https://mps.gov.vn/chinh-sach-phap-luat/bai-viet/mot-so-diem-moi-cua-luat-trat-tu-an-toan-giao-thong-duong-bo-2024-d1-t1495",
                domain="mps.gov.vn",
                title="Một số điểm mới của Luật Trật tự, an toàn giao thông đường bộ 2024",
                snippet="Bộ Công an giới thiệu một số điểm mới...",
            )]
        return []


def _make_verifier(fake_backend):
    tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    v = NewsVerifier(db_path=tmp_db)
    v._search_backend = fake_backend  # bo qua get_search_backend() / config that
    return v


# ============================================================
# 1 + 2. Claim DAI, lot dau (expand=False): co loi goi bo sung CHI Tier 1,
#         va candidate mps.gov.vn (chi tra ve o loi goi do) co trong ket qua.
# ============================================================

backend = FakeSearchBackend()
v = _make_verifier(backend)
results = v._live_search(LONG_CLAIM, expand=False)

tier1_only_calls = [c for c in backend.calls if c["site_filter"] == list(TIER_1_DOMAINS)]
assert len(tier1_only_calls) == 1, (
    f"phai co DUNG 1 loi goi bo sung voi site_filter=TIER_1_DOMAINS rieng, "
    f"duoc {len(tier1_only_calls)} (tat ca loi goi: {backend.calls})"
)
assert tier1_only_calls[0]["query"] != LONG_CLAIM, (
    "loi goi bo sung phai dung BIEN THE NGAN, khong phai nguyen van claim dai"
)
assert len(tier1_only_calls[0]["query"].split()) <= 8, "bien the ngan phai <= 8 tu (dung _query_variants())"

result_urls = [r["url"] for r in results]
assert any("mps.gov.vn" in u for u in result_urls), (
    f"candidate mps.gov.vn (chi tra ve o loi goi bo sung) phai co mat trong "
    f"ket qua cuoi cung cua _live_search(), duoc URLs: {result_urls}"
)

print("1+2. Claim dai, lot dau: co loi goi bo sung Tier-1-only bang query ngan, "
      "va candidate mps.gov.vn duoc giu lai trong ket qua: OK")


# ============================================================
# 3. Claim NGAN (<=8 tu), lot dau: KHONG co loi goi bo sung nao.
# ============================================================

backend2 = FakeSearchBackend()
v2 = _make_verifier(backend2)
v2._live_search(SHORT_CLAIM, expand=False)

tier1_only_calls2 = [c for c in backend2.calls if c["site_filter"] == list(TIER_1_DOMAINS)]
assert len(tier1_only_calls2) == 0, (
    f"claim ngan (<=8 tu) KHONG duoc kich hoat loi goi bo sung (tranh ton request "
    f"khong can thiet) - duoc {len(tier1_only_calls2)} loi goi thua: {tier1_only_calls2}"
)

print("3. Claim ngan (<=8 tu): KHONG co loi goi bo sung (giu nguyen hanh vi cu): OK")


# ============================================================
# 4. expand=True: KHONG co them loi goi bo sung ngoai hanh vi cu
#    (_query_variants() da tu chay cho MOI domain roi qua vong lap `queries`).
# ============================================================

backend3 = FakeSearchBackend()
v3 = _make_verifier(backend3)
v3._live_search(LONG_CLAIM, expand=True)

# Hanh vi CU (khong doi): voi expand=True, queries = _query_variants(claim) = [full, short]
# -> vong lap `for q in queries` da tu chay CA HAI query cho tier1_and_2_domains()
# (va TIER_3_DOMAINS neu co) - tong so loi goi phai la 2 (queries) x (1 hoac 2 site_filter).
expected_call_count = 2 * (2 if TIER_3_DOMAINS else 1)
assert len(backend3.calls) == expected_call_count, (
    f"expand=True KHONG duoc kich hoat them loi goi bo sung ngoai vong lap `queries` "
    f"co san (da tu bao gom ca query ngan roi) - ky vong {expected_call_count} loi goi, "
    f"duoc {len(backend3.calls)}: {backend3.calls}"
)
# Va khong co loi goi nao rieng CHI voi TIER_1_DOMAINS (vi da nam trong
# tier1_and_2_domains() cua vong lap chinh roi, khong can lap lai).
tier1_only_calls3 = [c for c in backend3.calls if c["site_filter"] == list(TIER_1_DOMAINS)]
assert len(tier1_only_calls3) == 0, (
    "expand=True khong duoc co loi goi rieng CHI-Tier-1 (da nam trong "
    "tier1_and_2_domains() cua vong lap _query_variants() chinh roi)"
)

print("4. expand=True: khong co loi goi bo sung thua ngoai hanh vi cu: OK")

print("\n" + "=" * 70)
print("TAT CA UNIT TEST luot tim bo sung Tier-1-only trong _live_search() PASSED")
print("LUU Y: day la DIEM KHOI DAU - CHUA do luong that xem doi sang query ngan")
print("co thuc su tang recall Tier 1 ma khong tang nhieu (query ngan mo ho hon)")
print("hay khong. Can tu test them voi nhieu claim that (dac biet claim ve luat/")
print("chinh sach - noi Tier 1 quan trong nhat) truoc khi dung so lieu chinh")
print("thuc cho luan van.")
print("=" * 70)
