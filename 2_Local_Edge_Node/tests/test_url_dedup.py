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

import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

import nlp_engine.news_verifier as nv
from nlp_engine.search_backends import SearchCandidate

# ============================================================
# 1. _normalize_url_for_dedup() - cac bien the cosmetic cua CUNG 1 URL phai
#    chuan hoa ve CUNG 1 key; URL that su khac nhau thi phai khac key.
# ============================================================

same_article_variants = [
    "https://tuoitre.vn/print/doan-the-thao-viet-nam-du-asiad-2026-co-nha-tai-tro-20260317103708087.htm",
    "https://tuoitre.vn/doan-the-thao-viet-nam-du-asiad-2026-co-nha-tai-tro-20260317103708087.htm",
    "https://www.tuoitre.vn/doan-the-thao-viet-nam-du-asiad-2026-co-nha-tai-tro-20260317103708087.htm/",
]
keys = {nv._normalize_url_for_dedup(u) for u in same_article_variants}
assert len(keys) == 1, f"cac bien the /print/, www., trailing slash cua CUNG 1 bai phai chung 1 key, duoc {keys}"
print("Case 1 (cung 1 bai, khac /print/, www., trailing slash): gop ve 1 key -> OK")

different_articles = [
    "https://tuoitre.vn/doan-the-thao-viet-nam-du-asiad-2026-co-nha-tai-tro-20260317103708087.htm",
    "https://thanhnien.vn/the-thao-viet-nam-san-sang-chinh-phuc-asiad-20-co-them-su-dong-hanh-dac-biet-18526090921202274.htm",
]
keys2 = {nv._normalize_url_for_dedup(u) for u in different_articles}
assert len(keys2) == 2, "2 bai khac nhau (khac domain, khac noi dung) khong duoc gop nham"
print("Case 2 (2 bai that su khac nhau, khac domain): giu rieng 2 key -> OK")


# ============================================================
# 2. _live_search() - dung fake search backend tra ve dung du lieu tai hien
#    tinh huong trong anh chup man hinh nguoi dung gui (2 URL /print/ + thuong
#    cua CUNG 1 bai tuoitre.vn) -> sau fix chi con 1 evidence cho bai do.
# ============================================================

class FakeBackendPrintDuplicate:
    """Mo phong dung tinh huong that: server tra ve ca ban /print/ lan ban
    thuong cho CUNG 1 bai khi search domain tuoitre.vn (vd do server that
    tra ve nhieu URL cho cung noi dung, hoac do goi nhieu bien the cau hoi
    trong che do expand=True)."""

    def search(self, query, site_filter=None, top_n=8):
        if site_filter and "tuoitre.vn" in site_filter:
            return [
                SearchCandidate(
                    url="https://tuoitre.vn/print/doan-the-thao-viet-nam-du-asiad-2026-co-nha-tai-tro-20260317103708087.htm",
                    domain="tuoitre.vn", title="Doan the thao VN du ASIAD (ban in)",
                    snippet="Dai hoi The thao Nguoi khuyet tat chau A 2026 tai Nhat Ban...",
                ),
                SearchCandidate(
                    url="https://tuoitre.vn/doan-the-thao-viet-nam-du-asiad-2026-co-nha-tai-tro-20260317103708087.htm",
                    domain="tuoitre.vn", title="Doan the thao VN du ASIAD",
                    snippet="Dai hoi The thao Nguoi khuyet tat chau A 2026 tai Nhat Ban...",
                ),
            ]
        return []


class FakeDetector:
    """Khong dung trong test nay (chi test retrieve_evidence/_live_search),
    de tren cho du neu match() duoc goi thi khong crash."""
    pass


# Tao 1 NewsVerifier that nhung KHONG qua __init__ day du (tranh phu thuoc
# sqlite that/config that ngoai pham vi dang test) - chi can du thuoc tinh
# ma _live_search()/retrieve_evidence() dung toi.
import nlp_engine.base_verifier as bv

verifier = nv.NewsVerifier.__new__(nv.NewsVerifier)
from configs import news_sources
verifier.news_sources = news_sources
verifier._search_backend = FakeBackendPrintDuplicate()
verifier.top_n_tier12 = 8
verifier.top_n_tier3 = 4

candidates = verifier._live_search("doan the thao viet nam du asiad 2026")
assert len(candidates) == 1, (
    f"2 URL /print/ va thuong cua CUNG 1 bai phai chi con 1 evidence sau fix "
    f"dedup, duoc {len(candidates)}: {[c['url'] for c in candidates]}"
)
print("Case 3 (_live_search voi backend tra ve /print/ + ban thuong): chi con 1 evidence -> OK (fix dung)")

print("\n" + "=" * 60)
print("TAT CA UNIT TEST near-duplicate URL dedup PASSED")
print("=" * 60)
