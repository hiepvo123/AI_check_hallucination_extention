import sys, os
sys.path.insert(0, "/tmp/repo_sim2/FL_basic/2_Local_Edge_Node")
sys.path.insert(0, "/tmp/repo_sim2/FL_basic")

import numpy as np

import nlp_engine.domain_router as domain_router
import configs.config as config


# ============================================================
# 1. v1 (_classify_keyword) — GIU NGUYEN 100%, test lai de dam bao khong
#    regression khi tach ham/them dispatcher classify() moi.
# ============================================================

assert domain_router._classify_keyword("Giá vàng hôm nay tăng mạnh") == "news"
assert domain_router._classify_keyword("Định lý Pytago là gì?") == "textbook"
assert domain_router._classify_keyword("Tôi thích ăn phở") == "other"
# hoa diem (co ca 2 loai tu khoa) -> uu tien textbook (dung chinh sach cu)
tie_claim = "Hôm nay thầy giảng công thức mới trong sách giáo khoa"
# claim nay co the co 1 tu khoa news ("hom nay") va vai tu khoa textbook
# ("cong thuc", "sach giao khoa") -> textbook_score > news_score -> textbook
assert domain_router._classify_keyword(tie_claim) == "textbook"

print("v1 (_classify_keyword) khong bi regression: OK")


# ============================================================
# 2. v2 (_classify_embedding) — test LOGIC dinh tuyen (argmax, threshold,
#    tie-break, year-boost) bang embedding GIA LAP CO KIEM SOAT, khong phu
#    thuoc chat luong model that (khong the co model that trong sandbox nay).
# ============================================================

# Moi anchor trong 1 domain deu tro ve CUNG 1 vector (don gian hoa kiem soat,
# vi _classify_embedding dung MAX similarity trong domain, khong phai trung
# binh - nen cac anchor giong het nhau khong lam sai lech logic dang test).
NEWS_VEC = np.array([1.0, 0.0, 0.0])
BOOK_VEC = np.array([0.0, 1.0, 0.0])

FAKE_MAP = {}
for s in domain_router.NEWS_ANCHOR_SENTENCES:
    FAKE_MAP[s] = NEWS_VEC
for s in domain_router.TEXTBOOK_ANCHOR_SENTENCES:
    FAKE_MAP[s] = BOOK_VEC

CLAIM_NEWS_STRONG = "__claim_news_strong__"
CLAIM_BOOK_STRONG = "__claim_book_strong__"
CLAIM_UNRELATED = "__claim_unrelated__"
CLAIM_TIE = "__claim_tie__"
CLAIM_BORDERLINE_NEWS_NO_YEAR = "__claim_borderline_no_year__"
CLAIM_BORDERLINE_NEWS_WITH_YEAR = "sự kiện này diễn ra vào năm 2026"

FAKE_MAP[CLAIM_NEWS_STRONG] = np.array([0.9, 0.1, 0.0])
FAKE_MAP[CLAIM_BOOK_STRONG] = np.array([0.1, 0.9, 0.0])
FAKE_MAP[CLAIM_UNRELATED] = np.array([0.0, 0.0, 1.0])
FAKE_MAP[CLAIM_TIE] = np.array([0.5, 0.5, 0.0])
# vector nay cho news_sim = cos voi NEWS_VEC ~ 0.30 (duoi threshold 0.35 mac
# dinh) -> phai la "other" NEU khong co year boost
FAKE_MAP[CLAIM_BORDERLINE_NEWS_NO_YEAR] = np.array([0.30, 0.0, 0.95393920])
# claim co nam 2026 -> _YEAR_PATTERN khop -> cong DOMAIN_ROUTER_YEAR_BOOST vao
# news_sim; dung LAI vector giong CLAIM_BORDERLINE_NEWS_NO_YEAR de so sanh
FAKE_MAP[CLAIM_BORDERLINE_NEWS_WITH_YEAR] = FAKE_MAP[CLAIM_BORDERLINE_NEWS_NO_YEAR]


def fake_embed(text):
    return FAKE_MAP[text]


def fake_load_embed_model():
    pass  # khong can lam gi trong test


# Monkeypatch dung vi _classify_embedding import LAZY (trong than ham) tu
# nlp_engine.retriever va configs.config moi lan goi -> gan lai thuoc tinh
# module la du, khong can patch object nao khac.
import nlp_engine.retriever as retriever
retriever._get_embedding = fake_embed
retriever._load_embed_model = fake_load_embed_model

config.DOMAIN_ROUTER_SIMILARITY_THRESHOLD = 0.35
config.DOMAIN_ROUTER_YEAR_BOOST = 0.1

domain_router.reset_anchor_cache()

assert domain_router._classify_embedding(CLAIM_NEWS_STRONG) == "news", \
    "claim khop manh voi anchor news phai ra 'news'"
assert domain_router.last_router_debug["mode"] == "embedding"
assert domain_router.last_router_debug["news_similarity"] > domain_router.last_router_debug["textbook_similarity"]

assert domain_router._classify_embedding(CLAIM_BOOK_STRONG) == "textbook", \
    "claim khop manh voi anchor textbook phai ra 'textbook'"

assert domain_router._classify_embedding(CLAIM_UNRELATED) == "other", \
    "claim khong lien quan (vector truc giao voi ca 2 domain) phai ra 'other'"

assert domain_router._classify_embedding(CLAIM_TIE) == "textbook", \
    "hoa diem giua news/textbook phai uu tien textbook (dung chinh sach tie-break cu)"

print("v2 (_classify_embedding) - argmax/threshold/tie-break co ban: OK")

# --- Year boost: cung 1 vector, chi khac co/khong co nam trong text ---
domain_router.reset_anchor_cache()
result_no_year = domain_router._classify_embedding(CLAIM_BORDERLINE_NEWS_NO_YEAR)
sim_no_year = domain_router.last_router_debug["news_similarity"]
year_boost_no = domain_router.last_router_debug["year_boost_applied"]

domain_router.reset_anchor_cache()
result_with_year = domain_router._classify_embedding(CLAIM_BORDERLINE_NEWS_WITH_YEAR, current_year=2026)
sim_with_year = domain_router.last_router_debug["news_similarity"]
year_boost_yes = domain_router.last_router_debug["year_boost_applied"]

assert result_no_year == "other", (
    f"claim bien gioi KHONG co nam phai duoi threshold -> 'other', duoc {result_no_year} "
    f"(news_sim={sim_no_year})"
)
assert year_boost_no is False

assert abs(sim_with_year - (sim_no_year + config.DOMAIN_ROUTER_YEAR_BOOST)) < 1e-6, (
    "year boost phai duoc CONG THEM dung DOMAIN_ROUTER_YEAR_BOOST vao news_sim"
)
assert result_with_year == "news", (
    f"claim bien gioi CO nam 2026 phai duoc year-boost day qua threshold -> 'news', duoc {result_with_year}"
)
assert year_boost_yes is True

print("v2 - year boost day claim bien gioi tu 'other' sang 'news': OK")


# ============================================================
# 3. Dispatcher classify() - chon dung v1/v2 theo DOMAIN_ROUTER_MODE, khong
#    can sua code (chi doi client_config.txt).
# ============================================================

domain_router.reset_anchor_cache()
config.DOMAIN_ROUTER_MODE = "keyword"
assert domain_router.classify("Giá vàng hôm nay tăng mạnh") == domain_router._classify_keyword("Giá vàng hôm nay tăng mạnh")

config.DOMAIN_ROUTER_MODE = "embedding"
domain_router.reset_anchor_cache()
assert domain_router.classify(CLAIM_NEWS_STRONG) == "news"

print("classify() dispatch dung theo DOMAIN_ROUTER_MODE: OK")

print("\n" + "=" * 60)
print("TAT CA UNIT TEST domain_router v2 (embedding-based) PASSED")
print("LUU Y: cac test tren dung embedding GIA LAP de kiem tra LOGIC dinh")
print("tuyen (argmax/threshold/tie-break/year-boost), KHONG kiem tra chat")
print("luong ngu nghia that. Can tu chay lai vai claim that tren may (model")
print("sentence-transformers that) va tinh chinh DOMAIN_ROUTER_SIMILARITY_")
print("THRESHOLD truoc khi dung so lieu chinh thuc cho luan van.")
print("=" * 60)
