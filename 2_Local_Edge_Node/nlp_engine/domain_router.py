"""
Domain Router — v2: embedding-based classifier (nâng cấp từ v1 keyword)
==========================================================================
Phân loại 1 claim thành "news" / "textbook" / "other" để domain_router.classify()
được verify_v2_router.py gọi đúng Verifier (NewsVerifier / TextbookVerifier).
"other" nghĩa là claim không rõ thuộc nhóm nào -> dùng lại pipeline RAG cũ
(atomic_facts chung, không phân domain) để KHÔNG phá vỡ hành vi hệ thống hiện có.

CẬP NHẬT (nâng cấp v1 -> v2, theo đúng mục "Ưu tiên tiếp theo" trong tài liệu
đánh giá cấu trúc): v1 chỉ so khớp từ khoá cứng (test coverage 5 câu) — dễ bỏ
sót mọi cách diễn đạt không trúng đúng từ khoá liệt kê sẵn. v2 dùng embedding
similarity: so khớp NGỮ NGHĨA giữa claim và một tập câu neo (anchor sentences)
tiêu biểu cho từng domain, dùng lại chính hạ tầng embedding đã có
(retriever.py::_get_embedding, model all-MiniLM-L6-v2) — không cần train model
riêng, không thêm dependency mới.

Cách chọn domain: với mỗi domain, lấy độ tương đồng cosine LỚN NHẤT giữa claim
và các câu neo của domain đó (không lấy trung bình — vì mỗi domain có nhiều
chủ đề con rất khác nhau, vd tin tức gồm cả chính trị/kinh tế/thời tiết/thể
thao, lấy max cho phép claim chỉ cần khớp 1 chủ đề con là đủ, giống cách
TextbookVerifier chọn tier tốt nhất thay vì trung bình mọi passage). Nếu cả
hai domain đều dưới ngưỡng DOMAIN_ROUTER_SIMILARITY_THRESHOLD -> "other".

GIỚI HẠN QUAN TRỌNG (đã tự kiểm chứng bằng script trong sandbox, KHÔNG suy
đoán): all-MiniLM-L6-v2 là model tiếng Anh, không huấn luyện chuyên cho tiếng
Việt — chất lượng embedding câu tiếng Việt thấp hơn tiếng Anh (giới hạn đã biết,
giống retriever.py/textbook_verifier.py đang dùng chung model này). Khi
sentence-transformers CHƯA cài (fallback TF-IDF thô trong retriever.py), một
câu "other" hoàn toàn không liên quan (vd "Bạn nghĩ nên đi Đà Lạt hay Phú Quốc
thì hợp hơn?") có thể vô tình đạt similarity CAO HƠN một câu tin tức thật (đã
đo được trong sandbox: 0.498 vs 0.311) — vì fallback đó thực chất là mã hoá vị
trí ký tự, không mang ngữ nghĩa. Do đó DOMAIN_ROUTER_MODE="embedding" CHỈ nên
tin dùng khi model thật (sentence-transformers) đã load được trên máy — trên
máy bạn đã xác nhận model thật load được trước đây (xem test-run-2026-09-11.md,
similarity thật 0.81). Cần tự chạy lại vài claim thật trên máy để tinh chỉnh
DOMAIN_ROUTER_SIMILARITY_THRESHOLD trước khi dùng số liệu chính thức cho luận
văn — xem Phần "Kiểm chứng" trong test_domain_router.py.

v1 (keyword) được GIỮ NGUYÊN 100% logic cũ, đổi tên thành _classify_keyword() —
dùng làm (a) baseline so sánh khi chạy benchmark v1-vs-v2, và (b) phương án dự
phòng qua DOMAIN_ROUTER_MODE="keyword" trong client_config.txt nếu muốn tắt
embedding router mà không cần sửa code.
"""

from __future__ import annotations
import re
from typing import Dict, List

import numpy as np

# ==========================================================================
# v1 — keyword heuristic (GIỮ NGUYÊN logic gốc, chỉ đổi tên hàm classify() cũ
# thành _classify_keyword() để classify() mới có thể dispatch giữa 2 chế độ)
# ==========================================================================

NEWS_KEYWORDS = [
    "hôm nay", "hôm qua", "hôm kia", "tuần này", "tuần trước", "tháng này",
    "vừa qua", "mới đây", "gần đây", "sáng nay", "chiều nay", "tối nay",
    "thủ tướng", "chủ tịch nước", "tổng thống", "bộ trưởng", "quốc hội",
    "giá vàng", "giá xăng", "tỷ giá", "chứng khoán", "vn-index",
    "thời tiết", "bão số", "dịch bệnh", "tai nạn", "vụ án", "bắt giữ",
]

TEXTBOOK_KEYWORDS = [
    "công thức", "định lý", "định nghĩa", "định luật", "phương trình",
    "đạo hàm", "tích phân", "nguyên hàm", "phương pháp giải",
    "nguyên tử", "phân tử", "adn", "tế bào", "quang hợp",
    "sgk", "sách giáo khoa", "giáo trình", "chương trình học",
    "định lý pytago", "hàm số", "bất phương trình", "logarit",
]

# Năm gần đây (>= năm hiện tại - 1) thường gợi ý tin tức/sự kiện thời sự
_YEAR_PATTERN = re.compile(r"\b(20[2-9]\d)\b")


def _score(text: str, keywords: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def _classify_keyword(claim: str, current_year: int = 2026) -> str:
    """v1 — logic gốc, không đổi. Trả về 'news' | 'textbook' | 'other'."""
    news_score = _score(claim, NEWS_KEYWORDS)
    textbook_score = _score(claim, TEXTBOOK_KEYWORDS)

    years_found = [int(y) for y in _YEAR_PATTERN.findall(claim)]
    if any(y >= current_year - 1 for y in years_found):
        news_score += 1

    if news_score == 0 and textbook_score == 0:
        return "other"
    if news_score > textbook_score:
        return "news"
    if textbook_score > news_score:
        return "textbook"
    # hoà điểm và đều > 0 -> ưu tiên textbook vì rủi ro thấp hơn khi sai
    # (kiến thức tĩnh dễ verify sai an toàn hơn là bỏ sót tin thời sự)
    return "textbook"


# ==========================================================================
# v2 — embedding-based (mặc định mới, DOMAIN_ROUTER_MODE="embedding")
# ==========================================================================

# Câu neo (anchor) tiêu biểu cho từng domain — mỗi câu là 1 "chủ đề con" khác
# nhau trong domain đó, để claim chỉ cần khớp ngữ nghĩa với 1 chủ đề con là đủ
# (dùng max similarity, không phải trung bình — xem docstring đầu file).
NEWS_ANCHOR_SENTENCES = [
    "Thủ tướng vừa công bố chính sách mới trong cuộc họp báo hôm nay.",
    "Giá vàng SJC tăng mạnh trong phiên giao dịch sáng nay.",
    "Bão số 5 dự kiến đổ bộ vào miền Trung trong hai ngày tới.",
    "Vụ tai nạn giao thông nghiêm trọng xảy ra trên cao tốc vào tối qua.",
    "Quốc hội vừa thông qua luật mới về thuế thu nhập cá nhân.",
    "Đội tuyển Việt Nam giành chiến thắng trong trận đấu tối qua.",
    "Chỉ số VN-Index giảm điểm trong phiên giao dịch chiều nay.",
    "Bộ Y tế thông báo số ca mắc dịch bệnh mới trong tuần này.",
    "Cảnh sát vừa bắt giữ nghi phạm trong vụ án gây chấn động dư luận.",
    "Tỷ giá USD trên thị trường tự do biến động mạnh sau thông báo của ngân hàng.",
]

TEXTBOOK_ANCHOR_SENTENCES = [
    "Định lý Pytago phát biểu rằng bình phương cạnh huyền bằng tổng bình phương hai cạnh góc vuông.",
    "Quang hợp là quá trình cây xanh chuyển hóa ánh sáng mặt trời thành năng lượng hóa học.",
    "Đạo hàm của hàm số f(x) bằng x bình phương là f'(x) bằng hai x.",
    "Nguyên tử gồm hạt nhân mang điện dương và electron mang điện âm quay xung quanh.",
    "Định luật bảo toàn năng lượng phát biểu năng lượng không tự sinh ra hay mất đi.",
    "ADN mang thông tin di truyền được cấu tạo từ bốn loại nucleotide.",
    "Phương trình bậc hai có dạng a nhân x bình phương cộng b nhân x cộng c bằng không.",
    "Logarit cơ số a của x là số y sao cho a mũ y bằng x.",
    "Tích phân là phép toán ngược của đạo hàm, dùng để tính diện tích dưới đường cong.",
    "Bất phương trình là mệnh đề so sánh hai biểu thức bằng dấu lớn hơn hoặc nhỏ hơn.",
]

# Cache embedding của các câu neo — tính 1 lần, dùng lại cho mọi claim sau đó
# (giống ý tưởng cache của NewsVerifier, nhưng ở đây là cache trong RAM vì tập
# câu neo cố định, không cần bảng SQLite riêng).
_anchor_embeddings_cache: Dict[str, list] = {}

# Minh bạch hoá (cùng tinh thần last_candidates của NewsVerifier/TextbookVerifier):
# lưu lại điểm số của lần classify() gần nhất để debug/hiển thị nếu cần, KHÔNG
# ảnh hưởng gì tới giá trị trả về của classify().
last_router_debug: dict = {}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _get_anchor_embeddings(embed_fn) -> Dict[str, list]:
    """Tính (hoặc lấy từ cache RAM) embedding của toàn bộ câu neo 2 domain."""
    if not _anchor_embeddings_cache:
        _anchor_embeddings_cache["news"] = [embed_fn(s) for s in NEWS_ANCHOR_SENTENCES]
        _anchor_embeddings_cache["textbook"] = [embed_fn(s) for s in TEXTBOOK_ANCHOR_SENTENCES]
    return _anchor_embeddings_cache


def reset_anchor_cache() -> None:
    """Xoá cache embedding câu neo — dùng khi đổi embedding model, hoặc trong
    unit test để tiêm (inject) embedding giả lập có kiểm soát."""
    _anchor_embeddings_cache.clear()


def _classify_embedding(claim: str, current_year: int = 2026) -> str:
    """v2 — so khớp ngữ nghĩa (cosine similarity) giữa claim và câu neo mỗi
    domain. Trả về 'news' | 'textbook' | 'other'."""
    from nlp_engine.retriever import _get_embedding, _load_embed_model
    from configs.config import (
        DOMAIN_ROUTER_SIMILARITY_THRESHOLD, DOMAIN_ROUTER_YEAR_BOOST,
    )

    _load_embed_model()
    anchors = _get_anchor_embeddings(_get_embedding)

    claim_vec = _get_embedding(claim)
    news_sim = max(_cosine(claim_vec, v) for v in anchors["news"])
    textbook_sim = max(_cosine(claim_vec, v) for v in anchors["textbook"])

    # Tín hiệu năm gần đây (rẻ, đáng tin — giữ lại từ v1) làm một khoản "cộng
    # điểm" nhỏ cho news_sim thay vì bỏ hẳn tín hiệu này khi chuyển sang v2.
    years_found = [int(y) for y in _YEAR_PATTERN.findall(claim)]
    year_boost_applied = any(y >= current_year - 1 for y in years_found)
    if year_boost_applied:
        news_sim += DOMAIN_ROUTER_YEAR_BOOST

    global last_router_debug
    last_router_debug = {
        "mode": "embedding",
        "news_similarity": round(news_sim, 4),
        "textbook_similarity": round(textbook_sim, 4),
        "threshold": DOMAIN_ROUTER_SIMILARITY_THRESHOLD,
        "year_boost_applied": year_boost_applied,
    }

    if news_sim < DOMAIN_ROUTER_SIMILARITY_THRESHOLD and textbook_sim < DOMAIN_ROUTER_SIMILARITY_THRESHOLD:
        return "other"
    if news_sim > textbook_sim:
        return "news"
    if textbook_sim > news_sim:
        return "textbook"
    # hoà điểm -> giữ ĐÚNG chính sách tie-break của v1 (ưu tiên textbook vì rủi
    # ro thấp hơn khi sai — kiến thức tĩnh dễ verify sai an toàn hơn tin thời sự)
    return "textbook"


# ==========================================================================
# Dispatcher — điểm vào duy nhất mà verify_v2_router.py gọi, KHÔNG đổi chữ ký
# ==========================================================================

def classify(claim: str, current_year: int = 2026) -> str:
    """Trả về 'news' | 'textbook' | 'other'.

    Chọn giữa router v2 (embedding, mặc định) và v1 (keyword, baseline/dự
    phòng) qua config DOMAIN_ROUTER_MODE (đặt trong client_config.txt, không
    cần sửa code) — xem docstring đầu file để biết vì sao v1 vẫn được giữ lại
    thay vì xoá hẳn."""
    from configs.config import DOMAIN_ROUTER_MODE
    if DOMAIN_ROUTER_MODE == "keyword":
        return _classify_keyword(claim, current_year)
    return _classify_embedding(claim, current_year)


def get_verifier(domain: str, db_path: str):
    """Factory — trả về instance Verifier tương ứng. domain='other' -> None
    (caller tự fallback về pipeline RAG cũ)."""
    if domain == "news":
        from nlp_engine.news_verifier import NewsVerifier
        return NewsVerifier(db_path)
    if domain == "textbook":
        from nlp_engine.textbook_verifier import TextbookVerifier
        return TextbookVerifier(db_path)
    return None
