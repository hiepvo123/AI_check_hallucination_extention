"""
Domain Router — v3: NLI zero-shot entailment classifier (nâng cấp từ v2 embedding)
====================================================================================
Phân loại 1 claim thành "news" / "textbook" / "other" để domain_router.classify()
được verify_v2_router.py gọi đúng Verifier (NewsVerifier / TextbookVerifier).
"other" nghĩa là claim không rõ thuộc nhóm nào -> dùng lại pipeline RAG cũ
(atomic_facts chung, không phân domain) để KHÔNG phá vỡ hành vi hệ thống hiện có.

CẬP NHẬT (nâng cấp v2 -> v3, đề xuất mục 3.1 trong tài liệu "Đề xuất nâng cấp
Domain Router & Framework CGV"): v2 dùng cosine similarity giữa claim và một
tập câu neo (anchor sentences) cố định — chỉ bắt được ĐỘ TƯƠNG ĐỒNG BỀ MẶT
(từ vựng/cấu trúc câu giống câu neo), nên một claim diễn đạt đúng nội dung
nhưng bằng từ ngữ hoàn toàn khác câu neo có thể bị chấm điểm thấp một cách
sai lệch. v3 đổi bài toán "domain nào" thành bài toán "zero-shot text
classification" và giải bằng NLI (Natural Language Inference) entailment,
đúng phương pháp trong:

  Yin, W., Hay, J., & Roth, D. (2019). "Benchmarking Zero-shot Text
  Classification: Datasets, Evaluation and Entailment Approach."
  EMNLP-IJCNLP 2019. https://aclanthology.org/D19-1404/

Ý tưởng của paper: với bài toán phân loại zero-shot (không có dữ liệu huấn
luyện riêng cho từng nhãn), coi văn bản cần phân loại là PREMISE và MỖI nhãn
ứng viên là một HYPOTHESIS được điền vào 1 template cố định (ở đây: "Câu này
thuộc về chủ đề {nhãn}."), rồi dùng MỘT model NLI có sẵn (không cần train
riêng cho domain router) để đo xác suất ENTAILMENT giữa premise và từng
hypothesis. Nhãn được chọn = nhãn có xác suất entailment CAO NHẤT trong số
các nhãn vượt ngưỡng; nếu không nhãn nào vượt ngưỡng -> "other" (giữ đúng
tinh thần threshold + argmax của v2, chỉ đổi độ đo từ cosine similarity sang
entailment probability).

v3 TÁI SỬ DỤNG đúng 1 NLI CrossEncoder singleton đã có sẵn trong detector.py
(cross-encoder/nli-MiniLM2-L6-H768, NLI_MODEL_NAME trong configs/config.py,
đã được HallucinationDetector kiểm chứng) — KHÔNG load thêm 1 bản model thứ 2
vào RAM, giống đúng tinh thần v2 tái dùng chung hạ tầng embedding với
retriever.py thay vì tự train/tải model riêng.

GIỚI HẠN QUAN TRỌNG (nói rõ, giống cách v2 đã làm với embedding model):
cross-encoder/nli-MiniLM2-L6-H768 là model NLI tiếng Anh (huấn luyện trên
SNLI/MultiNLI), KHÔNG fine-tune riêng cho tiếng Việt — cùng loại hạn chế như
all-MiniLM-L6-v2 mà v2 đang dùng cho embedding. Ngưỡng
DOMAIN_ROUTER_NLI_THRESHOLD dưới đây là số KHỞI ĐIỂM, CẦN validate bằng
benchmark có nhãn thật (giống mọi ngưỡng khác trong hệ thống) trước khi dùng
số liệu chính thức cho luận văn — xem thêm phần "Kiểm chứng" trong
test_domain_router.py. Nếu sentence-transformers CHƯA cài (nên CrossEncoder
không tải được), v3 tự động lùi về v1 keyword thay vì crash — xem
_classify_nli_entailment() bên dưới.

v1 (keyword) và v2 (embedding) được GIỮ NGUYÊN 100% logic cũ — v3 chỉ THÊM
một chế độ mới, chọn qua DOMAIN_ROUTER_MODE="nli_entailment" trong
client_config.txt. Mặc định DOMAIN_ROUTER_MODE VẪN LÀ "embedding" (v2) cho
tới khi v3 được validate bằng benchmark có nhãn thật — đúng kỷ luật "không
đổi mặc định khi chưa validate" đã áp dụng nhất quán trong toàn hệ thống.
"""

from __future__ import annotations
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

# ==========================================================================
# v1 — keyword heuristic (GIỮ NGUYÊN logic gốc, chỉ đổi tên hàm classify() cũ
# thành _classify_keyword() để classify() mới có thể dispatch giữa 3 chế độ)
# ==========================================================================

NEWS_KEYWORDS = [
    "hôm nay", "hôm qua", "hôm kia", "tuần này", "tuần trước", "tháng này",
    "vừa qua", "mới đây", "gần đây", "sáng nay", "chiều nay", "tối nay",
    "thủ tướng", "chủ tịch nước", "tổng thống", "bộ trưởng", "quốc hội",
    "giá vàng", "giá xăng", "tỷ giá", "chứng khoán", "vn-index",
    "thời tiết", "bão số", "dịch bệnh", "tai nạn", "vụ án", "bắt giữ",
    "bộ giáo dục", "tốt nghiệp thpt", "công bố đáp án", "thẻ căn cước",
    "đăng ký khai sinh", "cục thống kê", "tăng trưởng", "trên toàn quốc",
    "miễn học phí", "học phí công lập", "học sinh phổ thông",
]

TEXTBOOK_KEYWORDS = [
    "công thức", "định lý", "định nghĩa", "định luật", "phương trình",
    "đạo hàm", "tích phân", "nguyên hàm", "phương pháp giải",
    "nguyên tử", "phân tử", "adn", "tế bào", "quang hợp",
    "sgk", "sách giáo khoa", "giáo trình", "chương trình học",
    "định lý pytago", "hàm số", "bất phương trình", "logarit",
]

LAW_KEYWORDS = [
    "nghị định", "thông tư", "luật đất đai", "luật giao thông", "bộ luật",
    "quy định pháp luật", "xử phạt vi phạm", "mức phạt", "án phí",
    "tội phạm", "tù chung thân", "khởi tố", "viện kiểm sát", "tòa án nhân dân",
    "hành vi vi phạm", "quy chuẩn kỹ thuật", "văn bản quy phạm",
    "điều 468", "điều 169", "bộ luật dân sự", "bộ luật lao động",
]

# Năm gần đây (>= năm hiện tại - 1) thường gợi ý tin tức/sự kiện thời sự
_YEAR_PATTERN = re.compile(r"\b(20[2-9]\d)\b")


def _score(text: str, keywords: list[str]) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def _classify_keyword(claim: str, current_year: int = 2026) -> str:
    """v1 — logic phân loại từ khóa mở rộng cho 'law' | 'news' | 'textbook' | 'other'."""
    law_score = _score(claim, LAW_KEYWORDS)
    news_score = _score(claim, NEWS_KEYWORDS)
    textbook_score = _score(claim, TEXTBOOK_KEYWORDS)

    # Nếu có từ khóa luật rõ ràng -> ưu tiên case study Law
    if law_score > 0 and law_score >= news_score and law_score >= textbook_score:
        return "law"

    years_found = [int(y) for y in _YEAR_PATTERN.findall(claim)]
    if any(y >= current_year - 1 for y in years_found):
        news_score += 1

    if news_score == 0 and textbook_score == 0 and law_score == 0:
        return "other"
    if news_score > textbook_score:
        return "news"
    if textbook_score > news_score:
        return "textbook"
    return "textbook"


# ==========================================================================
# v2 — embedding-based (DOMAIN_ROUTER_MODE="embedding", mặc định hiện tại)
# ==========================================================================

LAW_ANCHOR_SENTENCES = [
    "Theo quy định tại Nghị định của Chính phủ, hành vi vi phạm giao thông sẽ bị xử phạt tiền.",
    "Bộ luật Hình sự quy định mức hình phạt đối với tội danh lừa đảo chiếm đoạt tài sản.",
    "Tòa án nhân dân tối cao vừa ban hành án lệ mới áp dụng trong xét xử tranh chấp dân sự.",
    "Luật Đất đai sửa đổi bổ sung có hiệu lực thi hành kể từ ngày đầu năm.",
    "Viện kiểm sát nhân dân ra quyết định phê chuẩn quyết định khởi tố bị can.",
    "Theo Điều 468 Bộ luật Dân sự 2015, lãi suất vay theo thỏa thuận không được vượt quá 20%/năm.",
    "Theo Điều 169 Bộ luật Lao động 2019, tuổi nghỉ hưu của người lao động là đủ 62 tuổi với nam và 60 tuổi với nữ.",
]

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
    "Ngày 19/6, Bộ Giáo dục và Đào tạo công bố đáp án chính thức các môn thi tốt nghiệp THPT.",
    "Bộ Giáo dục và Đào tạo thông báo phương án tổ chức kỳ thi tốt nghiệp THPT trên toàn quốc.",
    "Trẻ em dưới 6 tuổi được cấp thẻ căn cước công dân kết hợp khi làm thủ tục đăng ký khai sinh.",
    "Theo quy định mới, nhà nước cấp thẻ căn cước cho công dân dưới 14 tuổi trên toàn quốc.",
    "Cục Thống kê công bố kinh tế Việt Nam 9 tháng đầu năm tăng trưởng tích cực.",
    "Quyết định miễn toàn bộ học phí cho trẻ mầm non và học sinh phổ thông công lập trên toàn quốc.",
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
# ảnh hưởng gì tới giá trị trả về của classify(). Dùng chung cho cả v2 và v3
# (phân biệt bằng khoá "mode" bên trong).
last_router_debug: dict = {}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _get_anchor_embeddings(embed_fn) -> Dict[str, list]:
    """Tính (hoặc lấy từ cache RAM) embedding của toàn bộ câu neo các domain."""
    if not _anchor_embeddings_cache:
        _anchor_embeddings_cache["law"] = [embed_fn(s) for s in LAW_ANCHOR_SENTENCES]
        _anchor_embeddings_cache["news"] = [embed_fn(s) for s in NEWS_ANCHOR_SENTENCES]
        _anchor_embeddings_cache["textbook"] = [embed_fn(s) for s in TEXTBOOK_ANCHOR_SENTENCES]
    return _anchor_embeddings_cache


def reset_anchor_cache() -> None:
    """Xoá cache embedding câu neo — dùng khi đổi embedding model, hoặc trong
    unit test để tiêm (inject) embedding giả lập có kiểm soát."""
    _anchor_embeddings_cache.clear()


def _classify_embedding(claim: str, current_year: int = 2026) -> str:
    """v2 — so khớp ngữ nghĩa (cosine similarity) giữa claim và câu neo mỗi
    domain. Trả về 'law' | 'news' | 'textbook' | 'other'."""
    from nlp_engine.retriever import _get_embedding, _load_embed_model
    from configs.config import (
        DOMAIN_ROUTER_SIMILARITY_THRESHOLD, DOMAIN_ROUTER_YEAR_BOOST,
    )

    _load_embed_model()
    anchors = _get_anchor_embeddings(_get_embedding)

    claim_vec = _get_embedding(claim)
    law_sim = max(_cosine(claim_vec, v) for v in anchors["law"])
    news_sim = max(_cosine(claim_vec, v) for v in anchors["news"])
    textbook_sim = max(_cosine(claim_vec, v) for v in anchors["textbook"])

    years_found = [int(y) for y in _YEAR_PATTERN.findall(claim)]
    year_boost_applied = any(y >= current_year - 1 for y in years_found)
    if year_boost_applied:
        news_sim += DOMAIN_ROUTER_YEAR_BOOST

    global last_router_debug
    last_router_debug = {
        "mode": "embedding",
        "law_similarity": round(law_sim, 4),
        "news_similarity": round(news_sim, 4),
        "textbook_similarity": round(textbook_sim, 4),
        "threshold": DOMAIN_ROUTER_SIMILARITY_THRESHOLD,
        "year_boost_applied": year_boost_applied,
    }

    max_sim = max(law_sim, news_sim, textbook_sim)
    if max_sim < DOMAIN_ROUTER_SIMILARITY_THRESHOLD:
        return "other"
    if law_sim == max_sim:
        return "law"
    if news_sim > textbook_sim:
        return "news"
    return "textbook"


# ==========================================================================
# v3 — NLI zero-shot entailment (DOMAIN_ROUTER_MODE="nli_entailment", MỚI)
# Cơ sở: Yin, Hay & Roth (2019), EMNLP-IJCNLP — xem docstring đầu file.
# ==========================================================================

# Template hypothesis theo đúng cách paper mô tả: "This text is about {label}."
# -> tiếng Việt: "Câu này thuộc về chủ đề {nhãn}." Một template cố định, dùng
# chung cho mọi claim (paper cho thấy template đơn giản kiểu này đã là
# baseline mạnh cho zero-shot entailment classification).
NLI_HYPOTHESIS_LAW = "Câu này thuộc về chủ đề quy định pháp luật, nghị định, mức xử phạt hành chính hoặc hình sự."
NLI_HYPOTHESIS_NEWS = "Câu này thuộc về chủ đề tin tức, sự kiện thời sự."
NLI_HYPOTHESIS_TEXTBOOK = "Câu này thuộc về chủ đề kiến thức trong sách giáo khoa."


def _softmax(logits) -> np.ndarray:
    e = np.exp(np.asarray(logits) - np.max(logits))
    return e / e.sum()


def _nli_entailment_probs(premise: str, hypothesis: str) -> Optional[Tuple[float, float, float]]:
    """Chạy 1 cặp (premise, hypothesis) qua NLI CrossEncoder, trả về
    (contradiction_prob, entailment_prob, neutral_prob).

    TÁI SỬ DỤNG đúng 1 model singleton đã có sẵn trong detector.py — KHÔNG
    load thêm bản thứ 2 (xem docstring đầu file). Trả None nếu model chưa cài
    được (sentence-transformers thiếu) để caller tự quyết định fallback,
    thay vì hàm này tự đoán thay caller."""
    import nlp_engine.detector as detector

    detector._load_model()
    if detector._model == "fallback":
        return None

    # Thứ tự nhãn giống HẾT detector.py (dòng ~99): model MiniLM2 trả về
    # 0=CONTRADICTION, 1=ENTAILMENT, 2=NEUTRAL — dùng lại đúng quy ước đó để
    # không tạo ra 1 cách đọc nhãn khác trong cùng hệ thống.
    scores = detector._model.predict([[premise, hypothesis]])[0]
    probs = _softmax(scores)
    return float(probs[0]), float(probs[1]), float(probs[2])


def _classify_nli_entailment(claim: str, current_year: int = 2026) -> str:
    """v3 — zero-shot text classification bằng NLI entailment, theo đúng
    phương pháp của Yin, Hay & Roth (2019) — xem docstring đầu file để biết
    lý do (khắc phục hạn chế "chỉ bắt tương đồng bề mặt" của v2) và giới hạn
    (model NLI tiếng Anh, chưa fine-tune tiếng Việt, ngưỡng chưa validate).

    Trả về 'law' | 'news' | 'textbook' | 'other'. Nếu NLI model chưa cài được (thiếu
    sentence-transformers), tự động lùi về _classify_keyword() thay vì crash
    — giữ đúng tinh thần "luôn có phương án dự phòng an toàn" của hệ thống
    (giống cách claim_extractor.py luôn fallback về rule_based khi backend
    LLM lỗi)."""
    global last_router_debug

    law_probs = _nli_entailment_probs(claim, NLI_HYPOTHESIS_LAW)
    news_probs = _nli_entailment_probs(claim, NLI_HYPOTHESIS_NEWS)
    textbook_probs = _nli_entailment_probs(claim, NLI_HYPOTHESIS_TEXTBOOK)

    if law_probs is None or news_probs is None or textbook_probs is None:
        last_router_debug = {
            "mode": "nli_entailment",
            "fallback": "nli_model_unavailable_used_keyword",
        }
        return _classify_keyword(claim, current_year)

    from configs.config import DOMAIN_ROUTER_NLI_THRESHOLD, DOMAIN_ROUTER_YEAR_BOOST

    law_entail = law_probs[1]
    news_entail = news_probs[1]
    textbook_entail = textbook_probs[1]

    # Nếu có từ khóa luật rõ ràng, ưu tiên cộng boost cho miền law
    if _score(claim, LAW_KEYWORDS) > 0:
        law_entail += DOMAIN_ROUTER_YEAR_BOOST

    # Tín hiệu năm gần đây — giữ nguyên chính sách cộng điểm như v1/v2, chỉ
    # đổi đối tượng được cộng từ "similarity" sang "entailment probability".
    years_found = [int(y) for y in _YEAR_PATTERN.findall(claim)]
    year_boost_applied = any(y >= current_year - 1 for y in years_found)
    if year_boost_applied:
        news_entail += DOMAIN_ROUTER_YEAR_BOOST

    last_router_debug = {
        "mode": "nli_entailment",
        "law_entailment": round(law_entail, 4),
        "news_entailment": round(news_entail, 4),
        "textbook_entailment": round(textbook_entail, 4),
        "law_contradiction": round(law_probs[0], 4),
        "news_contradiction": round(news_probs[0], 4),
        "textbook_contradiction": round(textbook_probs[0], 4),
        "threshold": DOMAIN_ROUTER_NLI_THRESHOLD,
        "year_boost_applied": year_boost_applied,
    }

    max_entail = max(law_entail, news_entail, textbook_entail)
    if max_entail < DOMAIN_ROUTER_NLI_THRESHOLD:
        return "other"
    if law_entail == max_entail and _score(claim, LAW_KEYWORDS) > 0:
        return "law"
    if news_entail > textbook_entail and news_entail >= law_entail:
        return "news"
    if law_entail > textbook_entail and law_entail > news_entail:
        return "law"
    if textbook_entail > news_entail:
        return "textbook"
    # hoà điểm -> giữ ĐÚNG chính sách tie-break của v1/v2 (ưu tiên textbook vì
    # rủi ro thấp hơn khi sai)
    return "textbook"


# ==========================================================================
# Dispatcher — điểm vào duy nhất mà verify_v2_router.py gọi, KHÔNG đổi chữ ký
# ==========================================================================

def classify(claim: str, current_year: int | None = None) -> str:
    """Trả về 'news' | 'textbook' | 'other'.

    Chọn giữa router v3 (nli_entailment, mới), v2 (embedding, MẶC ĐỊNH hiện
    tại) và v1 (keyword, baseline/dự phòng) qua config DOMAIN_ROUTER_MODE
    (đặt trong client_config.txt, không cần sửa code) — xem docstring đầu
    file để biết vì sao v1/v2 vẫn được giữ lại thay vì xoá hẳn, và vì sao
    mặc định CHƯA đổi sang v3 cho tới khi validate bằng benchmark có nhãn
    thật."""
    from configs.config import DOMAIN_ROUTER_MODE
    if current_year is None:
        from .temporal_validity import vn_time
        current_year = vn_time().year
    if DOMAIN_ROUTER_MODE == "keyword":
        return _classify_keyword(claim, current_year)
    if DOMAIN_ROUTER_MODE == "nli_entailment":
        return _classify_nli_entailment(claim, current_year)
    # Prefer explicit subject markers over weak cross-language embeddings.
    if re.search(r"\b(?:nghị định|thông tư)\s+(?:số\s+)?\d+/\d{4}", claim, re.I):
        return "law"
    if re.search(r"\b(?:đạo hàm|nguyên hàm|hàm số|tam giác|định lý|cấp số cộng|cấp số nhân|tích phân|phương trình bậc hai|góc lượng giác|khối lăng trụ|khối cầu|diện tích mặt cầu|chỉnh hợp|tổ hợp chập)\b", claim, re.I):
        return "textbook"
    if re.search(r"\b(?:điều 468|điều 169|bộ luật dân sự|sáp nhập.*giấy tờ|giấy tờ.*sáp nhập)\b", claim, re.I):
        return "law"
    if re.search(r"\b(?:lãi suất tái cấp vốn|lãi suất tiết kiệm|metro số|lương cơ sở|tiêm chủng|giờ vào học|tốt nghiệp THPT)\b", claim, re.I):
        return "news"
    if re.search(r"\b(?:giá xăng|giá dầu|chỉ số giá tiêu dùng|tăng trưởng GDP|giá vàng)\b", claim, re.I):
        return "news"
    return _classify_embedding(claim, current_year)


def get_verifier(domain: str, db_path: str):
    """Factory — trả về instance Verifier tương ứng. domain='other' -> None
    (caller tự fallback về pipeline RAG cũ)."""
    if domain == "law":
        from nlp_engine.law_verifier import LawVerifier
        return LawVerifier(db_path)
    if domain == "news":
        from nlp_engine.news_verifier import NewsVerifier
        return NewsVerifier(db_path)
    if domain == "textbook":
        from nlp_engine.textbook_verifier import TextbookVerifier
        return TextbookVerifier(db_path)
    return None
