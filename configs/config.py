# =========================================================
# DOMAIN-DECOMPOSED MULTI-SOURCE VERIFICATION SYSTEM (DD-MSV)
# Edge Verification Node Architecture for LLM Hallucination Detection
# =========================================================

import os as _os

def _read_client_config():
    """Load overrides from client_config.txt and optional untracked client_config.local.txt."""
    cfg = {}
    base_dir = _os.path.normpath(_os.path.join(_os.path.dirname(__file__), '..'))
    for fname in ('client_config.txt', 'client_config.local.txt'):
        cfg_path = _os.path.join(base_dir, fname)
        if _os.path.isfile(cfg_path):
            with open(cfg_path, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        k, _, v = line.partition('=')
                        k_clean, v_clean = k.strip(), v.strip()
                        if v_clean != '' or k_clean not in cfg:
                            cfg[k_clean] = v_clean
    return cfg

_cfg = _read_client_config()

# --- Network ---
LOCAL_AGENT_HOST = "0.0.0.0"
LOCAL_AGENT_PORT = 8000
GLOBAL_SERVER_HOST = "0.0.0.0"
GLOBAL_SERVER_PORT = 8001
# Bạn bè chỉ cần sửa client_config.txt — không cần đụng file Python này
GLOBAL_SERVER_URL = _cfg.get("SERVER_URL", "http://localhost:8001")

# --- Database ---
DB_FILE = "local_database.db"
FACTS_TABLE = "atomic_facts"
LOGS_TABLE = "chat_logs"

# --- NLI Hallucination Detector ---
# Dùng cross-encoder NLI nhẹ, chạy được trên CPU
NLI_MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"
HALLUCINATION_THRESHOLD = 0.5       # Fallback (Input-conflicting): NLI(prompt, response)
FACT_CONTRADICTION_THRESHOLD = 0.85 # Fact-conflicting: NLI(fact, response) — stricter
# Note: Small NLI models (6L) can false-positive on semantically equivalent phrases
# e.g. "sea level" ≈ "normal pressure". Higher threshold compensates for this limitation.
NLI_MAX_LENGTH = 512

# Domain "other" (khong phai news/textbook) khi kho atomic_facts KHONG co fact
# nao lien quan de doi chieu: pipeline chi con NLI(prompt, claim) kieu
# input-conflicting, KHONG phai fact-checking that (khong co nguon nao ca).
# Day la nguyen nhan false positive da ghi nhan cu the (vd "Thu do Phap la
# Paris" bao sai 91%, xem test-run-2026-09-11.md + Phan 1 muc 2 trong tai lieu
# danh gia cau truc). Dung nguong NGHIEM NGAT HON HALLUCINATION_THRESHOLD mac
# dinh (0.5) - lay cung muc voi FACT_CONTRADICTION_THRESHOLD de giu do than
# trong tuong duong nhau giua 2 nhanh co/khong co evidence - truoc khi dam ket
# luan SAI khi hoan toan khong co bang chung doi chieu (xem verify_v2_router.py
# ::_verify_other_domain()). Giua 2 nguong (>= HALLUCINATION_THRESHOLD nhung <
# nguong nay) -> INSUFFICIENT_EVIDENCE thay vi CONFIRMED_FALSE.
OTHER_DOMAIN_NO_EVIDENCE_CONFIRM_FALSE_THRESHOLD = 0.85

# --- RAG Retriever ---
# CẬP NHẬT 2026-09-19: đổi từ hằng số cứng sang đọc client_config.txt (giữ
# "all-MiniLM-L6-v2" làm mặc định — KHÔNG đổi hành vi hiện có nếu không sửa
# gì). Model này tiếng Anh, chưa fine-tune tiếng Việt (xem cảnh báo trong
# domain_router.py). Muốn thử model tiếng Việt chuyên dụng, đặt trong
# client_config.txt:
#   EMBEDDING_MODEL_NAME=bkai-foundation-models/vietnamese-bi-encoder
# (model public trên HuggingFace, tương thích sentence-transformers, tự tải
# ~500MB lần đầu chạy — cần mạng). LƯU Ý: đổi model sẽ đổi luôn phân bố
# similarity, nên các ngưỡng đã calibrate theo model cũ (
# DOMAIN_ROUTER_SIMILARITY_THRESHOLD, TEXTBOOK_RELEVANCE_THRESHOLD...) cần
# được đo/hiệu chỉnh lại bằng eval set thật (news_eval.json/textbook_eval.json)
# trước khi dùng số liệu chính thức — KHÔNG đổi model giữa chừng lúc đang chạy
# benchmark cho luận văn.
EMBEDDING_MODEL_NAME = _cfg.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
RETRIEVAL_TOP_K = 3              # Lấy top-3 atomic facts gần nhất
EMBEDDING_DIM = 384              # Chiều vector của all-MiniLM-L6-v2 (ĐỔI THEO nếu đổi
                                  # sang model khác có số chiều khác 384)

# =========================================================
# Domain Router — v3 (NLI zero-shot entailment, nang cap tu v2 embedding)
# =========================================================
# 3 che do, chon qua DOMAIN_ROUTER_MODE (client_config.txt), khong can sua code:
#   "embedding" (MAC DINH hien tai) = cosine similarity giua claim va cac cau
#     neo (anchor) tieu bieu cho tung domain (xem NEWS_ANCHOR_SENTENCES/
#     TEXTBOOK_ANCHOR_SENTENCES trong domain_router.py), dung chung ham
#     embedding voi retriever.py/TextbookVerifier (EMBEDDING_MODEL_NAME o tren).
#   "nli_entailment" (MOI, v3) = coi claim la premise, moi domain la 1
#     hypothesis ("Cau nay thuoc ve chu de..."), dung NLI CrossEncoder da co
#     san trong detector.py (NLI_MODEL_NAME o tren) de do entailment
#     probability - theo dung phuong phap Yin, Hay & Roth (2019),
#     "Benchmarking Zero-shot Text Classification: Datasets, Evaluation and
#     Entailment Approach", EMNLP-IJCNLP 2019, https://aclanthology.org/D19-1404/.
#     Ky vong chinh xac hon "embedding" voi claim dien dat khac han cau neo ve
#     tu vung nhung cung noi dung, vi NLI xet quan he suy luan logic thay vi
#     tuong dong be mat. Tu dong lui ve "keyword" neu sentence-transformers
#     chua cai (xem _classify_nli_entailment trong domain_router.py).
#   "keyword" (v1 cu, giu lam baseline so sanh benchmark + phuong an du phong,
#     khong can sua code) = so khop tu khoa nhu truoc, khong doi.
# LUU Y (da tu kiem chung bang script trong sandbox, KHONG doan mo): khi
# sentence-transformers CHUA cai, retriever.py tu dong fallback ve ma hoa vi
# tri ky tu (khong mang ngu nghia that) - o che do do, mot cau "other" hoan
# toan khong lien quan co the vo tinh diem CAO HON mot cau tin tuc that (da do
# duoc: 0.498 vs 0.311). "embedding" CHI dang tin khi model that da load duoc
# tren may (may ban da xac nhan load duoc truoc day). Neu nghi ngo model that
# chua load, doi tam ve "keyword" trong client_config.txt.
DOMAIN_ROUTER_MODE = _cfg.get("DOMAIN_ROUTER_MODE", "embedding")
# Nguong similarity toi thieu de coi claim thuoc 1 domain (khong thi -> "other").
# La so KHOI DIEM, CAN validate thuc nghiem bang benchmark co nhan that truoc
# khi dung chinh thuc cho luan van (giong moi nguong khac trong he thong).
DOMAIN_ROUTER_SIMILARITY_THRESHOLD = 0.35
# Cong them vao news_sim neu claim co nam >= nam hien tai - 1 (tin hieu ve/re,
# dang tin, giu lai tu v1 thay vi bo han khi chuyen sang embedding/nli).
DOMAIN_ROUTER_YEAR_BOOST = 0.1
# Nguong entailment probability toi thieu de coi claim thuoc 1 domain khi
# DOMAIN_ROUTER_MODE="nli_entailment" (khong thi -> "other"). So KHOI DIEM
# (0.5 = "entailment co xac suat cao hon ca contradiction lan neutral cong
# lai theo softmax 3 nhan"), CAN validate bang benchmark co nhan that truoc
# khi dung chinh thuc cho luan van - xem test_domain_router.py.
DOMAIN_ROUTER_NLI_THRESHOLD = 0.5

# --- LoRA Hyperparameters (ILoRA - Zhou et al., 2025) ---
LORA_RANK = 4                    # Rank r của ma trận A, B
LORA_ALPHA = 32                  # Scaling factor: delta_W = (alpha/rank) * B @ A
LORA_IN_FEATURES = 384           # Kích thước embedding của sentence-transformers (all-MiniLM-L6-v2)
LORA_OUT_FEATURES = 10

# --- Federated Learning (FedProx - Li et al., 2020) ---
LOCAL_EPOCHS = 5
LOCAL_LR = 1e-3                  # Learning rate cho AdamW
FED_PROX_MU = 0.01               # Hệ số proximal term: (mu/2)||w - w_global||²
MIN_CLIENTS_TO_AGGREGATE = 1     # Số client tối thiểu để kích hoạt aggregation
FL_ROUND_TIMEOUT_SEC = 300       # Timeout mỗi round FL

# --- ILoRA Aggregation ---
USE_QR_AGGREGATION = True        # Dùng Concatenated QR aggregation (ILoRA)
USE_QR_INIT = True               # Dùng QR-based orthonormal initialization

# --- Confidential Computing (Simulation) ---
VAULT_ENCRYPTION_KEY_SIZE = 32   # bytes (AES-256 simulation)
VAULT_ENABLED = True

# --- Client ---
# Ghi đè trong client_config.txt: CLIENT_ID=client_ten_ban
CLIENT_ID = _cfg.get("CLIENT_ID", "client_local_01")


# =========================================================
# TSCV — News Verifier (domain "tin tuc")
# =========================================================
# "mock" = an toan, khong can API key, luon tra INSUFFICIENT_EVIDENCE.
# "google" = dung that, can GOOGLE_CSE_API_KEY + GOOGLE_CSE_CX trong client_config.txt
NEWS_SEARCH_BACKEND = _cfg.get("NEWS_SEARCH_BACKEND", "mock")

# --- Secrets: uu tien bien moi truong, KHONG con luu plaintext trong git ---
# Ly do doi (2026-09-19): client_config.txt truoc day chua API key that o dang
# plaintext (de bi lo neu file bi commit/chia se nham). Tu gio, cach khuyen
# dung la set bien moi truong truoc khi chay local_agent.py, vi du (PowerShell):
#   $env:CFEDRAG_TAVILY_API_KEY = "tvly-xxxxx"
#   $env:CFEDRAG_GOOGLE_CSE_API_KEY = "xxxxx"
#   $env:CFEDRAG_GOOGLE_CSE_CX = "xxxxx"
# hoac (bash/macOS/Linux):
#   export CFEDRAG_TAVILY_API_KEY=tvly-xxxxx
# client_config.txt van duoc doc lam FALLBACK (tuong thich nguoc cho ai chua
# doi thoi quen), nhung KHONG nen dien key that vao do nua — xem ghi chu trong
# chinh file client_config.txt.
GOOGLE_CSE_API_KEY = _os.environ.get("CFEDRAG_GOOGLE_CSE_API_KEY") or _cfg.get("GOOGLE_CSE_API_KEY", "")
GOOGLE_CSE_CX = _os.environ.get("CFEDRAG_GOOGLE_CSE_CX") or _cfg.get("GOOGLE_CSE_CX", "")
TAVILY_API_KEY = _os.environ.get("CFEDRAG_TAVILY_API_KEY") or _cfg.get("TAVILY_API_KEY", "")

# NEWS_CONSENSUS_THRESHOLD: nguong CS/IS (MAFC log-score, xem news_verifier.py::decide(),
# cong thuc theo Dong & Ito 2026 - Scientific Reports) toi thieu de ket luan CONFIRMED.
# RECALIBRATE lai cho dung thang log (khac thang tuyen tinh cu = 2.0): duoc DAN RA (khong
# phai so tuy dat) tu chinh 2 hang so da co san o duoi - "NEWS_MIN_INDEPENDENT_SRC nguon
# Tier 1 (trong so 1.0) dong thuan la du ket luan", tuc:
#   threshold = log2(NEWS_MIN_INDEPENDENT_SRC + 1) * TIER_WEIGHTS[1]
#             = log2(2 + 1) * 1.0 = log2(3) = 1.5849625007211562
# Giu dung tinh chat thiet ke goc (2 nguon Tier 1 doc lap = du tham quyen) sau khi doi
# cong thuc tu tuyen tinh sang log. Lay chinh xac gia tri log2(3) (khong lam tron LEN
# thanh 1.585, vi se khien dung 2 nguon Tier 1 dong thuan bi hut mot chut duoi nguong).
# CAN validate lai bang benchmark (FEVER + bo claim tu xay) truoc khi dung chinh thuc
# cho luan van - xem claude/co-so-khoa-hoc-trong-so-nguon-tscv.md trong project Thesis.
NEWS_CONSENSUS_THRESHOLD = 1.5849625007211562
NEWS_MIN_INDEPENDENT_SRC = 2       # toi thieu 2 nguon doc lap (khac domain)
NEWS_MATCH_RELEVANCE_THRESHOLD = 0.6   # NLI prob toi thieu de coi 1 nguon la "co lien quan"
NEWS_EVIDENCE_CACHE_TTL_HOURS = 24
NEWS_TOP_N_TIER12 = 8
NEWS_TOP_N_TIER3 = 4

# =========================================================
# Temporal Validity (truc 2) - CHI ap dung cho claim duoc
# nlp_engine/temporal_validity.py::classify_volatility() xep loai VOLATILE
# (vd "gia vang HOM NAY", "ty so TRUC TIEP"...). Claim STABLE (da so truong
# hop hien tai) KHONG bi anh huong gi - decide() giu dung 100% cong thuc MAFC
# cu. Xem news_verifier.py::_filter_superseded_evidence().
# CAN CU (khong tu dat tuy y): Strong & Vlachos, "TSVer: A Benchmark for Fact
# Verification Against Time-Series Evidence" (EMNLP 2025) - ngay ca model SOTA
# cung chi dat 63.57% accuracy tren bai toan "claim co khung thoi gian hieu
# luc rieng" - tu no la bang chung day la nguong CAN VALIDATE THUC NGHIEM,
# khong phai so chac chan dung, giong moi nguong khac trong he thong.
# 24h = so KHOI DIEM cho "gia hom nay/ty so truc tiep" (bien dong theo gio/
# ngay) - CAN do lai bang vai claim that + so lieu ngay dang that truoc khi
# dung chinh thuc cho luan van.
NEWS_VOLATILE_STALE_HOURS = 24

# CAP NHAT 2026-09-26 (lan 4, theo yeu cau nguoi dung "dung phuong phap cua
# cac paper da ban, bo may cai khong co can cu di") - 2 che do cho
# classify_volatility() trong nlp_engine/temporal_validity.py:
#   "keyword" (v1, MAC DINH hien tai) = so khop tu khoa nhu truoc, KHONG co
#     can cu khoa hoc rieng (tu dat lam diem khoi dau).
#   "nli_entailment" (v2, MOI) = TAI SU DUNG dung ky thuat da dung cho
#     DOMAIN_ROUTER_MODE="nli_entailment" (Yin, Hay & Roth 2019, EMNLP-IJCNLP
#     2019, https://aclanthology.org/D19-1404/) - coi claim la premise, nhan
#     ON_DINH/BIEN_DONG la hypothesis, do entailment probability bang NLI
#     CrossEncoder da co san (khong load model rieng).
# VAN GIU "keyword" LAM MAC DINH: co can cu khoa hoc (paper) va chinh xac hon
# trong thuc te la HAI TRUC KHAC NHAU - dung CrossEncoder tieng Anh (chua
# fine-tune tieng Viet) cho bai toan nay CHUA duoc validate bang benchmark co
# nhan that, giong het ly do DOMAIN_ROUTER_MODE cung CHUA doi mac dinh sang
# "nli_entailment" du dung chung 1 ky thuat - xem chi tiet o
# temporal_validity.py va test_temporal_volatility_nli.py.
TEMPORAL_VOLATILITY_MODE = _cfg.get("TEMPORAL_VOLATILITY_MODE", "keyword")
# Nguong entailment toi thieu de coi claim la BIEN DONG khi
# TEMPORAL_VOLATILITY_MODE="nli_entailment" (khong thi -> STABLE, cung chinh
# sach "an toan khi khong chac" nhu NEWS_MATCH_RELEVANCE_THRESHOLD). So KHOI
# DIEM (giong DOMAIN_ROUTER_NLI_THRESHOLD=0.5), CAN validate thuc nghiem
# truoc khi dung chinh thuc cho luan van.
TEMPORAL_VOLATILITY_NLI_THRESHOLD = 0.5

# CẬP NHẬT 2026-10-24: Continuous Temporal Decay Kernel (Hàm suy giảm thời gian liên tục)
# Half-life chu kỳ bán rã tin tức cho thông tin biến động nhanh (xăng dầu, vàng: 12h)
NEWS_TEMPORAL_HALF_LIFE_VOLATILE_HOURS = float(_cfg.get("NEWS_TEMPORAL_HALF_LIFE_VOLATILE_HOURS", "12.0"))
# Half-life cho tin tức ổn định (chính sách, văn bản pháp quy: 720h ~ 30 ngày)
NEWS_TEMPORAL_HALF_LIFE_STABLE_HOURS = float(_cfg.get("NEWS_TEMPORAL_HALF_LIFE_STABLE_HOURS", "720.0"))
NEWS_ENABLE_CONTINUOUS_TEMPORAL_DECAY = _cfg.get("NEWS_ENABLE_CONTINUOUS_TEMPORAL_DECAY", "true").strip().lower() == "true"

# CẬP NHẬT 2026-09-26 (lần 3): TÙY CHỌN, MẶC ĐỊNH TẮT — trả lời câu hỏi "tự
# làm search backend cho chuẩn hơn không?" (xem giải thích đầy đủ ở
# news_verifier.py, ngay trước _fetch_article_metadata_date()). Bật cờ này để
# tải THẲNG trang bài viết về đọc ngày đăng CHUẨN (Open Graph article:published_time
# / JSON-LD NewsArticle datePublished do chính toà soạn khai báo) khi heuristic
# URL/title/snippet không trích được gì — CHÍNH XÁC HƠN NHIỀU so với đoán từ
# URL/slug, nhưng tốn thêm 1 HTTP request/nguồn mỗi lần verify → tăng độ trễ,
# có rủi ro bị chặn/rate-limit nếu gọi dồn dập. Mặc định false để không đổi độ
# trễ/hành vi hiện có — bật thử bằng client_config.txt:
#   NEWS_FETCH_ARTICLE_METADATA=true
NEWS_FETCH_ARTICLE_METADATA = _cfg.get("NEWS_FETCH_ARTICLE_METADATA", "false").strip().lower() == "true"

# CẬP NHẬT 2026-09-19 (nâng cấp tiered-trust nguồn tiếng Việt): bật để dùng
# TIER_WEIGHTS_FINE + TIER_2_SUBTIER trong configs/news_sources.py (tách Tier 2
# thành "2a" báo Đảng/lực lượng vũ trang vs "2b" báo tư nhân/đoàn thể) thay vì
# trọng số Tier 2 = 0.6 dùng chung cho mọi nguồn Tier 2. Mặc định false — giữ
# đúng hành vi/ngưỡng NEWS_CONSENSUS_THRESHOLD đã calibrate ở trên (đổi công
# thức trọng số sẽ đổi luôn phân bố CS/IS, cần validate lại bằng eval set thật
# trước khi bật chính thức cho luận văn).
NEWS_USE_FINE_TIER = _cfg.get("NEWS_USE_FINE_TIER", "false").strip().lower() == "true"

# CẬP NHẬT 2026-10-19: Công thức Trọng số Nguồn Liên tục 3 tiêu chí (C1 Loại chủ quản + C2 Minh bạch JTI
# + C3 Hồ sơ thực nghiệm đối chiếu cặp bằng chứng với Bayesian Shrinkage k=10), kế thừa tinh thần
# DART (Lin & Chen, VLDB) và TruthFinder (Yin, Han & Yu, 2008). Xem configs/news_sources.py::continuous_weight_info().
NEWS_USE_CONTINUOUS_WEIGHT = _cfg.get("NEWS_USE_CONTINUOUS_WEIGHT", "false").strip().lower() == "true"


# =========================================================
# CGV — Textbook Verifier (domain "textbook")
# =========================================================
TEXTBOOK_RELEVANCE_THRESHOLD = 0.5     # cosine similarity toi thieu de coi 1 passage lien quan
TEXTBOOK_TOP_K = 5
TEXTBOOK_TIER1_MIN_MATCH = 1           # 1 nguon SGK Bo GD&DT la du tham quyen

# --- Override Ceilings ---
# Mức trần tin cậy khi có tín hiệu chứng minh tuyệt đối (ghi đè xác suất NLI).
TEXTBOOK_OVERRIDE_CEILING_SYMBOLIC = 95.0  # Lớp 1 (SymPy - tương đương đại số)
TEXTBOOK_OVERRIDE_CEILING_KG = 92.0        # Lớp 2 (KG - đối chiếu đặc tính)
TEXTBOOK_OVERRIDE_CEILING_LEXICON = 90.0   # Lớp 3 (Lexicon - từ điển đồng/trái nghĩa)
TEXTBOOK_TIER2_MIN_MATCH = 2           # can 2 giao trinh quoc te vi tham quyen thap hon 1 bac
TEXTBOOK_TIER_WEIGHTS = {1: 1.0, 2: 0.6, 3: 0.3}

# CAP NHAT (2026-10-02) - phat hien tu lan chay that dau tien evaluate_domain.py
# --domain textbook (50 claim, xem textbook_eval.json): decide() truoc day nhan
# BAT KY nhan ENTAILMENT nao (khong doi hoi diem tin cay toi thieu) la du de
# CONFIRMED_TRUE ngay, trong khi CONTRADICTION phai dat toi FACT_CONTRADICTION_THRESHOLD
# (0.85) moi duoc CONFIRMED_FALSE -- bat doi xung nay khien ca 20/20 claim SAI
# (tao bang cach doi 1 dau/1 tu trong cau dung, vd "tong" -> "hieu", "-4ac" ->
# "+4ac") deu bi cham la DUNG voi do tin cay 82-99.6% (xem wrong_ids trong
# textbook_eval_results.json) -- vi cau sai gan nhu giong het cau goc ve mat
# embedding (nen van khop dung passage) va NLI tong quat (khong chuyen Toan)
# khong du nhay de gan CONTRADICTION cho kieu doi dau/so o muc tin cay cao.
#
# Fix v1 (DA THU, DA DO LAI, DA GO - xem v2 ben duoi): them nguong tin cay toi
# thieu cho nhanh ENTAILMENT, dung CHUNG gia tri voi FACT_CONTRADICTION_THRESHOLD
# de luat doi xung (khong tu dat so moi tuy tien).
TEXTBOOK_ENTAILMENT_MIN_SCORE = FACT_CONTRADICTION_THRESHOLD

# CAP NHAT (2026-10-02, v2) - DA DO LAI THAT bang dung bo 50 claim nay sau khi
# ap dung TEXTBOOK_ENTAILMENT_MIN_SCORE o tren: coverage sup 96% -> 30% (34/50
# claim roi vao INSUFFICIENT_EVIDENCE) nhung recall tren claim SAI VAN 0%
# (confusion matrix [[5,0],[10,0]], xem textbook_eval_results.json lan 2) ->
# CHUNG MINH day KHONG PHAI van de hieu chinh nguong: NLI tong quat co the SAI
# voi do tin cay CAO (>=85%) tren cap cau gan giong het nhau (chi khac 1 dau/1
# tu), nang nguong chi loc bot MOI truong hop (ca dung lan sai) chu khong phan
# biet duoc gi. Hien tuong nay da duoc ghi nhan trong literature: Glockner,
# Shwartz & Goldberg, "Breaking NLI Systems with Sentences that Require Simple
# Lexical Inferences", ACL 2018 (https://aclanthology.org/P18-2103/); Naik et
# al., "Stress Test Evaluation for Natural Language Inference", COLING 2018
# (https://aclanthology.org/C18-1198/).
#
# -> TEXTBOOK_ENTAILMENT_MIN_SCORE KHONG CON duoc import/dung trong
# textbook_verifier.py nua (van giu hang so o day de luu lai lich su thu
# nghiem, khong xoa). Thay vao do: them tin hieu TRUC GIAO voi NLI - kiem tra
# tuong duong ky hieu (SymPy/CAS) cho claim co phuong trinh tuong minh, xem
# nlp_engine/formula_equivalence.py (dung lam override uu tien cao nhat trong
# TextbookVerifier.decide(), truoc ca nhanh ENTAILMENT) - cung tinh than voi
# Xia et al., "Autoformalize Mathematical Statements by Symbolic Equivalence
# and Semantic Consistency", NeurIPS 2024 (https://arxiv.org/abs/2410.20936).
# GIOI HAN THAT: chi bat duoc claim co dau "=" tuong minh (do that: 12/40 claim
# trong textbook_eval.json, 8/8 claim sai trong so do bi bat dung, 0 false
# positive) - claim van xuoi doi tu trai nghia (vd "cong"->"nhan") van la van
# de mo, CAN chay lai evaluate_domain.py --domain textbook de do ket qua that.

# --- CGV: tim kiem SONG du phong (khi kho tinh khong co) ---
# "mock" = an toan, khong goi mang, chi dung kho tinh da seed.
# "google" = dung that, can GOOGLE_CSE_API_KEY + GOOGLE_CSE_CX (dung CHUNG voi TSCV o tren).
TEXTBOOK_SEARCH_BACKEND = _cfg.get("TEXTBOOK_SEARCH_BACKEND", "mock")
TEXTBOOK_LIVE_TOP_N = 5

# CẬP NHẬT 2026-09-19: đồng bộ với NEWS_USE_FINE_TIER — bật để dùng
# TEXTBOOK_TIER_WEIGHTS_FINE + TIER_1_SUBTIER/TIER_2_SUBTIER trong
# configs/textbook_sources.py. CHỈ áp dụng cho evidence từ tìm kiếm sống (có
# domain thật) — passage lấy từ kho tĩnh textbook_passages vẫn dùng
# TEXTBOOK_TIER_WEIGHTS (tier thô, int) như cũ vì không có khái niệm domain.
# Mặc định false — không đổi hành vi hiện có.
TEXTBOOK_USE_FINE_TIER = _cfg.get("TEXTBOOK_USE_FINE_TIER", "false").strip().lower() == "true"

# --- HITL Active Learning (Human-in-the-Loop) ---
# Sau FEEDBACK_TRIGGER_THRESHOLD lần feedback mới → tự động kích hoạt training
FEEDBACK_TRIGGER_THRESHOLD = 10
# Active Learning: score trong vùng này = model không chắc → feedback quý nhất
UNCERTAINTY_LOW_THRESHOLD  = 0.35  # dưới ngưỡng này → model khá chắc câu safe
UNCERTAINTY_HIGH_THRESHOLD = 0.65  # trên ngưỡng này → model khá chắc hallucination
# Oversampling: mẫu mà user sửa lỗi model được lặp lại N lần trong training
OVERSAMPLE_CORRECTION_FACTOR = 3

# =========================================================
# Claim Extraction — tách atomic claim TRƯỚC khi domain-classify (dùng cho
# endpoint mới /check-claims, KHÔNG ảnh hưởng /check-text-v2 hiện có).
# Xem nlp_engine/claim_extractor.py + nlp_engine/llm_backends.py.
# =========================================================
# "rule_based" (mac dinh, an toan, 100% local, khong dung Scope) — tach cau
#   bang underthesea/regex, loc cau chu quan bang rule, cau bat dau bang dai
#   tu mo ho ("no", "dieu nay"...) duoc GOP voi cau truoc thay vi tu doan.
# "llm" — kieu SAFE (Wei et al., NeurIPS 2024) / FActScore (Min et al.): dung
#   1 LLM de tach + viet lai claim tu dung + resolve dai tu, chat luong cao
#   hon nhung can 1 backend LLM (xem duoi). Luon tu fallback ve rule_based
#   neu backend loi/JSON khong hop le — khong bao gio crash.
CLAIM_EXTRACTION_MODE = _cfg.get("CLAIM_EXTRACTION_MODE", "rule_based")

# Chi dung khi CLAIM_EXTRACTION_MODE = "llm":
#   "ollama"     -> chay model LOCAL qua Ollama, KHONG co gi roi may, khong
#                   dung den Scope/zero-trust (khac han remote_api). KHUYEN
#                   DUNG neu may da cai Ollama.
#   "remote_api" -> goi API ngoai (OpenAI-compatible) — CLAIM SE ROI MAY, can
#                   cap nhat Scope/Threat Model neu bat, khong phai mac dinh.
CLAIM_EXTRACTION_LLM_BACKEND = _cfg.get("CLAIM_EXTRACTION_LLM_BACKEND", "ollama")

OLLAMA_MODEL = _cfg.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST = _cfg.get("OLLAMA_HOST", "http://localhost:11434")

# Chi dung khi CLAIM_EXTRACTION_LLM_BACKEND = "remote_api" — set bien moi
# truong CFEDRAG_REMOTE_LLM_API_KEY (khuyen dung), hoac dien REMOTE_LLM_API_KEY
# trong client_config.txt (fallback, KHONG khuyen dung cho key that):
REMOTE_LLM_API_KEY = _os.environ.get("CFEDRAG_REMOTE_LLM_API_KEY") or _cfg.get("REMOTE_LLM_API_KEY", "")
REMOTE_LLM_BASE_URL = _cfg.get("REMOTE_LLM_BASE_URL", "https://api.openai.com/v1")
REMOTE_LLM_MODEL = _cfg.get("REMOTE_LLM_MODEL", "gpt-4o-mini")


# ------------------------------------------------------------------
# FL Calibration cho Verifier news/textbook (Hướng B, 2026-10-14)
# ------------------------------------------------------------------
# Nối LoRA/FL (học từ feedback người dùng) vào verdict của NewsVerifier/
# TextbookVerifier theo kiểu CHỈ HẠ độ tin cậy — xem nlp_engine/fl_calibration.py.
# MẶC ĐỊNH TẮT (false) -> hành vi + số liệu eval hiện có giữ nguyên 100%, giống
# cách cov_backend của Chain-of-Verification mặc định tắt. Bật trong
# client_config.txt: FL_CALIBRATION_ENABLED=true
FL_CALIBRATION_ENABLED = _cfg.get("FL_CALIBRATION_ENABLED", "false").strip().lower() == "true"
# LoRA sigmoid output = P(hallucination). Nếu verdict CONFIRMED_FALSE nhưng
# P(hall) <= LOW (LoRA đã học từ feedback rằng loại claim này thường KHÔNG sai)
# -> hạ confidence. Ngược lại CONFIRMED_TRUE nhưng P(hall) >= HIGH -> hạ confidence.
FL_CALIBRATION_LOW = float(_cfg.get("FL_CALIBRATION_LOW", "0.2"))
FL_CALIBRATION_HIGH = float(_cfg.get("FL_CALIBRATION_HIGH", "0.8"))
# Hệ số nhân confidence khi LoRA bất đồng với verdict (0 < f < 1).
FL_CALIBRATION_PENALTY = float(_cfg.get("FL_CALIBRATION_PENALTY", "0.6"))
# Nếu sau khi hạ, confidence < ngưỡng này -> verdict chuyển thành
# INSUFFICIENT_EVIDENCE (thà nói chưa đủ căn cứ còn hơn kết luận chắc chắn sai).
FL_CALIBRATION_ABSTAIN_BELOW = float(_cfg.get("FL_CALIBRATION_ABSTAIN_BELOW", "50.0"))
