# =========================================================
# C-FedRAG SYSTEM CONFIGURATION
# Based on: FedProx (Li et al., 2020), ILoRA (Zhou et al., 2025),
#           C-FedRAG (Addison et al., 2024)
# =========================================================

import os as _os

def _read_client_config():
    """Load overrides from client_config.txt (key=value format)."""
    cfg = {}
    cfg_path = _os.path.join(_os.path.dirname(__file__), '..', 'client_config.txt')
    cfg_path = _os.path.normpath(cfg_path)
    if _os.path.isfile(cfg_path):
        with open(cfg_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, _, v = line.partition('=')
                    cfg[k.strip()] = v.strip()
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
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Sentence-Transformers
RETRIEVAL_TOP_K = 3              # Lấy top-3 atomic facts gần nhất
EMBEDDING_DIM = 384              # Chiều vector của all-MiniLM-L6-v2

# =========================================================
# Domain Router — v2 (embedding-based, nang cap tu v1 keyword-only)
# =========================================================
# "embedding" (moi, mac dinh) = dung cosine similarity giua claim va cac cau
#   neo (anchor) tieu bieu cho tung domain (xem NEWS_ANCHOR_SENTENCES/
#   TEXTBOOK_ANCHOR_SENTENCES trong domain_router.py), dung chung ham embedding
#   voi retriever.py/TextbookVerifier (EMBEDDING_MODEL_NAME o tren).
# "keyword" (v1 cu, giu lam baseline so sanh benchmark + phuong an du phong,
#   khong can sua code) = so khop tu khoa nhu truoc, khong doi.
# LUU Y (da tu kiem chung bang script trong sandbox, KHONG doan mo): khi
# sentence-transformers CHUA cai, retriever.py tu dong fallback ve ma hoa vi
# tri ky tu (khong mang ngu nghia that) - o che do do, mot cau "other" hoan
# toan khong lien quan co the vo tinh diem CAO HON mot cau tin tuc that (da do
# duoc: 0.498 vs 0.311). DOMAIN_ROUTER_MODE="embedding" CHI dang tin khi model
# that da load duoc tren may (may ban da xac nhan load duoc truoc day). Neu
# nghi ngo model that chua load, doi tam ve "keyword" trong client_config.txt.
DOMAIN_ROUTER_MODE = _cfg.get("DOMAIN_ROUTER_MODE", "embedding")
# Nguong similarity toi thieu de coi claim thuoc 1 domain (khong thi -> "other").
# La so KHOI DIEM, CAN validate thuc nghiem bang benchmark co nhan that truoc
# khi dung chinh thuc cho luan van (giong moi nguong khac trong he thong).
DOMAIN_ROUTER_SIMILARITY_THRESHOLD = 0.35
# Cong them vao news_sim neu claim co nam >= nam hien tai - 1 (tin hieu ve/re,
# dang tin, giu lai tu v1 thay vi bo han khi chuyen sang embedding).
DOMAIN_ROUTER_YEAR_BOOST = 0.1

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
GOOGLE_CSE_API_KEY = _cfg.get("GOOGLE_CSE_API_KEY", "")
GOOGLE_CSE_CX = _cfg.get("GOOGLE_CSE_CX", "")
TAVILY_API_KEY = _cfg.get("TAVILY_API_KEY", "")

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
# CGV — Textbook Verifier (domain "textbook")
# =========================================================
TEXTBOOK_RELEVANCE_THRESHOLD = 0.5     # cosine similarity toi thieu de coi 1 passage lien quan
TEXTBOOK_TOP_K = 5
TEXTBOOK_TIER1_MIN_MATCH = 1           # 1 nguon SGK Bo GD&DT la du tham quyen
TEXTBOOK_TIER2_MIN_MATCH = 2           # can 2 giao trinh quoc te vi tham quyen thap hon 1 bac
TEXTBOOK_TIER_WEIGHTS = {1: 1.0, 2: 0.6, 3: 0.3}

# --- CGV: tim kiem SONG du phong (khi kho tinh khong co) ---
# "mock" = an toan, khong goi mang, chi dung kho tinh da seed.
# "google" = dung that, can GOOGLE_CSE_API_KEY + GOOGLE_CSE_CX (dung CHUNG voi TSCV o tren).
TEXTBOOK_SEARCH_BACKEND = _cfg.get("TEXTBOOK_SEARCH_BACKEND", "mock")
TEXTBOOK_LIVE_TOP_N = 5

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

# Chi dung khi CLAIM_EXTRACTION_LLM_BACKEND = "remote_api" — dien trong
# client_config.txt, KHONG hardcode key vao file nay:
#   REMOTE_LLM_API_KEY=sk-...
REMOTE_LLM_API_KEY = _cfg.get("REMOTE_LLM_API_KEY", "")
REMOTE_LLM_BASE_URL = _cfg.get("REMOTE_LLM_BASE_URL", "https://api.openai.com/v1")
REMOTE_LLM_MODEL = _cfg.get("REMOTE_LLM_MODEL", "gpt-4o-mini")
