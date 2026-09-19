"""
Seed Data từ FEVER Dataset — Nguồn học thuật chính thống
=========================================================
FEVER = Fact Extraction and VERification
Paper: Thorne et al. (2018). FEVER: a Large-scale Dataset for Fact Extraction
       and VERification. NAACL-HLT 2018.
URL:   https://fever.ai | https://huggingface.co/datasets/fever

Tại sao FEVER phù hợp cho thesis hallucination detection?
  - 185,445 claims được annotate bởi human annotators
  - Label "SUPPORTS" = claim được xác nhận là ĐÚNG dựa trên Wikipedia
  - Trực tiếp là benchmark cho fact-checking / hallucination detection
  - Cite được: "Seeded with SUPPORTS claims from FEVER (Thorne et al., 2018)"

Script này:
  1. Thử tải qua HuggingFace datasets (nếu đã cài)
  2. Fallback: tải trực tiếp file JSONL từ fever.ai
  3. Lọc claims có label == "SUPPORTS"
  4. Sample đa dạng (dedup, lọc câu quá ngắn)
  5. Load vào RAG qua /add-fact API

Usage:
    pip install datasets      # (tuỳ chọn, nếu muốn dùng HuggingFace)
    python seed_data/seed_from_fever.py

Sau đó kiểm tra:
    curl http://localhost:8000/stats
"""

import sys, os, requests, json, random, re, time, io
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

LOCAL_API = "http://localhost:8000"

# Số lượng claims muốn load (lọc từ tập lớn hơn)
TARGET_CLAIMS = 300

# Chiều dài tối thiểu / tối đa của 1 claim (ký tự)
MIN_LEN = 40
MAX_LEN = 250

# Seed để kết quả reproducible (quan trọng cho thesis)
RANDOM_SEED = 42


# ============================================================
# Source 1: HuggingFace datasets (nếu có cài)
# ============================================================

def load_from_huggingface() -> list[str]:
    """Trả về list các SUPPORTS claims từ FEVER via HuggingFace."""
    try:
        from datasets import load_dataset
        print("  [HuggingFace] Đang tải fever dataset...")
        ds = load_dataset("fever", "v1.0", split="train", trust_remote_code=True)
        claims = [
            row["claim"] for row in ds
            if row.get("label") == "SUPPORTS"
        ]
        print(f"  [HuggingFace] Tải được {len(claims)} SUPPORTS claims.")
        return claims
    except ImportError:
        print("  [HuggingFace] datasets chưa cài → thử tải trực tiếp...")
        return []
    except Exception as e:
        print(f"  [HuggingFace] Lỗi: {e} → thử tải trực tiếp...")
        return []


# ============================================================
# Source 2: Tải trực tiếp từ fever.ai (fallback)
# ============================================================

FEVER_URLS = [
    # Dev set (~19K claims, nhỏ hơn, tải nhanh)
    "https://fever.ai/download/fever/shared_task_dev.jsonl",
    # Paper dev set (phiên bản gốc trong paper)
    "https://fever.ai/download/fever/paper_dev.jsonl",
]

def load_from_direct_download() -> list[str]:
    """Tải FEVER JSONL trực tiếp và trả về SUPPORTS claims."""
    for url in FEVER_URLS:
        try:
            print(f"  [Direct] Đang tải từ {url} ...")
            r = requests.get(url, timeout=60, stream=True)
            if r.status_code != 200:
                print(f"  [Direct] HTTP {r.status_code} → thử URL khác...")
                continue

            claims = []
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if row.get("label") == "SUPPORTS" and row.get("claim"):
                        claims.append(row["claim"])
                except json.JSONDecodeError:
                    continue

            print(f"  [Direct] Tải được {len(claims)} SUPPORTS claims.")
            return claims

        except Exception as e:
            print(f"  [Direct] Lỗi: {e}")

    return []


# ============================================================
# Preprocessing
# ============================================================

def clean_and_filter(claims: list[str]) -> list[str]:
    """
    Lọc và làm sạch claims:
    - Bỏ quá ngắn / quá dài
    - Bỏ claims có ký tự đặc biệt của Wikipedia (vd: -LRB-, -RRB-)
    - Dedup (lowercase)
    """
    seen = set()
    cleaned = []
    wiki_artifacts = re.compile(r'-L[A-Z]{2}-|-R[A-Z]{2}-|\[\d+\]|<[^>]+>')

    for c in claims:
        c = c.strip()
        # Bỏ Wikipedia markup artifacts
        if wiki_artifacts.search(c):
            continue
        # Lọc độ dài
        if not (MIN_LEN <= len(c) <= MAX_LEN):
            continue
        # Dedup
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(c)

    return cleaned


def sample_diverse(claims: list[str], n: int, seed: int) -> list[str]:
    """Sample n claims với seed cố định để reproducible."""
    random.seed(seed)
    if len(claims) <= n:
        return claims
    return random.sample(claims, n)


# ============================================================
# Load vào RAG
# ============================================================

def add_fact_to_rag(fact_text: str) -> bool:
    try:
        r = requests.post(
            f"{LOCAL_API}/add-fact",
            json={"fact_text": fact_text, "source": "fever_supports"},
            timeout=8
        )
        return r.json().get("status") == "success"
    except Exception:
        return False


# ============================================================
# MAIN
# ============================================================

def seed_from_fever():
    print("=" * 65)
    print("C-FedRAG — FEVER Dataset Seed Loader")
    print("Source: Thorne et al. (2018) FEVER — NAACL-HLT")
    print(f"Target: {TARGET_CLAIMS} SUPPORTS claims → RAG knowledge base")
    print("=" * 65)

    # Kiểm tra server
    try:
        r = requests.get(f"{LOCAL_API}/health", timeout=3)
        print(f"Local Agent: {r.json()}")
    except Exception:
        print(f"\nERROR: Cannot connect to {LOCAL_API}")
        print("Please run: cd 2_Local_Edge_Node && python local_agent.py")
        return

    # Load claims
    print("\n[1/4] Tải FEVER dataset...")
    claims = load_from_huggingface()
    if not claims:
        claims = load_from_direct_download()

    if not claims:
        print("\nERROR: Không tải được FEVER dataset.")
        print("\nCó 2 cách thủ công:")
        print("  A) pip install datasets  → chạy lại script này")
        print("  B) Tải file JSON từ https://fever.ai/dataset/fever.html")
        print("     → đặt tên paper_dev.jsonl vào thư mục seed_data/")
        print("     → script sẽ tự đọc lần sau")
        return

    # Preprocessing
    print(f"\n[2/4] Lọc và làm sạch claims (từ {len(claims)})...")
    cleaned = clean_and_filter(claims)
    print(f"  Sau khi lọc: {len(cleaned)} claims hợp lệ")

    sampled = sample_diverse(cleaned, TARGET_CLAIMS, RANDOM_SEED)
    print(f"  Sampled (seed={RANDOM_SEED}): {len(sampled)} claims")

    # Preview 3 claims đầu
    print("\n[3/4] Preview 3 claims đầu tiên:")
    for i, c in enumerate(sampled[:3], 1):
        print(f"  {i}. {c}")

    # Load vào RAG
    print(f"\n[4/4] Đang load {len(sampled)} claims vào RAG...")
    added = 0
    failed = 0
    for i, claim in enumerate(sampled, 1):
        if add_fact_to_rag(claim):
            added += 1
        else:
            failed += 1
        if i % 50 == 0:
            print(f"  Progress: {i}/{len(sampled)} ({added} added, {failed} failed)")

    # Final stats
    print(f"\n{'='*65}")
    print(f"FEVER claims loaded : {added}/{len(sampled)}")
    if failed:
        print(f"Failed              : {failed} (server timeout / duplicate)")

    try:
        r = requests.get(f"{LOCAL_API}/stats", timeout=3)
        s = r.json()
        print(f"RAG database total  : {s['total_facts_in_rag']} facts")
    except Exception:
        pass

    print("=" * 65)
    print("Thesis citation:")
    print('  Thorne, J. et al. (2018). "FEVER: a Large-scale Dataset for')
    print('  Fact Extraction and VERification." NAACL-HLT 2018.')
    print('  https://fever.ai')
    print("=" * 65)


if __name__ == "__main__":
    seed_from_fever()
