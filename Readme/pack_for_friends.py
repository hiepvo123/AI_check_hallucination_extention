"""
Dong goi thu muc Client de gui cho ban be.
Chay: python pack_for_friends.py
Tao ra file: C_FedRAG_Client.zip (ngay ben canh thu muc nay)

Bao gom day du cac tinh nang:
  - NLI Hallucination Detection + RAG Augmentation
  - HITL Active Learning: feedback 4 loai (TP/FP/TN/FN)
  - Uncertainty badge: model khong chac → yeu cau feedback
  - Auto-trigger FL training sau FEEDBACK_TRIGGER_THRESHOLD feedbacks
  - Oversampling correction samples (x3) trong FedProx training
"""
import zipfile, os, sys
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8','utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(ROOT, "..", "C_FedRAG_Client.zip")

# Các file/thư mục cần gửi cho bạn (không cần server)
INCLUDE = [
    "1_Frontend_Extension",
    "2_Local_Edge_Node",
    "configs",
    "seed_data",
    "requirements.txt",
    "client_config.txt",    # Ban be chi sua file nay (SERVER_URL + CLIENT_ID)
    "HUONG_DAN_CAI_DAT.md",
]

# Bỏ qua các file không cần thiết
SKIP_EXT  = {".pyc", ".db"}
SKIP_DIRS = {"__pycache__", ".git", "global_storage"}

def should_skip(path):
    for d in SKIP_DIRS:
        if d in path.replace("\\", "/"):
            return True
    return os.path.splitext(path)[1] in SKIP_EXT

with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for item in INCLUDE:
        full = os.path.join(ROOT, item)
        if os.path.isfile(full):
            arc = os.path.join("C_FedRAG_Client", item)
            zf.write(full, arc)
            print(f"  + {arc}")
        elif os.path.isdir(full):
            for dirpath, _, files in os.walk(full):
                for fname in files:
                    fpath = os.path.join(dirpath, fname)
                    rel   = os.path.relpath(fpath, ROOT)
                    if should_skip(rel):
                        continue
                    arc = os.path.join("C_FedRAG_Client", rel)
                    zf.write(fpath, arc)
                    print(f"  + {arc}")

size_mb = os.path.getsize(OUTPUT) / 1024 / 1024
print(f"\nDone! => {OUTPUT}  ({size_mb:.1f} MB)")
print("Gui file nay cho ban be, ho giai nen va lam theo HUONG_DAN_CAI_DAT.md")
