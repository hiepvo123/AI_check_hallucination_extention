"""
Module: Microsoft-like Group Domain Sharing Ecosystem (Domain Hub)
===================================================================
Hiện thực hóa kiến trúc Hệ sinh thái Quản trị & Chia sẻ Miền Tri thức
theo Nhóm/Tổ chức (tương tự mô hình Tenant / Workspace / Group Sharing của Microsoft 365):

1. Chuẩn đóng gói tri thức: Domain Knowledge Pack (.domainpack / JSON có mã SHA-256).
2. Quản lý Không gian làm việc nhóm (Group Workspace & Role-based Access Control: OWNER, CONTRIBUTOR, VIEWER).
3. Chia sẻ & Đồng bộ hóa tức thì (Zero-Retraining Cost):
   Thành viên trong nhóm tải và nạp tri thức mới vào máy Edge trong 1 giây mà hoàn toàn không cần train lại model nơ-ron.
4. Đóng gói 3 Domain Packs chuẩn của đề tài:
   - math_thpt_gdpt2018.domainpack (Toán học THPT)
   - legal_norms_vietnam.domainpack (Quy phạm & Xử phạt Pháp lý)
   - parent_edu_news.domainpack (Tin tức & Chính sách Phụ huynh - CLIFF / CDSI)
"""

from __future__ import annotations
import os
import json
import hashlib
import sqlite3
import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict, field


# -----------------------------------------------------------------------------
# 1. DATA STRUCTURES & PERMISSIONS
# -----------------------------------------------------------------------------

class Role:
    OWNER = "OWNER"                # Toàn quyền tạo, sửa, xoá, publish, phân quyền share
    CONTRIBUTOR = "CONTRIBUTOR"    # Được thêm fact/rule mới, đề xuất cập nhật
    VIEWER = "VIEWER"              # Chỉ đọc, sử dụng domain để xác minh trên node cá nhân


class Permission:
    PUBLIC = "public"              # Công khai cho mọi node trong hệ thống
    ORGANIZATION = "organization"  # Chỉ trong trường học / cơ quan (Tenant)
    PRIVATE_GROUP = "private_group"# Chỉ các thành viên được mời vào nhóm


@dataclass
class DomainKnowledgePack:
    id: str
    name: str
    domain_type: str               # "textbook" | "legal" | "news"
    version: str
    owner_group: str
    description: str
    created_at: str
    updated_at: str
    content: Dict[str, Any]        # passages, rules, triples, cas_formulas
    permission: str = Permission.ORGANIZATION
    integrity_hash: str = ""

    def compute_hash(self) -> str:
        """Tính toán mã băm SHA-256 bảo đảm tính toàn vẹn (tamper-proof)."""
        payload = json.dumps(self.content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def export_to_file(self, filepath: str) -> str:
        """Xuất gói tri thức ra tệp .domainpack."""
        self.integrity_hash = self.compute_hash()
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        return filepath

    @classmethod
    def load_from_file(cls, filepath: str) -> "DomainKnowledgePack":
        """Tải và xác thực tính toàn vẹn của tệp .domainpack."""
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"Không tìm thấy file: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        pack = cls(**data)
        current_hash = pack.compute_hash()
        if pack.integrity_hash and pack.integrity_hash != current_hash:
            raise ValueError(f"Cảnh báo: Domain Pack '{pack.name}' bị sai lệch mã băm (dấu hiệu sửa đổi bất hợp pháp)!")
        return pack


# -----------------------------------------------------------------------------
# 2. GROUP WORKSPACE & HUB MANAGER
# -----------------------------------------------------------------------------

class DomainHubManager:
    """
    Quản lý Trung tâm Phân phối & Chia sẻ Tri thức Miền (Domain Hub):
    - Đăng ký nhóm làm việc (Workspaces / Groups).
    - Chia sẻ Domain Pack cho các nhóm thành viên.
    - Đồng bộ nạp tri thức vào SQLite của Node cục bộ mà không cần train lại mô hình.
    """

    def __init__(self, hub_db_path: Optional[str] = None):
        if hub_db_path is None:
            here = os.path.dirname(__file__)
            hub_db_path = os.path.normpath(os.path.join(here, "..", "domain_hub_registry.db"))
        self.hub_db_path = hub_db_path
        self._init_registry()

    def _init_registry(self):
        """Khởi tạo bảng quản lý Workspace và Domain Sharing trong SQLite registry."""
        conn = sqlite3.connect(self.hub_db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS workspaces (
                workspace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                organization TEXT NOT NULL,
                owner_user TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS workspace_members (
                workspace_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                PRIMARY KEY (workspace_id, user_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS shared_domain_packs (
                pack_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                pack_path TEXT NOT NULL,
                shared_at TEXT NOT NULL,
                permission TEXT NOT NULL,
                PRIMARY KEY (pack_id, workspace_id)
            )
        """)
        conn.commit()
        conn.close()

    # -------------------------------------------------------------------------
    # WORKSPACE & MEMBER MANAGEMENT
    # -------------------------------------------------------------------------
    def create_workspace(self, workspace_id: str, name: str, organization: str, owner_user: str) -> Dict[str, Any]:
        """Tạo một Workspace cho nhóm (ví dụ: 'to_toan_thpt', 'ban_phap_che')."""
        now = datetime.datetime.now().isoformat()
        conn = sqlite3.connect(self.hub_db_path)
        cur = conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO workspaces (workspace_id, name, organization, owner_user, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (workspace_id, name, organization, owner_user, now))
        cur.execute("""
            INSERT OR REPLACE INTO workspace_members (workspace_id, user_id, role)
            VALUES (?, ?, ?)
        """, (workspace_id, owner_user, Role.OWNER))
        conn.commit()
        conn.close()
        return {"status": "success", "workspace_id": workspace_id, "name": name, "owner": owner_user}

    def add_member(self, workspace_id: str, user_id: str, role: str = Role.VIEWER) -> Dict[str, Any]:
        """Thêm thành viên vào Workspace với vai trò cụ thể."""
        conn = sqlite3.connect(self.hub_db_path)
        cur = conn.cursor()
        cur.execute("""
            INSERT OR REPLACE INTO workspace_members (workspace_id, user_id, role)
            VALUES (?, ?, ?)
        """, (workspace_id, user_id, role))
        conn.commit()
        conn.close()
        return {"status": "success", "workspace_id": workspace_id, "user_id": user_id, "role": role}

    # -------------------------------------------------------------------------
    # DOMAIN PACK SHARING
    # -------------------------------------------------------------------------
    def publish_and_share_pack(
        self,
        pack: DomainKnowledgePack,
        target_workspace_ids: List[str],
        storage_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Đóng gói và chia sẻ một Domain Pack cho danh sách các Workspace được chỉ định.
        """
        if storage_dir is None:
            storage_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "domain_packs"))
        os.makedirs(storage_dir, exist_ok=True)

        pack_file = os.path.join(storage_dir, f"{pack.id}.domainpack")
        pack.export_to_file(pack_file)

        now = datetime.datetime.now().isoformat()
        conn = sqlite3.connect(self.hub_db_path)
        cur = conn.cursor()
        for wid in target_workspace_ids:
            cur.execute("""
                INSERT OR REPLACE INTO shared_domain_packs (pack_id, workspace_id, pack_path, shared_at, permission)
                VALUES (?, ?, ?, ?, ?)
            """, (pack.id, wid, pack_file, now, pack.permission))
        conn.commit()
        conn.close()

        return {
            "status": "success",
            "pack_id": pack.id,
            "version": pack.version,
            "hash": pack.integrity_hash,
            "file_path": pack_file,
            "shared_workspaces": target_workspace_ids
        }

    # -------------------------------------------------------------------------
    # ZERO-RETRAINING SYNC TO LOCAL DATABASE
    # -------------------------------------------------------------------------
    def sync_pack_to_local_db(self, pack: DomainKnowledgePack, local_db_path: str) -> Dict[str, Any]:
        """
        Nạp tức thì toàn bộ tri thức của Domain Pack vào cơ sở dữ liệu SQLite của Node cục bộ.
        KHÔNG CẦN RETRAIN MÔ HÌNH NƠ-RON (Zero-Retraining Cost), dùng được ngay trong 1 giây.
        """
        conn = sqlite3.connect(local_db_path)
        cur = conn.cursor()

        passages_added = 0
        rules_added = 0

        # 1. Nạp passages (nếu là miền SGK / kiến thức nền tảng)
        if "passages" in pack.content and pack.content["passages"]:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS textbook_passages (
                    passage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT UNIQUE NOT NULL,
                    embedding BLOB,
                    subject TEXT,
                    grade TEXT,
                    textbook_name TEXT,
                    publisher TEXT,
                    tier INTEGER DEFAULT 1,
                    source_doc TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            embed_fn = None
            try:
                import numpy as np
                from nlp_engine.retriever import _get_embedding, _load_embed_model
                _load_embed_model()
                embed_fn = lambda s: np.asarray(_get_embedding(s), dtype=np.float32).tobytes()
            except Exception:
                embed_fn = None

            for p in pack.content["passages"]:
                text = p.get("text", "")
                subject = p.get("subject", "Toán")
                grade = p.get("grade", "12")
                tb_name = p.get("textbook_name", pack.name)
                publisher = p.get("publisher", "Bộ GD&ĐT")
                tier = p.get("tier", 1)
                vec_bytes = embed_fn(text) if (embed_fn and text) else None
                try:
                    cur.execute("""
                        INSERT OR IGNORE INTO textbook_passages (text, embedding, subject, grade, textbook_name, publisher, tier)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (text, vec_bytes, subject, grade, tb_name, publisher, tier))
                    if cur.rowcount > 0:
                        passages_added += 1
                    elif vec_bytes is not None:
                        cur.execute("""
                            UPDATE textbook_passages SET embedding = ? WHERE text = ? AND embedding IS NULL
                        """, (vec_bytes, text))
                except Exception:
                    pass

        # 2. Nạp rules / constraints (nếu là miền Pháp lý hoặc CLIFF Tin tức)
        if "rules" in pack.content and pack.content["rules"]:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS domain_shared_rules (
                    rule_id TEXT PRIMARY KEY,
                    domain_id TEXT NOT NULL,
                    rule_type TEXT NOT NULL,
                    rule_payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            now = datetime.datetime.now().isoformat()
            for r in pack.content["rules"]:
                rid = r.get("id", f"{pack.id}_{rules_added}")
                rtype = r.get("type", "general_constraint")
                rpayload = json.dumps(r, ensure_ascii=False)
                cur.execute("""
                    INSERT OR REPLACE INTO domain_shared_rules (rule_id, domain_id, rule_type, rule_payload, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (rid, pack.id, rtype, rpayload, now))
                rules_added += 1

        conn.commit()
        conn.close()

        return {
            "status": "success",
            "pack_id": pack.id,
            "passages_added": passages_added,
            "rules_added": rules_added,
            "local_db": local_db_path,
            "zero_retraining": True
        }


def load_synced_domain_rules(
    domain_prefix: Optional[str] = None,
    local_db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Đọc danh sách các quy tắc (rules) đã được đồng bộ từ các gói `.domainpack`
    trong bảng `domain_shared_rules` của SQLite cục bộ, phục vụ kiểm chứng
    Zero-Retraining trực tiếp tại `legal_contrast.py` và `news_contrast.py`.
    """
    if not local_db_path:
        try:
            from configs.config import DB_PATH
            local_db_path = DB_PATH
        except Exception:
            return []
    if not local_db_path or not os.path.exists(local_db_path):
        return []
    try:
        conn = sqlite3.connect(local_db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='domain_shared_rules'")
        if not cur.fetchone():
            conn.close()
            return []
        if domain_prefix:
            rows = cur.execute(
                "SELECT rule_payload FROM domain_shared_rules WHERE domain_id LIKE ?",
                (f"%{domain_prefix}%",),
            ).fetchall()
        else:
            rows = cur.execute("SELECT rule_payload FROM domain_shared_rules").fetchall()
        conn.close()
        rules: List[Dict[str, Any]] = []
        for (payload_str,) in rows:
            try:
                rules.append(json.loads(payload_str))
            except Exception:
                pass
        return rules
    except Exception:
        return []



# -----------------------------------------------------------------------------
# 3. BUILD 3 DEFAULT DOMAIN PACKS FOR THE THESIS
# -----------------------------------------------------------------------------

def build_default_domain_packs(output_dir: Optional[str] = None) -> Dict[str, DomainKnowledgePack]:
    """
    Đóng gói 3 Domain Packs chuẩn của đề tài nghiên cứu:
    1. Toán học THPT (GDPT 2018): 2.829 passages, công thức CAS, định lý SGK.
    2. Ngành đặc thù Pháp lý (Laws): Nghị định, khung tiền phạt, khung tù giam.
    3. Tin tức Thời sự Phụ huynh (Parent News): Ràng buộc bối cảnh CLIFF, CDSI, khử lặp TTXVN.
    """
    now = datetime.datetime.now().isoformat()

    # Pack 1: TOÁN HỌC THPT (GDPT 2018)
    math_pack = DomainKnowledgePack(
        id="math_thpt_gdpt2018",
        name="Toán Học THPT (Lớp 10, 11, 12 - GDPT 2018)",
        domain_type="textbook",
        version="2.0.0",
        owner_group="to_toan_thpt",
        description="Toàn bộ định lý, công thức đại số, giải tích, hình học không gian Oxyz và xác suất thống kê chuẩn GDPT 2018.",
        created_at=now,
        updated_at=now,
        content={
            "curriculum": "GDPT 2018",
            "grades": ["10", "11", "12"],
            "passages": [
                {
                    "text": "Điều kiện cần và đủ để hai vectơ a và b (với b khác vectơ-không) cùng phương là có một số thực k sao cho a = k*b.",
                    "subject": "Toán", "grade": "10", "textbook_name": "Toán 10 - Kết nối tri thức với cuộc sống"
                },
                {
                    "text": "Khai triển nhị thức Newton: Khai triển của (a + b)^n có đúng n + 1 số hạng.",
                    "subject": "Toán", "grade": "10", "textbook_name": "Toán 10 - Kết nối tri thức với cuộc sống"
                },
                {
                    "text": "Quy tắc tính đạo hàm của tích: Đạo hàm của tích hai hàm số u và v được tính theo công thức (u*v)' = u'*v + u*v'.",
                    "subject": "Toán", "grade": "11", "textbook_name": "Toán 11 - Kết nối tri thức với cuộc sống"
                },
                {
                    "text": "Tích có hướng của hai vectơ trong không gian Oxyz: Tích có hướng của hai vectơ a và b, ký hiệu [a, b], là một vectơ vuông góc với cả vectơ a và vectơ b.",
                    "subject": "Toán", "grade": "12", "textbook_name": "Toán 12 - Kết nối tri thức với cuộc sống"
                },
                {
                    "text": "Công thức Bayes: Cho hai biến cố A và B với P(B) > 0. Xác suất hậu nghiệm của biến cố A khi biết B được tính bằng P(A|B) = P(A) * P(B|A) / P(B).",
                    "subject": "Toán", "grade": "12", "textbook_name": "Toán 12 - Kết nối tri thức với cuộc sống"
                }
            ],
            "cas_bindings": ["integrate", "diff", "limit", "solve", "formula_equivalence"],
            "active_verifiers": ["SymPyCAS", "KnowledgeGraphTriples", "LexiconContrast", "ComputationalProofEngine"]
        }
    )

    # Pack 2: PHÁP LÝ & QUY PHẠM (LAWS)
    law_pack = DomainKnowledgePack(
        id="legal_norms_vietnam",
        name="Quy Phạm Pháp Luật & Xử Phạt Hành Chính (Laws)",
        domain_type="legal",
        version="1.5.0",
        owner_group="ban_phap_che",
        description="Khung tiền phạt, mức phạt vi phạm hành chính, thẩm quyền và căn cứ pháp lý theo các Nghị định hiện hành.",
        created_at=now,
        updated_at=now,
        content={
            "rules": [
                {
                    "id": "nd100_nong_do_con_xe_may",
                    "decree": "Nghị định 100/2019/NĐ-CP",
                    "type": "penalty_range",
                    "violation": "Vi phạm nồng độ cồn vượt quá 80 miligam/100 mililít máu khi điều khiển xe mô tô",
                    "penalty_min_vnd": 6000000,
                    "penalty_max_vnd": 8000000,
                    "license_revocation_months": [22, 24]
                },
                {
                    "id": "nd100_nong_do_con_o_to",
                    "decree": "Nghị định 100/2019/NĐ-CP",
                    "type": "penalty_range",
                    "violation": "Vi phạm nồng độ cồn kịch khung điều khiển ô tô",
                    "penalty_min_vnd": 30000000,
                    "penalty_max_vnd": 40000000,
                    "license_revocation_months": [22, 24]
                }
            ],
            "active_verifiers": ["IntervalOverlapChecking", "DecreeCitationMatcher"]
        }
    )

    # Pack 3: TIN TỨC & CHÍNH SÁCH PHỤ HUYNH (PARENT NEWS)
    parent_pack = DomainKnowledgePack(
        id="parent_edu_news",
        name="Tin Tức & Chính Sách Phụ Huynh (CLIFF / CDSI)",
        domain_type="news",
        version="1.8.0",
        owner_group="hoi_phu_huynh_va_nha_truong",
        description="Tập hợp ràng buộc ngữ cảnh (Contextual Constraints), case study VTV24 thạc sĩ, thang đo méo mó CDSI và khử lặp TTXVN.",
        created_at=now,
        updated_at=now,
        content={
            "rules": [
                {
                    "id": "vtv24_thac_si_hoc_bong",
                    "type": "contextual_constraint",
                    "case_name": "VTV24 Case Study: Quy chế thạc sĩ đi làm toàn thời gian",
                    "source_doc": "Nghị định 179 / Quy chế đào tạo thạc sĩ",
                    "required_conditions": ["thuộc diện hưởng học bổng ngân sách", "Nghị định 179"],
                    "prohibited_claim_patterns": ["cấm tất cả học viên thạc sĩ đi làm", "không được đi làm toàn thời gian"],
                    "severity": "CRITICAL_DISTORTION",
                    "cdsi_weight": 96.0
                },
                {
                    "id": "chinh_sach_hoc_phi",
                    "type": "contextual_constraint",
                    "case_name": "Chính sách miễn giảm học phí",
                    "required_conditions": ["thuộc diện hộ nghèo ở vùng sâu vùng xa", "học sinh khuyết tật"],
                    "prohibited_claim_patterns": ["miễn học phí tất cả các cấp trên toàn quốc"],
                    "severity": "CRITICAL_DISTORTION"
                }
            ],
            "syndication_threshold": 0.65,
            "continuous_decay_half_life_hours": 12.0,
            "active_verifiers": ["ContextualConstraintSet", "CDSIEngine", "EditorialSyndicationFilter"]
        }
    )

    packs = {
        "math": math_pack,
        "legal": law_pack,
        "parent_news": parent_pack
    }

    if output_dir:
        for p in packs.values():
            p.export_to_file(os.path.join(output_dir, f"{p.id}.domainpack"))

    return packs

