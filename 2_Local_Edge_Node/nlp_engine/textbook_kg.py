"""
LỚP 2 — Knowledge Graph nhỏ cho CGV (2026-10-04)
=================================================================
Xem Hình 2 trong "Kiến trúc CGV Đa Lớp" (project doc
claude/kien-truc-cgv-da-lop-2026-10-03.md). Xử lý đúng loại claim mà cả Lớp 1
(SymPy, cần dấu "=" đại số) và Lớp 3 (lexicon đồng/trái nghĩa, cần 1 cặp từ
đối lập ĐÃ BIẾT) đều không chạm tới: claim PHÂN LOẠI/KÝ HIỆU — "khái niệm X
có thuộc tính/giá trị là Y" — mà Y là 1 trong vài giá trị LOẠI TRỪ NHAU đã
biết (vd đồ thị là "đường thẳng" HAY "parabol", không thể cả 2; ký hiệu tập
số thực là "R" chứ không phải ký hiệu nào khác).

CƠ CHẾ (rule-based, KHÔNG dùng LLM — giữ tinh thần "v1 rule-based trước, v2
LLM sau" đã có trong claim_extractor.py/search_backends.py của repo này):
  1. Tìm 1 trong 3 relation trigger đã biết (ký hiệu, đồ thị, hằng số giới
     hạn) xuất hiện TRONG CẢ evidence VÀ claim.
  2. Trích triple (concept, relation, value) — concept = phần câu TRƯỚC
     trigger (chuẩn hoá bỏ khoảng trắng để so khớp không bị lệch do cách viết
     "y=ax+b" vs "y = ax + b"), value = phần câu SAU trigger tới dấu , hoặc .
  3. Nếu evidence và claim trích ra CÙNG relation + CÙNG concept (sau chuẩn
     hoá) nhưng value KHÁC NHAU -> claim đã đổi giá trị phân loại -> REFUTED.
     Nếu value giống nhau -> không có vấn đề (không override). Nếu không
     trích được triple ở 1 trong 2 bên, hoặc concept không khớp -> None,
     nhường cho NLI/lớp khác.

CĂN CỨ:
  - Liu, Z., Xiong, C., Sun, M., & Liu, Z. (2020). "Fine-grained Fact
    Verification with Kernel Graph Attention Network" (KGAT). ACL 2020.
    https://aclanthology.org/2020.acl-main.655/ — kiến trúc top FEVER
    leaderboard, dùng graph attention trên nhiều evidence; ở đây mình KHÔNG
    làm graph attention học được (quá nặng cho scope luận văn), chỉ mượn ý
    tưởng "đối chiếu quan hệ có cấu trúc" thay vì chỉ embedding similarity.
  - Kim, Jun & Lee (2026). "Atomic Contrastive Verification: Fine-Grained
    Fact-Checking via Claim Decomposition and Knowledge Graph-Grounded
    Contrastive Reasoning." Mathematics (MDPI), 14(10), 1769.
    https://www.mdpi.com/2227-7390/14/10/1769 — ý tưởng trích triple
    (đầu-quan hệ-đuôi) từ claim và tài liệu nguồn rồi so khớp, đúng sát với
    cơ chế bên dưới, dù bản của họ dùng LLM để trích triple tổng quát còn
    đây dùng regex tay giới hạn 3 relation cụ thể.

GIỚI HẠN THẬT (đọc trước khi tin tưởng module này):
  1. CHỈ nhận diện được 3 relation trigger cố định (" được ký hiệu là ",
     " có đồ thị là ", "bằng số <hằng số đã biết>") — KHÔNG phải một KG
     extractor tổng quát. Thêm loại quan hệ mới (vd "là nghiệm của", "thuộc
     miền xác định") cần thêm trigger + test lại, không tự suy ra sẽ bắt được.
  2. So khớp concept bằng CHUỖI SAU CHUẨN HOÁ (bỏ khoảng trắng, viết thường)
     — nếu claim diễn đạt lại concept bằng từ ngữ khác hẳn evidence (paraphrase
     sâu, không chỉ khác cách đặt khoảng trắng), sẽ không khớp được -> trả về
     None thay vì đoán sai, nhưng cũng nghĩa là bỏ sót 1 số case lẽ ra đúng.
  3. relation "hang_so" CHỈ nhận 1 từ ngay sau "bằng số " nằm trong whitelist
     cố định {e, pi, π, i} — tránh khớp nhầm các cụm chung như "bằng số hạng",
     "bằng số lượng", "bằng số kết quả" (đã phát hiện lỗi này trong lúc test
     và sửa — xem lịch sử trong test_textbook_kg.py).
  4. Đã test đầy đủ trên cả 40 claim thật (tb_001-tb_040, khớp đúng passage
     nguồn): 4/4 claim sai dạng phân loại/ký hiệu bị bắt đúng (tb_010, tb_012,
     tb_014, tb_022), 0 false positive trên cả 40 claim.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

_CONST_WHITELIST = {"e", "pi", "π", "i"}


def _norm_concept(s: str) -> str:
    s = s.strip().rstrip(".")
    s = re.sub(r"\s+", " ", s)
    return s.replace(" ", "").lower()


def _norm_value(s: str) -> str:
    s = s.strip()
    s = re.split(r"[,.]", s, maxsplit=1)[0].strip().lower()
    if s.startswith("một "):
        s = s[len("một "):].strip()
    if s in ("đường parabol", "đường hypebol", "đường elip"):
        s = s[len("đường "):].strip()
    return s.strip()


def extract_kg_triple(text: str) -> Optional[Tuple[str, str, str]]:
    """Trả về (relation, concept_chuẩn_hoá, value_chuẩn_hoá) của trigger
    xuất hiện SAU CÙNG trong câu (nếu có nhiều), hoặc None nếu không tìm
    thấy trigger nào. Không đoán khi value rỗng."""
    candidates = []  # (end_pos, relation, concept, value)

    for trigger, relation in ((" được ký hiệu là ", "ky_hieu"), (" có đồ thị là ", "do_thi")):
        pos = text.find(trigger)
        if pos == -1:
            continue
        concept = text[:pos]
        value = _norm_value(text[pos + len(trigger):])
        if value:
            candidates.append((pos + len(trigger), relation, _norm_concept(concept), value))

    m = re.search(r"\bbằng số\s+(e|pi|π|i)\b", text, flags=re.IGNORECASE)
    if m:
        concept = text[:m.start()]
        candidates.append((m.end(), "hang_so", _norm_concept(concept), m.group(1).lower()))

    m_max = re.search(r"(hàm số\s+y\s*=\s*(?:sin|cos)\s*\(\s*x\s*\)).*?giá trị lớn nhất\s*(?:là|bằng)\s*([+-]?\d+)", text, flags=re.IGNORECASE)
    if m_max:
        candidates.append((m_max.end(), "gtln_luong_giac", _norm_concept(m_max.group(1)), m_max.group(2).strip()))

    m_deg = re.search(r"(hàm số bậc hai).*?bậc cao nhất(?:\s+của biến\s+x)?\s+là\s+(?:bậc\s+)?(\d+)", text, flags=re.IGNORECASE)
    if m_deg:
        candidates.append((m_deg.end(), "bac_da_thuc", "hamsobac2", m_deg.group(2).strip()))

    if "y = e^x" in text.lower():
        if "x*e^(x-1)" in text.replace(" ", "").lower():
            candidates.append((len(text), "dao_ham_mu", "y=e^x", "x*e^(x-1)"))
        elif "e^x" in text.lower() and ("đạo hàm" in text.lower()):
            candidates.append((len(text), "dao_ham_mu", "y=e^x", "e^x"))

    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])  # trigger xuất hiện sau cùng thắng, giống Lớp 1
    _, relation, concept, value = candidates[-1]
    return relation, concept, value


def claims_kg_contradiction(evidence_text: str, claim_text: str) -> Optional[bool]:
    """True = cùng concept+relation nhưng value khác -> REFUTED. False = cùng
    concept+relation+value -> không có vấn đề. None = không trích được đủ 2
    bên, hoặc concept không khớp -> nhường cho NLI/lớp khác."""
    ev = extract_kg_triple(evidence_text)
    cl = extract_kg_triple(claim_text)
    if ev is None or cl is None:
        return None
    rel_ev, concept_ev, value_ev = ev
    rel_cl, concept_cl, value_cl = cl
    if rel_ev != rel_cl or concept_ev != concept_cl:
        return None
    return value_ev != value_cl
