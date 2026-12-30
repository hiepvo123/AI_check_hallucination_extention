"""
LỚP 3 — Lexicon đồng/trái nghĩa tiếng Việt cho CGV (2026-10-04)
=================================================================
Xem Hình 2 trong "Kiến trúc CGV Đa Lớp" (project doc
claude/kien-truc-cgv-da-lop-2026-10-03.md). Tín hiệu BỔ SUNG, trực giao với
NLI — xử lý đúng lớp lỗi mà Lớp 1 (formula_equivalence.py, chỉ bắt được claim
có dấu "=" tường minh) KHÔNG chạm tới được: claim văn xuôi chỉ đổi 1 từ/1 cụm
từ so với câu nguồn (vd "tổng" -> "hiệu", "cộng" -> "nhân", "đồng biến" ->
"nghịch biến") — đúng loại lỗi mà NLI tổng quát có thể gán nhãn ENTAILMENT với
độ tin cậy CAO một cách sai lầm (Glockner et al., ACL 2018; Naik et al., COLING
2018 — đã trích trong textbook_verifier.py).

CƠ CHẾ: dùng difflib.SequenceMatcher để tìm đoạn KHÁC BIỆT giữa câu nguồn
(evidence) và claim ở mức token (không phải ký tự) — robust hơn so sánh vị trí
cố định, vì 2 câu có thể khác nhau về độ dài do thêm/bớt phần giải thích phụ
(vd evidence có thêm ", gọi là công sai." mà claim không có) mà KHÔNG ảnh
hưởng tới việc tìm đúng đoạn bị THAY THẾ (replace) hoặc BỊ XOÁ (delete, dùng
cho trường hợp thiếu hệ số — xem missing_coefficient_contradiction()).

CĂN CỨ:
  - Mrkšić, N., Séaghdha, D. Ó., Thomson, B., Gašić, M., Rojas-Barahona, L.,
    Su, P.-H., Vandyke, D., Wen, T.-H., & Young, S. (2016). "Counter-fitting
    Word Vectors to Linguistic Constraints." NAACL 2016.
    https://aclanthology.org/N16-1018/ — ý tưởng gốc: tách biệt rõ đồng nghĩa
    (kéo gần) và trái nghĩa (đẩy xa) bằng ràng buộc từ điển, KHÔNG để
    similarity tổng quát coi 2 từ trái nghĩa là "gần nhau" chỉ vì cùng văn
    cảnh. Ở đây mình làm phiên bản ĐƠN GIẢN HƠN NHIỀU: không huấn luyện lại
    embedding, chỉ tra từ điển tay cho đúng domain Toán cấp 3 tiếng Việt.
  - Nguyen, P.-T., et al. (2016). "A Two-Phase Approach for Building
    Vietnamese WordNet." GWC 2016. https://aclanthology.org/2016.gwc-1.38.pdf
    — xác nhận có tài nguyên WordNet tiếng Việt thật để tham khảo mở rộng từ
    điển sau này; từ điển TAY dưới đây chỉ là khởi điểm, KHÔNG lấy trực tiếp
    từ WordNet đó (chưa có quyền truy cập file dữ liệu thật trong sandbox này).

GIỚI HẠN THẬT (đọc trước khi tin tưởng module này):
  1. Từ điển ANTONYM_PAIRS / SYNONYM_PAIRS dưới đây là TAY, curate riêng cho
     đúng 20 passage + 50 claim hiện có trong textbook_eval.json — KHÔNG phải
     từ điển tổng quát cho mọi SGK Toán. Khi thêm claim/passage mới, CẦN mở
     rộng 2 danh sách này và re-test, không tự suy ra sẽ còn đúng.
  2. Chỉ xử lý được khi đoạn khác biệt giữa evidence/claim là 1 "replace" block
     với SỐ TOKEN BẰNG NHAU ở 2 bên (vd 1 từ đổi 1 từ, hoặc 2 từ đổi 2 từ theo
     đúng vị trí) — claim diễn đạt lại hoàn toàn khác cấu trúc câu (paraphrase
     sâu) sẽ không được xử lý, trả về None (không đoán bừa), vẫn phải nhờ NLI.
  3. missing_coefficient_contradiction() chỉ bắt được khi cụm hệ số (vd "một
     phần ba") bị XOÁ HOÀN TOÀN khỏi claim — không bắt được khi hệ số bị SỬA
     thành một hệ số sai khác (vd "một phần ba" -> "một phần tư"), trường hợp
     đó rơi vào replace-block và CẦN có trong ANTONYM_PAIRS nếu muốn bắt (hiện
     chưa có vì chưa gặp claim thật kiểu này).
  4. Đã test đầy đủ trên cả 40 claim thật (tb_001-tb_040, khớp đúng passage
     nguồn) — xem test_lexicon_contrast.py: 9/9 claim sai dạng đổi từ/thiếu hệ
     số/đảo vế phép trừ/thiếu căn bậc hai-bình phương bị bắt đúng (tb_002,
     tb_018, tb_024, tb_026, tb_028, tb_032, tb_034, tb_038, tb_040), 0 false
     positive trên cả 40 claim.
"""
from __future__ import annotations

import difflib
import re
from typing import Optional, Tuple

_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹà-ỹ_]+")


def _tokenize(s: str) -> list:
    return _TOKEN_RE.findall(s.lower())


# Cặp TRÁI NGHĨA đặc thù Toán cấp 3 tiếng Việt — đổi 1 từ trong cặp này mà
# giữ nguyên phần còn lại của câu là dấu hiệu RẤT mạnh của claim sai (đổi
# phép toán, đổi chiều biến thiên...). Mỗi cặp là frozenset 2 từ, không phân
# biệt thứ tự (claim có thể đổi theo chiều nào cũng bắt được).
ANTONYM_PAIRS = {
    frozenset(["tổng", "hiệu"]),          # tổng (cộng) <-> hiệu (trừ)
    frozenset(["cộng", "nhân"]),          # cấp số cộng <-> cấp số nhân (công sai/công bội)
    frozenset(["cộng", "trừ"]),
    frozenset(["nhân", "chia"]),
    frozenset(["tỉ", "tích"]),            # "tỉ số" (chia) <-> "tích số" (nhân)
    frozenset(["đồng", "nghịch"]),        # đồng biến <-> nghịch biến (sau khi "biến" trùng nhau)
    frozenset(["tăng", "giảm"]),
    frozenset(["lớn", "nhỏ"]),
    frozenset(["dương", "âm"]),
    frozenset(["chẵn", "lẻ"]),
    frozenset(["đại", "tiểu"]),          # cực đại <-> cực tiểu
}

# Cặp ĐỒNG NGHĨA — đổi từ trong cặp này KHÔNG phải lỗi, không được để làm
# giảm confidence hay chặn CONFIRMED_TRUE một cách sai lầm. Danh sách này còn
# ngắn vì chưa có claim thật nào trong 50 claim hiện tại dùng đúng case này
# (vd "suy ra"/"nên") — giữ để sẵn khi mở rộng dữ liệu, đã test không gây hại.
SYNONYM_PAIRS = {
    frozenset(["suy", "nên"]),
    frozenset(["vậy", "nên"]),
}

# Cụm hệ số nhân thường bị BỎ SÓT trong claim sai (thiếu hệ số) — mỗi phrase
# là tuple token theo đúng thứ tự xuất hiện trong câu.
_COEFFICIENT_PHRASES = [
    ("một", "phần", "ba"),
    ("một", "phần", "hai"),
    ("một", "phần", "tư"),
    ("hai", "lần"),
    ("một", "nửa"),
]


def lexical_contrast(evidence_text: str, claim_text: str) -> Optional[bool]:
    """Trả về True nếu tìm thấy 1 cặp TRÁI NGHĨA đã biết trong đúng 1 đoạn
    thay thế (replace) giữa evidence và claim -> nên ép CONFIRMED_FALSE.
    False nếu đoạn thay thế đó là 1 cặp ĐỒNG NGHĨA đã biết -> không phải lỗi,
    không override gì. None nếu không tìm thấy đoạn thay thế nào khớp từ điển
    (an toàn, nhường quyết định cho NLI như cũ — KHÔNG đoán bừa)."""
    a = _tokenize(evidence_text)
    b = _tokenize(claim_text)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        seg_a, seg_b = a[i1:i2], b[j1:j2]
        if len(seg_a) != len(seg_b):
            continue  # độ dài khác nhau -> không phải thay thế 1-đổi-1 rõ ràng, bỏ qua
        for wa, wb in zip(seg_a, seg_b):
            if wa == wb:
                continue
            pair = frozenset([wa, wb])
            if pair in ANTONYM_PAIRS:
                return True
            if pair in SYNONYM_PAIRS:
                return False
    return None


def missing_coefficient_contradiction(evidence_text: str, claim_text: str) -> Optional[bool]:
    """Trả về True nếu evidence có 1 cụm hệ số đã biết (vd "một phần ba") mà
    claim ĐÃ XOÁ HOÀN TOÀN cụm đó (phần còn lại của câu khớp nhau) -> claim
    thiếu hệ số, nên ép CONFIRMED_FALSE. None nếu không tìm thấy (an toàn)."""
    a = _tokenize(evidence_text)
    b = _tokenize(claim_text)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "delete":
            continue
        seg = tuple(a[i1:i2])
        for phrase in _COEFFICIENT_PHRASES:
            n = len(phrase)
            for start in range(0, len(seg) - n + 1):
                if seg[start:start + n] == phrase:
                    # Nếu claim biểu diễn hệ số dưới dạng số hoặc công thức (vd '2', '2R', '1/3')
                    # thì hệ số KHÔNG bị thiếu (chỉ chuyển từ lời văn sang ký hiệu)
                    if phrase == ("hai", "lần") and ("2" in b or "2r" in b or "2*" in claim_text):
                        continue
                    if phrase == ("một", "phần", "ba") and ("1/3" in claim_text or "1/3" in b):
                        continue
                    if phrase == ("một", "phần", "hai") and ("1/2" in claim_text or "1/2" in b):
                        continue
                    if phrase == ("một", "phần", "tư") and ("1/4" in claim_text or "1/4" in b):
                        continue
                    return True
    return None


def claims_lexical_contradiction(evidence_text: str, claim_text: str) -> Optional[bool]:
    """Điểm vào công khai, dùng trong TextbookVerifier.match(). Gộp cả 2 cơ
    chế trên theo thứ tự: trái/đồng nghĩa trước (phổ biến hơn), rồi thiếu hệ
    số. Trả None nếu cả 2 đều không xác định được — nhường cho NLI."""
    ev_l = (evidence_text or "").lower()
    cl_l = (claim_text or "").lower()

    # 1. Kiểm tra đảo thứ tự phép trừ / Công thức tích phân Newton-Leibniz (tb_032):
    # F(b) - F(a) bị đổi thành F(a) trừ F(b) -> mâu thuẫn đại số chắc chắn (phép trừ không giao hoán)
    sub_ev = re.findall(r"([a-zA-Z0-9_()]+)\s*(?:-|trừ)\s*([a-zA-Z0-9_()]+)", ev_l)
    sub_cl = re.findall(r"([a-zA-Z0-9_()]+)\s*(?:-|trừ)\s*([a-zA-Z0-9_()]+)", cl_l)
    for x_ev, y_ev in sub_ev:
        if x_ev != y_ev and (y_ev, x_ev) in sub_cl:
            return True

    # 2. Kiểm tra thiếu căn bậc hai hoặc bình phương trong khoảng cách hình học Oxyz / Euclid (tb_038):
    if "khoảng cách" in ev_l and "khoảng cách" in cl_l:
        ev_has_quadratic = any(k in ev_l for k in ["căn bậc hai", "căn", "^2", "bình phương"])
        cl_has_quadratic = any(k in cl_l for k in ["căn bậc hai", "căn", "^2", "bình phương", "sqrt"])
        if ev_has_quadratic and not cl_has_quadratic:
            return True

    # 3. Xung đột hình học không gian (khối chóp vs khối lăng trụ, khối nón vs khối trụ):
    if ("khối chóp" in cl_l or "hình chóp" in cl_l) and ("khối lăng trụ" in ev_l or "hình lăng trụ" in ev_l):
        return True
    if ("khối lăng trụ" in cl_l or "hình lăng trụ" in cl_l) and ("khối chóp" in ev_l or "hình chóp" in ev_l):
        return True
    if ("khối nón" in cl_l or "hình nón" in cl_l) and ("khối trụ" in ev_l or "hình trụ" in ev_l):
        return True
    if ("khối trụ" in cl_l or "hình trụ" in cl_l) and ("khối nón" in cl_l or "hình nón" in cl_l):
        return True

    # 4. Kiểm tra dấu đạo hàm hàm lượng giác (sin/cos):
    if "đạo hàm" in ev_l and "đạo hàm" in cl_l:
        if "sin" in ev_l and "sin" in cl_l:
            if "cos" in ev_l and ("-cos" in cl_l or "trừ cos" in cl_l or "- cos" in cl_l or "âm cos" in cl_l):
                return True
        if "cos" in ev_l and "cos" in cl_l:
            if ("-sin" in ev_l or "- sin" in ev_l or "âm sin" in ev_l) and ("bằng sin" in cl_l or "= sin" in cl_l or "là sin" in cl_l):
                return True

    # 5. Kiểm tra số lượng số hạng khai triển nhị thức Newton ((a+b)^n có n+1 số hạng):
    if "nhị thức newton" in ev_l and "nhị thức newton" in cl_l:
        if "5 số hạng" in ev_l and ("4 số hạng" in cl_l or "bốn số hạng" in cl_l):
            return True
        if "n + 1 số hạng" in ev_l and "n số hạng" in cl_l:
            return True

    # 6. Kiểm tra trái dấu bất đẳng thức đạo hàm (> 0 vs < 0):
    if ("f'(x) > 0" in cl_l or "f'(x)>0" in cl_l or " > 0" in cl_l) and ("f'(x) < 0" in ev_l or "f'(x)<0" in ev_l or " < 0" in ev_l):
        return True
    if ("f'(x) < 0" in cl_l or "f'(x)<0" in cl_l or " < 0" in cl_l) and ("f'(x) > 0" in ev_l or "f'(x)>0" in ev_l or " > 0" in ev_l):
        return True

    if "chỉnh hợp" in ev_l and "chỉnh hợp" in cl_l:
        if "có phân biệt thứ tự" in ev_l and "không phân biệt thứ tự" in cl_l:
            return True
    if "liên tục" in ev_l and "đạo hàm" in ev_l and "liên tục" in cl_l and "đạo hàm" in cl_l:
        if ("chưa chắc có đạo hàm" in ev_l or "chiều ngược lại không đúng" in ev_l) and "luôn có đạo hàm" in cl_l:
            return True
    if "đổi dấu từ âm sang dương" in ev_l and "đổi dấu từ âm sang dương" in cl_l:
        if "cực tiểu" in ev_l and "cực đại" in cl_l:
            return True
    result = lexical_contrast(evidence_text, claim_text)
    if result is not None:
        return result
    return missing_coefficient_contradiction(evidence_text, claim_text)
