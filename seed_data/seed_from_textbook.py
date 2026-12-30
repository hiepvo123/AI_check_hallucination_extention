"""
Seed Data cho CGV — Textbook Passages (Toán 10-12, bộ khởi điểm)
=====================================================================
Bộ dữ liệu mẫu ban đầu để chứng minh CGV chạy được đầu-cuối, KHÔNG
phải bản số hoá đầy đủ SGK. Nội dung lấy từ kiến thức Toán phổ thông
chuẩn (chương trình GDPT 2018), gắn tier=1 (coi như trích từ SGK do
Bộ GD&ĐT phê duyệt) để test luật đồng thuận CGV.

Việc cần làm tiếp (xem framework doc mục D): thay bộ này bằng pipeline
OCR/parse thật từ file PDF SGK, gắn đúng textbook_name/publisher/nguồn.

CẬP NHẬT (2026-10-02): thêm guard chống TRÙNG LẶP khi chạy script này
nhiều lần. Bản gốc insert thẳng không kiểm tra gì — nếu vô tình chạy lại
(vd khi test evaluate_domain.py nhiều lần, hoặc quên đã seed trước đó),
mỗi passage sẽ bị nhân đôi/ba trong bảng textbook_passages, làm kết quả
evaluate_domain.py (so khớp cosine similarity) bị lệch vì có nhiều bản
sao giống hệt nhau của cùng 1 câu. Giờ seed() đọc trước danh sách text
đã có trong DB, bỏ qua passage nào đã tồn tại y hệt (so sánh text) thay
vì insert mù.

Usage:
    cd 2_Local_Edge_Node
    python ../seed_data/seed_from_textbook.py
"""

import sys
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', 'nlp_engine'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

TEXTBOOK_NAME_10 = "Toán 10 - Kết nối tri thức với cuộc sống"
TEXTBOOK_NAME_11 = "Toán 11 - Kết nối tri thức với cuộc sống"
TEXTBOOK_NAME_12 = "Toán 12 - Kết nối tri thức với cuộc sống"
PUBLISHER = "NXB Giáo dục Việt Nam"

PASSAGES = [
    # =========================================================================
    # KHỐI LỚP 10 — CHƯƠNG TRÌNH TOÁN GDPT 2018 (20 Passages)
    # =========================================================================
    ("Định lý Pytago: trong một tam giác vuông, bình phương độ dài cạnh huyền bằng "
     "tổng bình phương độ dài hai cạnh góc vuông.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Công thức nghiệm của phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) là "
     "x = (-b ± căn(b^2 - 4ac)) / 2a.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Định lý cosin trong tam giác: a^2 = b^2 + c^2 - 2bc.cos(A).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Định lý sin trong tam giác: a/sin(A) = b/sin(B) = c/sin(C) = 2R, với R là bán kính "
     "đường tròn ngoại tiếp tam giác.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Tập hợp các số thực được ký hiệu là R, bao gồm số hữu tỉ và số vô tỉ.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Hàm số bậc nhất y = ax + b (a khác 0) có đồ thị là một đường thẳng.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Hàm số bậc hai y = ax^2 + bx + c (a khác 0) có đồ thị là một parabol có tọa độ đỉnh I(-b/(2a), -Delta/(4a)).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Biệt thức của tam thức bậc hai ax^2 + bx + c là Delta = b^2 - 4ac.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Công thức diện tích tam giác Heron: S = căn(p*(p - a)*(p - b)*(p - c)), với p là nửa chu vi tam giác.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Diện tích tam giác có thể tính bằng công thức S = 1/2*a*b*sin(C) hoặc S = (a*b*c)/(4R) hoặc S = p*r.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Tích vô hướng của hai vectơ a và b được tính bằng công thức a.b = |a|*|b|*cos(a, b).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Hai vectơ a và b vuông góc với nhau khi và chỉ khi tích vô hướng của chúng bằng 0: a.b = 0.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Khoảng cách giữa hai điểm A(x1, y1) và B(x2, y2) trong mặt phẳng tọa độ Oxy là AB = căn((x2 - x1)^2 + (y2 - y1)^2).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Khoảng cách từ điểm M(x0, y0) đến đường thẳng Delta: ax + by + c = 0 là d(M, Delta) = |a*x0 + b*y0 + c| / căn(a^2 + b^2).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Phương trình đường tròn tâm I(a, b), bán kính R trong mặt phẳng Oxy có dạng: (x - a)^2 + (y - b)^2 = R^2.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Phương trình chính tắc của elip có dạng x^2/a^2 + y^2/b^2 = 1 (với a > b > 0 và b^2 = a^2 - c^2).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Phương trình chính tắc của hypebol có dạng x^2/a^2 - y^2/b^2 = 1 (với a > 0, b > 0 và c^2 = a^2 + b^2).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Số hoán vị của một tập hợp có n phần tử là P_n = n!.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Số chỉnh hợp chập k của n phần tử là A_n^k = n! / (n - k)!, trong đó có phân biệt thứ tự sắp xếp.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Số tổ hợp chập k của n phần tử là C_n^k = n! / (k! * (n - k)!), trong đó không phân biệt thứ tự chọn.", "Toán", "10", TEXTBOOK_NAME_10),

    # =========================================================================
    # KHỐI LỚP 11 — CHƯƠNG TRÌNH TOÁN GDPT 2018 (20 Passages)
    # =========================================================================
    ("Hệ thức lượng giác cơ bản: với mọi góc x, ta luôn có sin^2(x) + cos^2(x) = 1.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Công thức nhân đôi lượng giác: sin(2x) = 2*sin(x)*cos(x) và cos(2x) = cos^2(x) - sin^2(x) = 2*cos^2(x) - 1.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Công thức cộng lượng giác: cos(a - b) = cos(a)*cos(b) + sin(a)*sin(b) và cos(a + b) = cos(a)*cos(b) - sin(a)*sin(b).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Công thức cộng lượng giác sin: sin(a + b) = sin(a)*cos(b) + cos(a)*sin(b) và sin(a - b) = sin(a)*cos(b) - cos(a)*sin(b).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số y = x^n (n là số nguyên dương) là y' = n.x^(n-1).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số y = sin(x) là y' = cos(x).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số y = cos(x) là y' = -sin(x).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số y = tan(x) là y' = 1 / cos^2(x) = 1 + tan^2(x).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số mũ cơ số e: đạo hàm của y = e^x là y' = e^x.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số logarit tự nhiên: đạo hàm của y = ln(x) (với x > 0) là y' = 1/x.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Giới hạn của dãy số (1 + 1/n)^n khi n tiến ra vô cực bằng số e (xấp xỉ 2,71828).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Giới hạn cơ bản của hàm số lượng giác: giới hạn của sin(x)/x khi x tiến dần về 0 bằng 1.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Cấp số cộng là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng ngay trước nó cộng với một số không đổi d, gọi là công sai.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Số hạng tổng quát của cấp số cộng có số hạng đầu u1 và công sai d là un = u1 + (n - 1)*d.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Tổng n số hạng đầu của cấp số cộng được tính bởi công thức Sn = n*(u1 + un)/2 = n*(2*u1 + (n - 1)*d)/2.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Cấp số nhân là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng ngay trước nó nhân với một số không đổi q, gọi là công bội.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Số hạng tổng quát của cấp số nhân có số hạng đầu u1 và công bội q là un = u1 * q^(n - 1).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Xác suất của một biến cố A được tính bằng tỉ số giữa số kết quả thuận lợi cho A và tổng số kết quả có thể xảy ra, với điều kiện các kết quả đồng khả năng.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Công thức cộng xác suất cho hai biến cố xung khắc A và B: P(A hợp B) = P(A) + P(B).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Nếu đường thẳng d vuông góc với hai đường thẳng cắt nhau a và b cùng nằm trong mặt phẳng (P) thì d vuông góc với mặt phẳng (P).", "Toán", "11", TEXTBOOK_NAME_11),

    # =========================================================================
    # KHỐI LỚP 12 — CHƯƠNG TRÌNH TOÁN GDPT 2018 (20 Passages)
    # =========================================================================
    ("Nguyên hàm của hàm số f(x) = x^n (n khác -1) là F(x) = x^(n+1)/(n+1) + C.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Nguyên hàm của hàm số 1/x (với x khác 0) là F(x) = ln|x| + C.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Nguyên hàm của hàm số e^x là e^x + C; nguyên hàm của sin(x) là -cos(x) + C; nguyên hàm của cos(x) là sin(x) + C.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Tích phân xác định của hàm số f(x) trên đoạn [a, b] bằng F(b) - F(a), với F là một nguyên hàm của f.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Công thức tích phân từng phần: tích phân từ a đến b của u.dv bằng u.v lấy cận từ a đến b trừ đi tích phân từ a đến b của v.du.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Hàm số y = f(x) đồng biến trên khoảng (a, b) nếu đạo hàm f'(x) > 0 với mọi x thuộc khoảng đó.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Hàm số y = f(x) nghịch biến trên khoảng (a, b) nếu đạo hàm f'(x) < 0 với mọi x thuộc khoảng đó.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Điểm cực đại của hàm số: nếu f'(x0) = 0 và đạo hàm f'(x) đổi dấu từ dương sang âm khi đi qua x0 thì x0 là điểm cực đại của hàm số.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Đường thẳng y = y0 là tiệm cận ngang của đồ thị hàm số y = f(x) nếu giới hạn của f(x) khi x tiến ra vô cực bằng y0.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Đường thẳng x = x0 là tiệm cận đứng của đồ thị hàm số y = f(x) nếu ít nhất một trong các giới hạn một bên của f(x) khi x tiến về x0 bằng vô cực.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Logarit cơ số a của b (a > 0, a khác 1, b > 0), ký hiệu log_a(b), là số x sao cho a^x = b.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Công thức logarit của một tích: log_a(x*y) = log_a(x) + log_a(y) với x, y > 0 và a > 0, a khác 1.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối chóp bằng một phần ba diện tích đáy nhân với chiều cao: V = 1/3*B*h.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối lăng trụ có diện tích đáy B và chiều cao h được tính theo công thức V = B*h.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối cầu bán kính R được tính theo công thức V = 4/3*pi*R^3; diện tích mặt cầu bán kính R là S = 4*pi*R^2.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối nón có bán kính đáy r và chiều cao h là V = 1/3*pi*r^2*h; diện tích xung quanh khối nón là S_xq = pi*r*l.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối trụ có bán kính đáy r và chiều cao h là V = pi*r^2*h; diện tích xung quanh khối trụ là S_xq = 2*pi*r*h.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Trong không gian Oxyz, khoảng cách giữa hai điểm A(x1,y1,z1) và B(x2,y2,z2) được tính bằng căn bậc hai của (x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Khoảng cách từ điểm M0(x0, y0, z0) đến mặt phẳng (P): Ax + By + Cz + D = 0 trong không gian Oxyz là d = |A*x0 + B*y0 + C*z0 + D| / căn(A^2 + B^2 + C^2).", "Toán", "12", TEXTBOOK_NAME_12),
    ("Phương trình mặt cầu tâm I(a, b, c) bán kính R trong không gian Oxyz có dạng: (x - a)^2 + (y - b)^2 + (z - c)^2 = R^2.", "Toán", "12", TEXTBOOK_NAME_12),

    # =========================================================================
    # BỔ SUNG NÂNG CAO GDPT 2018 — TOÁN 10, 11, 12
    # =========================================================================
    ("Điều kiện cần và đủ để hai vectơ a và b (với b khác vectơ-không) cùng phương là có một số thực k sao cho a = k*b.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Khai triển nhị thức Newton: Khai triển của (a + b)^n có đúng n + 1 số hạng. Cụ thể, khai triển (a + b)^4 = a^4 + 4*a^3*b + 6*a^2*b^2 + 4*a*b^3 + b^4 có 5 số hạng; khai triển (a + b)^5 có 6 số hạng.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Định lý Viète cho phương trình bậc hai ax^2 + bx + c = 0 (a khác 0): nếu phương trình có hai nghiệm x1, x2 thì x1 + x2 = -b/a và x1*x2 = c/a.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Toạ độ trung điểm M của đoạn thẳng AB nối hai điểm A(xA, yA) và B(xB, yB) là M((xA + xB)/2, (yA + yB)/2).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Toạ độ trọng tâm G của tam giác ABC có ba đỉnh A(xA, yA), B(xB, yB), C(xC, yC) là G((xA + xB + xC)/3, (yA + yB + yC)/3).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Quy tắc tính đạo hàm của tích: Đạo hàm của tích hai hàm số u và v được tính theo công thức (u*v)' = u'*v + u*v'.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Quy tắc tính đạo hàm của thương: Đạo hàm của thương u/v (với v khác 0) được tính theo công thức (u/v)' = (u'*v - u*v') / v^2.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Phương trình tiếp tuyến của đồ thị hàm số y = f(x) tại điểm M0(x0, y0) là y = f'(x0)*(x - x0) + y0, với f'(x0) là hệ số góc tiếp tuyến.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Hai biến cố A và B được gọi là độc lập khi và chỉ khi xác suất của tích P(A giao B) = P(A)*P(B).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Tích có hướng của hai vectơ trong không gian Oxyz: Tích có hướng của hai vectơ a và b, ký hiệu [a, b], là một vectơ vuông góc với cả vectơ a và vectơ b.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Xác suất có điều kiện: Cho hai biến cố A và B với P(B) > 0. Xác suất của biến cố A khi biết biến cố B đã xảy ra là P(A|B) = P(A giao B) / P(B).", "Toán", "12", TEXTBOOK_NAME_12),
    ("Công thức Bayes: Cho hai biến cố A và B với P(B) > 0. Xác suất hậu nghiệm của biến cố A khi biết B được tính bằng P(A|B) = P(A) * P(B|A) / P(B).", "Toán", "12", TEXTBOOK_NAME_12),
    ("Công thức xác suất toàn phần: Nếu A1, A2, ..., An là một nhóm biến cố đầy đủ thì với mọi biến cố B ta có P(B) = P(A1)*P(B|A1) + P(A2)*P(B|A2) + ... + P(An)*P(B|An).", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối hộp chữ nhật có ba kích thước a, b, c là V = a*b*c; thể tích khối lập phương cạnh a là V = a^3.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Tiệm cận xiên của đồ thị hàm số: Đường thẳng y = ax + b (với a khác 0) là tiệm cận xiên của đồ thị hàm số y = f(x) nếu giới hạn của [f(x) - (ax + b)] khi x tiến ra vô cực bằng 0.", "Toán", "12", TEXTBOOK_NAME_12),
]


def _existing_texts(db_path: str) -> set:
    """Đọc trước tập text đã có trong bảng (nếu bảng đã tồn tại) để seed()
    biết passage nào cần bỏ qua — tránh insert trùng khi chạy lại script."""
    if not os.path.isfile(db_path):
        return set()
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT text FROM textbook_passages").fetchall()
        return {r[0] for r in rows}
    except sqlite3.OperationalError:
        return set()  # bảng chưa tồn tại (chưa chạy migrate_db.py) -> coi như rỗng
    finally:
        conn.close()


def seed(db_path: str | None = None):
    from textbook_verifier import TextbookPassageStore
    from configs.config import DB_FILE

    if db_path is None:
        db_path = os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', DB_FILE)
        db_path = os.path.normpath(db_path)

    store = TextbookPassageStore(db_path)
    before = store.count()
    print(f"DB: {db_path}")
    print(f"Số passage hiện có trước khi seed: {before}")

    already = _existing_texts(db_path)

    added = 0
    skipped = 0
    for text, subject, grade, textbook_name in PASSAGES:
        if text in already:
            skipped += 1
            continue
        store.add_passage(
            text=text, subject=subject, grade=grade,
            textbook_name=textbook_name, publisher=PUBLISHER,
            tier=1, source_doc="seed_from_textbook.py (starter set, chưa phải SGK số hoá đầy đủ)"
        )
        added += 1

    after = store.count()
    print(f"Đã thêm {added} passages mới, bỏ qua {skipped} passage đã có sẵn (trùng y hệt text). "
          f"Tổng số hiện có: {after}")
    if skipped:
        print("(Bỏ qua trùng lặp là chủ ý — xem CẬP NHẬT 2026-10-02 ở đầu file nếu muốn chạy lại "
              "cưỡng bức, cần xoá thủ công trong DB trước.)")


if __name__ == "__main__":
    import sys as _sys
    override_path = _sys.argv[1] if len(_sys.argv) > 1 else None
    seed(override_path)
