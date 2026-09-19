"""
Seed Data cho CGV — Textbook Passages (Toán 10-12, bộ khởi điểm)
=====================================================================
Bộ dữ liệu mẫu ban đầu để chứng minh CGV chạy được đầu-cuối, KHÔNG
phải bản số hoá đầy đủ SGK. Nội dung lấy từ kiến thức Toán phổ thông
chuẩn (chương trình GDPT 2018), gắn tier=1 (coi như trích từ SGK do
Bộ GD&ĐT phê duyệt) để test luật đồng thuận CGV.

Việc cần làm tiếp (xem framework doc mục D): thay bộ này bằng pipeline
OCR/parse thật từ file PDF SGK, gắn đúng textbook_name/publisher/nguồn.

Usage:
    cd 2_Local_Edge_Node
    python ../seed_data/seed_from_textbook.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', 'nlp_engine'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

TEXTBOOK_NAME_10 = "Toán 10 - Kết nối tri thức với cuộc sống"
TEXTBOOK_NAME_11 = "Toán 11 - Kết nối tri thức với cuộc sống"
TEXTBOOK_NAME_12 = "Toán 12 - Kết nối tri thức với cuộc sống"
PUBLISHER = "NXB Giáo dục Việt Nam"

PASSAGES = [
    # (text, subject, grade, textbook_name)
    ("Định lý Pytago: trong một tam giác vuông, bình phương độ dài cạnh huyền bằng "
     "tổng bình phương độ dài hai cạnh góc vuông.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Công thức nghiệm của phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) là "
     "x = (-b ± căn(b^2 - 4ac)) / 2a.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Định lý cosin trong tam giác: a^2 = b^2 + c^2 - 2bc.cos(A).", "Toán", "10", TEXTBOOK_NAME_10),
    ("Định lý sin trong tam giác: a/sin(A) = b/sin(B) = c/sin(C) = 2R, với R là bán kính "
     "đường tròn ngoại tiếp tam giác.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Tập hợp các số thực được ký hiệu là R, bao gồm số hữu tỉ và số vô tỉ.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Hàm số bậc nhất y = ax + b (a khác 0) có đồ thị là một đường thẳng.", "Toán", "10", TEXTBOOK_NAME_10),
    ("Hàm số bậc hai y = ax^2 + bx + c (a khác 0) có đồ thị là một parabol.", "Toán", "10", TEXTBOOK_NAME_10),

    ("Đạo hàm của hàm số y = x^n (n là số nguyên dương) là y' = n.x^(n-1).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số y = sin(x) là y' = cos(x).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Đạo hàm của hàm số y = cos(x) là y' = -sin(x).", "Toán", "11", TEXTBOOK_NAME_11),
    ("Giới hạn của dãy số (1 + 1/n)^n khi n tiến ra vô cực bằng số e (xấp xỉ 2,71828).",
     "Toán", "11", TEXTBOOK_NAME_11),
    ("Cấp số cộng là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng "
     "ngay trước nó cộng với một số không đổi d, gọi là công sai.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Cấp số nhân là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng "
     "ngay trước nó nhân với một số không đổi q, gọi là công bội.", "Toán", "11", TEXTBOOK_NAME_11),
    ("Xác suất của một biến cố A được tính bằng tỉ số giữa số kết quả thuận lợi cho A "
     "và tổng số kết quả có thể xảy ra, với điều kiện các kết quả đồng khả năng.",
     "Toán", "11", TEXTBOOK_NAME_11),

    ("Nguyên hàm của hàm số f(x) = x^n (n khác -1) là F(x) = x^(n+1)/(n+1) + C.",
     "Toán", "12", TEXTBOOK_NAME_12),
    ("Tích phân xác định của hàm số f(x) trên đoạn [a, b] bằng F(b) - F(a), với F là "
     "một nguyên hàm của f.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Hàm số y = f(x) đồng biến trên khoảng (a, b) nếu đạo hàm f'(x) > 0 với mọi x "
     "thuộc khoảng đó.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Logarit cơ số a của b (a > 0, a khác 1, b > 0), ký hiệu log_a(b), là số x sao "
     "cho a^x = b.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Trong không gian Oxyz, khoảng cách giữa hai điểm A(x1,y1,z1) và B(x2,y2,z2) được "
     "tính bằng căn bậc hai của (x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2.", "Toán", "12", TEXTBOOK_NAME_12),
    ("Thể tích khối chóp bằng một phần ba diện tích đáy nhân với chiều cao.",
     "Toán", "12", TEXTBOOK_NAME_12),
]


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

    added = 0
    for text, subject, grade, textbook_name in PASSAGES:
        store.add_passage(
            text=text, subject=subject, grade=grade,
            textbook_name=textbook_name, publisher=PUBLISHER,
            tier=1, source_doc="seed_from_textbook.py (starter set, chưa phải SGK số hoá đầy đủ)"
        )
        added += 1

    after = store.count()
    print(f"Đã thêm {added} passages. Tổng số hiện có: {after}")


if __name__ == "__main__":
    import sys as _sys
    override_path = _sys.argv[1] if len(_sys.argv) > 1 else None
    seed(override_path)
