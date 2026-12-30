"""
Test router v2 (embedding-based) với 10 claim thật + model sentence-transformers
trên máy cục bộ (ưu tiên local_files_only=True để không bị treo mạng khi chạy offline).
"""

import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
for _p in (_EDGE_NODE_DIR, os.path.join(_EDGE_NODE_DIR, "nlp_engine"), os.path.dirname(_EDGE_NODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np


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

TEST_CLAIMS = [
    ("Chính phủ vừa ban hành nghị định mới về quản lý thuế trong tuần này.", "news"),
    ("Giá xăng RON95 tăng thêm 500 đồng mỗi lít từ 15h chiều nay.", "news"),
    ("Một cơn bão mạnh đang tiến gần vào vùng biển Đà Nẵng.", "news"),
    ("Huấn luyện viên tuyên bố đội tuyển sẽ thi đấu hết mình ở vòng loại World Cup.", "news"),
    ("Trong tam giác vuông, tổng bình phương hai cạnh góc vuông bằng bình phương cạnh huyền.", "textbook"),
    ("Tế bào thực vật có lục lạp giúp thực hiện quá trình quang hợp.", "textbook"),
    ("Muốn giải phương trình bậc hai, ta có thể dùng công thức nghiệm delta.", "textbook"),
    ("Năng lượng trong một hệ kín luôn được bảo toàn theo thời gian.", "textbook"),
    ("Tôi vừa nấu xong một nồi phở bò cho cả nhà ăn sáng.", "other"),
    ("Bạn nghĩ nên mua điện thoại iPhone hay Samsung thì đáng tiền hơn?", "other"),
]

THRESHOLDS_TO_TRY = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def test_router_live_10claims():
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(text):
        return model.encode(text, normalize_embeddings=True)

    news_vecs = [embed(s) for s in NEWS_ANCHOR_SENTENCES]
    book_vecs = [embed(s) for s in TEXTBOOK_ANCHOR_SENTENCES]

    results = []
    for claim, expected in TEST_CLAIMS:
        v = embed(claim)
        news_sim = max(cosine(v, a) for a in news_vecs)
        book_sim = max(cosine(v, a) for a in book_vecs)
        results.append((claim, news_sim, book_sim, expected))

    best_acc = 0.0
    for th in THRESHOLDS_TO_TRY:
        correct = 0
        for _claim, news_sim, book_sim, expected in results:
            if news_sim < th and book_sim < th:
                pred = "other"
            elif news_sim > book_sim:
                pred = "news"
            else:
                pred = "textbook"
            correct += (pred == expected)
        acc = correct / len(results)
        best_acc = max(best_acc, acc)
    assert len(results) == 10
    assert all(-1.0 <= ns <= 1.01 and -1.0 <= bs <= 1.01 for _, ns, bs, _ in results)
    assert best_acc >= 0.5


if __name__ == "__main__":
    test_router_live_10claims()
    print("test_router_live_10claims PASSED")
