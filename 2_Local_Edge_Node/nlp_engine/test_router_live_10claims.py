"""
Test router v2 (embedding-based) với 10 claim thật + model sentence-transformers
THẬT trên máy bạn — script này ĐỘC LẬP, không phụ thuộc phần còn lại của repo,
chỉ cần đúng package sentence-transformers đã cài sẵn (dùng để chạy local_agent.py).

Cách chạy: mở terminal/cmd trong virtualenv đang chạy local_agent.py, rồi:
    python test_router_live_10claims.py

In ra: similarity thật của 10 claim với anchor mỗi domain, verdict router dự
đoán, so với nhãn mong đợi, và accuracy tổng — để tự kiểm tra
DOMAIN_ROUTER_SIMILARITY_THRESHOLD=0.35 trong configs/config.py có hợp lý
không trên model thật, trước khi dùng số liệu chính thức cho luận văn.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

print("Đang load model all-MiniLM-L6-v2 (lần đầu có thể mất chút thời gian)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Đã load xong.\n")


def embed(text):
    return model.encode(text, normalize_embeddings=True)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# Đúng y hệt anchor trong nlp_engine/domain_router.py — nếu bạn sửa anchor
# trong đó, nhớ sửa lại ở đây cho khớp trước khi test.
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

# 10 claim test THẬT — diễn đạt LẠI (không copy nguyên anchor) để test khả
# năng tổng quát hoá ngữ nghĩa thật của model, không phải chỉ nhận diện exact
# match. Bạn có thể sửa/thêm claim của riêng bạn vào đây để test thêm.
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

# Thử luôn vài mức threshold khác nhau, không chỉ 0.35 mặc định — để bạn thấy
# ngay threshold nào cho accuracy tốt nhất trên model thật, tự tin sửa
# DOMAIN_ROUTER_SIMILARITY_THRESHOLD trong configs/config.py nếu cần.
THRESHOLDS_TO_TRY = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

news_vecs = [embed(s) for s in NEWS_ANCHOR_SENTENCES]
book_vecs = [embed(s) for s in TEXTBOOK_ANCHOR_SENTENCES]

results = []
print(f"{'claim':55s} {'news_sim':>9s} {'book_sim':>9s} {'expected':>10s}")
for claim, expected in TEST_CLAIMS:
    v = embed(claim)
    news_sim = max(cosine(v, a) for a in news_vecs)
    book_sim = max(cosine(v, a) for a in book_vecs)
    results.append((claim, news_sim, book_sim, expected))
    print(f"{claim[:53]:55s} {news_sim:9.3f} {book_sim:9.3f} {expected:>10s}")

print("\n--- Accuracy theo từng mức threshold (để chọn threshold tốt nhất) ---")
for th in THRESHOLDS_TO_TRY:
    correct = 0
    for claim, news_sim, book_sim, expected in results:
        if news_sim < th and book_sim < th:
            pred = "other"
        elif news_sim > book_sim:
            pred = "news"
        else:
            pred = "textbook"
        correct += (pred == expected)
    print(f"threshold={th:.2f}  ->  accuracy = {correct}/{len(results)} = {100*correct/len(results):.1f}%")

print(
    "\nGhi chú: đây chỉ mới 10 claim tự viết — đủ để kiểm tra nhanh threshold có "
    "hợp lý không, KHÔNG thay thế được benchmark có nhãn thật (50-100 claim) cần "
    "xây cho luận văn. Nếu accuracy thấp bất thường ở mọi threshold, khả năng cao "
    "là model chưa load đúng (kiểm tra lại log ở trên có báo lỗi không)."
)
