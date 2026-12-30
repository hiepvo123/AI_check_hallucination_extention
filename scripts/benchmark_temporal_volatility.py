"""
Benchmark classify_volatility() — so sánh "keyword" (v1, tự đặt, KHÔNG có căn
cứ khoa học) vs "nli_entailment" (v2, Yin, Hay & Roth 2019 — xem
temporal_validity.py) — TRÊN DỮ LIỆU TIẾNG VIỆT THẬT.

TẠI SAO FILE NÀY TỒN TẠI: người dùng chỉ ra đúng — "áp dụng phương pháp
paper thì thường sẽ đúng vì đã được chứng minh" là hợp lý CHO ĐÚNG PHẠM VI
paper đó đã kiểm chứng. Yin, Hay & Roth (2019) chứng minh khung "coi nhãn là
hypothesis, đo entailment" hoạt động tốt cho zero-shot classification — NHƯNG
kiểm chứng đó chạy trên tiếng ANH, với model NLI cỡ lớn. Hệ thống này lại
dùng cross-encoder/nli-MiniLM2-L6-H768 (model NHỎ, 6 lớp, cũng tiếng Anh,
CHƯA fine-tune tiếng Việt) cho claim TIẾNG VIỆT — 2 biến số (ngôn ngữ + cỡ
model) mà chính paper KHÔNG kiểm chứng. Bản thân model này đã có sẵn 1 giới
hạn được ghi nhận ngay trong configs/config.py (NLI_MODEL_NAME): "Small NLI
models (6L) can false-positive on semantically equivalent phrases" — không
phải mình tự bịa thêm lo ngại, đây là giới hạn đã biết của CHÍNH model đang
dùng.

=> Cách duy nhất để biết "áp dụng thêm 1 tí cho phù hợp môi trường" có thực
sự giữ được độ chính xác của paper hay không là ĐO TRÊN CHÍNH MÔI TRƯỜNG ĐÓ
(claim tiếng Việt thật, từ báo/chinhphu.vn mà hệ thống đang nhắm tới) — đúng
như người dùng đề xuất. File này là công cụ đo đó.

CÁCH DÙNG:
1. Mở/soạn file CSV (mặc định: temporal_volatility_benchmark.csv, ngay cạnh
   file này). Cột bắt buộc: "claim" (câu claim tiếng Việt thật, càng đa dạng
   càng tốt: giá cả/dự báo/tỷ số VÀ số liệu đã chốt/định nghĩa/luật đã ban
   hành...) và "label" ("stable" hoặc "volatile", do CHÍNH BẠN tự đọc và gán
   nhãn — không phải máy tự sinh, để nhãn phản ánh đúng ý nghĩa "có hạn dùng
   theo thời gian hay không" như phần 10.1 của ke-hoach-ky-thuat-extension-kiem-chung.md
   mô tả).
   File CSV đi kèm CHỈ có vài dòng VÍ DỤ MINH HOẠ ĐỊNH DẠNG (đánh dấu rõ
   trong file) — KHÔNG PHẢI bộ nhãn thật, không đủ để kết luận gì — bạn cần
   tự thay bằng claim thật, càng nhiều càng đáng tin (khuyến nghị tối thiểu
   vài chục claim, lý tưởng lấy từ chính các claim bạn đã/sẽ test tay trên
   extension).
2. Chạy: python3 benchmark_temporal_volatility.py [duong_dan_file.csv]
3. Đọc kết quả: accuracy của "keyword" so với "nli_entailment" trên CHÍNH bộ
   nhãn của bạn, cộng danh sách các claim 2 mode ra KẾT QUẢ KHÁC NHAU (để tự
   soi từng ca xem mode nào đúng).

QUYẾT ĐỊNH ĐỔI MẶC ĐỊNH (TEMPORAL_VOLATILITY_MODE trong configs/config.py):
CHỈ nên đổi "keyword" -> "nli_entailment" sau khi bộ nhãn thật đủ lớn cho
thấy "nli_entailment" đạt accuracy cao hơn rõ rệt (không phải chỉ nhỉnh hơn
vài %, vì bộ nhãn nhỏ dễ nhiễu) — đây chính là kỷ luật "không đổi mặc định
khi chưa validate" đã áp dụng nhất quán cho DOMAIN_ROUTER_MODE.
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                    # .../2_Local_Edge_Node
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))   # .../FL_basic

import csv
import argparse

from nlp_engine.temporal_validity import (
    _classify_volatility_keyword, classify_volatility_nli, Volatility,
)
import nlp_engine.detector as detector

_DEFAULT_CSV = os.path.join(_HERE, "temporal_volatility_benchmark.csv")

_LABEL_MAP = {
    "stable": Volatility.STABLE, "on_dinh": Volatility.STABLE, "ổn định": Volatility.STABLE,
    "volatile": Volatility.VOLATILE, "bien_dong": Volatility.VOLATILE, "biến động": Volatility.VOLATILE,
}


def load_benchmark(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=2):  # dong 1 la header
            claim = (row.get("claim") or "").strip()
            label_raw = (row.get("label") or "").strip().lower()
            if not claim:
                continue
            label = _LABEL_MAP.get(label_raw)
            if label is None:
                print(f"CẢNH BÁO: dòng {i} có nhãn không hợp lệ ('{label_raw}') — bỏ qua. "
                      f"Nhãn hợp lệ: stable/volatile (hoặc on_dinh/bien_dong).")
                continue
            rows.append((claim, label))
    return rows


def run_benchmark(rows):
    if not rows:
        print("Không có claim hợp lệ nào để chạy benchmark — kiểm tra lại file CSV.")
        return

    detector._load_model()  # THỬ LOAD MODEL NLI THẬT (không mock — khác test_temporal_volatility_nli.py)
    nli_available = detector._model != "fallback"
    if not nli_available:
        print("=" * 70)
        print("CẢNH BÁO: model NLI CHƯA cài được (thiếu sentence-transformers hoặc")
        print("chưa tải được cross-encoder/nli-MiniLM2-L6-H768). classify_volatility_nli()")
        print("sẽ TỰ ĐỘNG lùi về keyword cho MỌI claim — 2 cột kết quả dưới đây sẽ GIỐNG")
        print("HỆT nhau, KHÔNG so sánh được gì. Cài sentence-transformers rồi chạy lại.")
        print("=" * 70)

    kw_correct = 0
    nli_correct = 0
    disagreements = []

    for claim, gold in rows:
        kw_pred = _classify_volatility_keyword(claim)
        nli_pred, debug = classify_volatility_nli(claim)

        if kw_pred == gold:
            kw_correct += 1
        if nli_pred == gold:
            nli_correct += 1
        if kw_pred != nli_pred:
            disagreements.append((claim, gold, kw_pred, nli_pred, debug))

    n = len(rows)
    print(f"\nSố claim trong benchmark: {n}")
    print(f"Accuracy 'keyword'       (v1, KHÔNG có căn cứ khoa học riêng): {kw_correct}/{n} = {kw_correct/n:.1%}")
    print(f"Accuracy 'nli_entailment' (v2, Yin, Hay & Roth 2019):          {nli_correct}/{n} = {nli_correct/n:.1%}")

    if disagreements:
        print(f"\n{len(disagreements)} claim mà 2 mode ra KẾT QUẢ KHÁC NHAU (tự soi để biết mode nào đúng hơn):")
        for claim, gold, kw_pred, nli_pred, debug in disagreements:
            gold_str = "VOLATILE" if gold == Volatility.VOLATILE else "STABLE"
            kw_str = "VOLATILE" if kw_pred == Volatility.VOLATILE else "STABLE"
            nli_str = "VOLATILE" if nli_pred == Volatility.VOLATILE else "STABLE"
            print(f"  - \"{claim}\"")
            print(f"      nhãn thật: {gold_str} | keyword: {kw_str} | nli_entailment: {nli_str} | debug: {debug}")
    else:
        print("\nKhông có claim nào 2 mode bất đồng (trên bộ nhãn hiện tại).")

    print("\n" + "=" * 70)
    if n < 30:
        print(f"LƯU Ý: bộ nhãn hiện tại chỉ có {n} claim — QUÁ NHỎ để kết luận mode nào")
        print("tốt hơn một cách đáng tin cậy (chênh 1-2 claim đã đổi % đáng kể). Khuyến")
        print("nghị mở rộng lên vài chục claim thật trước khi quyết định đổi")
        print("TEMPORAL_VOLATILITY_MODE mặc định trong configs/config.py.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", default=_DEFAULT_CSV,
                         help=f"Đường dẫn file CSV (mặc định: {_DEFAULT_CSV})")
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        print(f"Không tìm thấy file: {args.csv_path}")
        sys.exit(1)

    rows = load_benchmark(args.csv_path)
    run_benchmark(rows)
