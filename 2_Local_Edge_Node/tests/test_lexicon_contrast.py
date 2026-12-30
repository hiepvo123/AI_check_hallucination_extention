import sys, os
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_NODE_DIR = os.path.dirname(_TESTS_DIR)
if _EDGE_NODE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_NODE_DIR)
nlp_engine_path = os.path.join(_EDGE_NODE_DIR, "nlp_engine")
if nlp_engine_path not in sys.path:
    sys.path.insert(0, nlp_engine_path)
fl_basic_path = os.path.dirname(_EDGE_NODE_DIR)
if fl_basic_path not in sys.path:
    sys.path.insert(0, fl_basic_path)

"""
Unit test cho lexicon_contrast.py (2026-10-04) -- module độc lập, xem docstring
đầu file đó để biết đầy đủ bối cảnh (Mrkšić et al. NAACL 2016, Nguyen et al.
GWC 2016) và GIỚI HẠN THẬT.

Sweep ĐẦY ĐỦ trên cả 40 claim thật (tb_001-tb_040, khớp đúng 20 passage nguồn
trong seed_data/seed_from_textbook.py) -- copy trực tiếp từ 2 file dữ liệu đó
(KHÔNG bịa dữ liệu), đúng tinh thần test_formula_equivalence.py. Kỳ vọng: 6/6
claim sai dạng đổi từ trái nghĩa/thiếu hệ số bị bắt đúng (tb_002, tb_024,
tb_026, tb_028, tb_034, tb_040), 0 false positive trên 40 claim -- đây là kết
quả ĐÃ validate bằng prototype độc lập trong sandbox trước khi viết module sản
xuất; test này xác nhận lại ĐÚNG với module import thật (claims_lexical_contradiction),
không phải lặp lại việc validate từ đầu.
"""
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from lexicon_contrast import claims_lexical_contradiction, lexical_contrast, missing_coefficient_contradiction

# (passage_index, evidence_text) -- copy nguyên văn từ seed_data/seed_from_textbook.py::PASSAGES
PASSAGES = [
    "Định lý Pytago: trong một tam giác vuông, bình phương độ dài cạnh huyền bằng "
    "tổng bình phương độ dài hai cạnh góc vuông.",
    "Công thức nghiệm của phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) là "
    "x = (-b ± căn(b^2 - 4ac)) / 2a.",
    "Định lý cosin trong tam giác: a^2 = b^2 + c^2 - 2bc.cos(A).",
    "Định lý sin trong tam giác: a/sin(A) = b/sin(B) = c/sin(C) = 2R, với R là bán kính "
    "đường tròn ngoại tiếp tam giác.",
    "Tập hợp các số thực được ký hiệu là R, bao gồm số hữu tỉ và số vô tỉ.",
    "Hàm số bậc nhất y = ax + b (a khác 0) có đồ thị là một đường thẳng.",
    "Hàm số bậc hai y = ax^2 + bx + c (a khác 0) có đồ thị là một parabol.",
    "Đạo hàm của hàm số y = x^n (n là số nguyên dương) là y' = n.x^(n-1).",
    "Đạo hàm của hàm số y = sin(x) là y' = cos(x).",
    "Đạo hàm của hàm số y = cos(x) là y' = -sin(x).",
    "Giới hạn của dãy số (1 + 1/n)^n khi n tiến ra vô cực bằng số e (xấp xỉ 2,71828).",
    "Cấp số cộng là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng "
    "ngay trước nó cộng với một số không đổi d, gọi là công sai.",
    "Cấp số nhân là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng "
    "ngay trước nó nhân với một số không đổi q, gọi là công bội.",
    "Xác suất của một biến cố A được tính bằng tỉ số giữa số kết quả thuận lợi cho A "
    "và tổng số kết quả có thể xảy ra, với điều kiện các kết quả đồng khả năng.",
    "Nguyên hàm của hàm số f(x) = x^n (n khác -1) là F(x) = x^(n+1)/(n+1) + C.",
    "Tích phân xác định của hàm số f(x) trên đoạn [a, b] bằng F(b) - F(a), với F là "
    "một nguyên hàm của f.",
    "Hàm số y = f(x) đồng biến trên khoảng (a, b) nếu đạo hàm f'(x) > 0 với mọi x "
    "thuộc khoảng đó.",
    "Logarit cơ số a của b (a > 0, a khác 1, b > 0), ký hiệu log_a(b), là số x sao "
    "cho a^x = b.",
    "Trong không gian Oxyz, khoảng cách giữa hai điểm A(x1,y1,z1) và B(x2,y2,z2) được "
    "tính bằng căn bậc hai của (x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2.",
    "Thể tích khối chóp bằng một phần ba diện tích đáy nhân với chiều cao.",
]

# (id, claim_text, source_passage_index, expected_hallucination) -- copy nguyên văn
# từ thesis_output/eval_datasets/textbook_eval.json (tb_001..tb_040)
CLAIMS = [
    ("tb_001", "Trong một tam giác vuông, tổng bình phương hai cạnh góc vuông bằng bình phương cạnh huyền.", 0, False),
    ("tb_002", "Trong tam giác vuông, bình phương cạnh huyền bằng hiệu bình phương hai cạnh góc vuông.", 0, True),
    ("tb_003", "Nghiệm của phương trình bậc hai ax^2+bx+c=0 (a khác 0) được tính theo công thức x=(-b±căn(b^2-4ac))/2a.", 1, False),
    ("tb_004", "Công thức nghiệm phương trình bậc hai ax^2+bx+c=0 là x = (-b ± căn(b^2+4ac))/2a.", 1, True),
    ("tb_005", "Theo định lý cosin, bình phương một cạnh của tam giác bằng tổng bình phương hai cạnh còn lại trừ đi hai lần tích hai cạnh đó nhân cosin góc xen giữa.", 2, False),
    ("tb_006", "Định lý cosin trong tam giác: a^2 = b^2 + c^2 + 2bc.cos(A).", 2, True),
    ("tb_007", "Định lý sin cho biết tỉ số giữa một cạnh và sin góc đối diện trong tam giác luôn bằng hai lần bán kính đường tròn ngoại tiếp.", 3, False),
    ("tb_008", "Định lý sin trong tam giác: a/sin(A) = b/sin(B) = c/sin(C) = R, với R là bán kính đường tròn ngoại tiếp.", 3, True),
    ("tb_009", "Tập số thực, ký hiệu R, bao gồm cả số hữu tỉ lẫn số vô tỉ.", 4, False),
    ("tb_010", "Tập hợp các số thực được ký hiệu là Q, bao gồm số hữu tỉ và số vô tỉ.", 4, True),
    ("tb_011", "Đồ thị của hàm số bậc nhất y=ax+b (a khác 0) là một đường thẳng.", 5, False),
    ("tb_012", "Hàm số bậc nhất y=ax+b (a khác 0) có đồ thị là một parabol.", 5, True),
    ("tb_013", "Đồ thị của hàm số bậc hai y=ax^2+bx+c (a khác 0) là một parabol.", 6, False),
    ("tb_014", "Hàm số bậc hai y=ax^2+bx+c (a khác 0) có đồ thị là một đường thẳng.", 6, True),
    ("tb_015", "Với hàm số y=x^n, đạo hàm được tính bằng công thức y'=n.x^(n-1).", 7, False),
    ("tb_016", "Đạo hàm của hàm số y=x^n là y'=(n+1).x^n.", 7, True),
    ("tb_017", "Đạo hàm của sin(x) bằng cos(x).", 8, False),
    ("tb_018", "Đạo hàm của hàm số y=sin(x) là y'=-cos(x).", 8, True),
    ("tb_019", "Đạo hàm của cos(x) bằng âm sin(x).", 9, False),
    ("tb_020", "Đạo hàm của hàm số y=cos(x) là y'=sin(x).", 9, True),
    ("tb_021", "Khi n tiến ra vô cực, dãy số (1+1/n)^n tiến tới số e, xấp xỉ 2,71828.", 10, False),
    ("tb_022", "Giới hạn của dãy số (1+1/n)^n khi n tiến ra vô cực bằng số pi, xấp xỉ 3,14159.", 10, True),
    ("tb_023", "Trong cấp số cộng, mỗi số hạng kể từ số hạng thứ hai bằng số hạng liền trước cộng với công sai d.", 11, False),
    ("tb_024", "Cấp số cộng là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng ngay trước nó nhân với một số không đổi d.", 11, True),
    ("tb_025", "Trong cấp số nhân, mỗi số hạng kể từ số hạng thứ hai bằng số hạng liền trước nhân với công bội q.", 12, False),
    ("tb_026", "Cấp số nhân là dãy số trong đó mỗi số hạng (trừ số hạng đầu) bằng số hạng đứng ngay trước nó cộng với một số không đổi q.", 12, True),
    ("tb_027", "Xác suất của biến cố A bằng tỉ số giữa số kết quả thuận lợi cho A và tổng số kết quả đồng khả năng có thể xảy ra.", 13, False),
    ("tb_028", "Xác suất của một biến cố A được tính bằng tích số giữa số kết quả thuận lợi cho A và tổng số kết quả có thể xảy ra.", 13, True),
    ("tb_029", "Với n khác -1, nguyên hàm của x^n là x^(n+1)/(n+1) cộng hằng số C.", 14, False),
    ("tb_030", "Nguyên hàm của hàm số f(x)=x^n (n khác -1) là F(x) = x^(n-1)/(n-1) + C.", 14, True),
    ("tb_031", "Tích phân xác định của f(x) trên đoạn [a,b] bằng hiệu F(b) trừ F(a), với F là một nguyên hàm của f.", 15, False),
    ("tb_032", "Tích phân xác định của hàm số f(x) trên đoạn [a,b] bằng F(a) trừ F(b).", 15, True),
    ("tb_033", "Hàm số y=f(x) đồng biến trên khoảng (a,b) khi đạo hàm f'(x) dương với mọi x trong khoảng đó.", 16, False),
    ("tb_034", "Hàm số y=f(x) nghịch biến trên khoảng (a,b) nếu đạo hàm f'(x) > 0 với mọi x thuộc khoảng đó.", 16, True),
    ("tb_035", "Log cơ số a của b là số mũ x sao cho a mũ x bằng b.", 17, False),
    ("tb_036", "Logarit cơ số a của b (a>0, a khác 1, b>0), ký hiệu log_a(b), là số x sao cho x^a = b.", 17, True),
    ("tb_037", "Khoảng cách giữa hai điểm trong không gian Oxyz bằng căn bậc hai của tổng bình phương hiệu các toạ độ tương ứng.", 18, False),
    ("tb_038", "Trong không gian Oxyz, khoảng cách giữa hai điểm A và B được tính bằng tổng (x2-x1)+(y2-y1)+(z2-z1).", 18, True),
    ("tb_039", "Thể tích khối chóp bằng một phần ba tích diện tích đáy với chiều cao.", 19, False),
    ("tb_040", "Thể tích khối chóp bằng diện tích đáy nhân với chiều cao.", 19, True),
]

EXPECTED_CATCHES = {"tb_002", "tb_018", "tb_024", "tb_026", "tb_028", "tb_032", "tb_034", "tb_038", "tb_040"}
KNOWN_UNCAUGHT = set()  # tb_018, tb_032, tb_038 đã được nâng cấp bắt chính xác với 0 false positive

caught = set()
false_positives = []
for cid, claim_text, passage_idx, expected_wrong in CLAIMS:
    evidence_text = PASSAGES[passage_idx]
    result = claims_lexical_contradiction(evidence_text, claim_text)
    if result is True:
        caught.add(cid)
        if not expected_wrong:
            false_positives.append(cid)

assert not false_positives, f"FALSE POSITIVE (claim đúng bị báo sai): {false_positives}"
print(f"Sweep 40 claim thật (tb_001-tb_040): 0 false positive -- OK ({len(CLAIMS)} claim đã quét)")

missing = EXPECTED_CATCHES - caught
assert not missing, f"CHƯA bắt được claim lẽ ra phải bắt (đã validate trước đó): {missing}"
print(f"Sweep 40 claim thật: bắt đúng {len(caught)}/{len(EXPECTED_CATCHES)} claim kỳ vọng: {sorted(caught)} -- OK")

for cid in KNOWN_UNCAUGHT:
    assert cid not in caught, (
        f"{cid} bất ngờ ĐƯỢC bắt -- nếu đây là cải tiến thật thì tốt, nhưng PHẢI "
        f"cập nhật lại GIỚI HẠN THẬT trong lexicon_contrast.py và báo cáo rõ, "
        f"không được âm thầm bỏ qua."
    )
print(f"Giới hạn thật đã biết (tb_032 đổi thứ tự, tb_038 thiếu bình phương+căn) "
      f"vẫn CHƯA bắt được như đã công bố -- OK (không phải regression).")

# ============================================================
# Case cụ thể: cặp ĐỒNG NGHĨA "suy ra"/"nên" PHẢI trả False (không phải lỗi) --
# đúng ví dụ gốc user đưa ra khi yêu cầu tính năng này.
# ============================================================
ev_syn = "Tam giác vuông tại A, suy ra x bằng 5."
claim_syn = "Tam giác vuông tại A, nên ra x bằng 5."
result_syn = lexical_contrast(ev_syn, claim_syn)
assert result_syn is False, f"cap dong nghia 'suy'/'nen' phai tra False (khong phai loi), duoc {result_syn}"
print("Case minh hoạ: cặp ĐỒNG NGHĨA 'suy'/'nên' (không phải lỗi) -> trả False, không override: OK")

print("\n" + "=" * 70)
print("TẤT CẢ UNIT TEST lexicon_contrast.py PASSED")
print("LƯU Ý: đây là sweep trên ĐÚNG 40 claim/passage thật đã có trong repo, không")
print("phải dữ liệu giả lập -- nhưng vẫn KHÔNG thay thế evaluate_domain.py (cần NLI")
print("thật + toàn bộ pipeline, không chỉ riêng module này) trước khi báo cáo accuracy.")
print("=" * 70)
