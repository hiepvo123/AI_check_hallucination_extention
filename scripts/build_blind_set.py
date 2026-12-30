"""Build the blind evaluation set v0 (law + curriculum mathematics).

Claims are written from statute / textbook content directly, not from the
perturbation templates of VN-HalluBench-150. Gold labels are PROVISIONAL until a
second annotator confirms them (see benchmarks/blind_v0/ANNOTATION_PROTOCOL.md).
Evidence is the correct provision / formula (supplied-evidence protocol, as in
Suites A and C); a CONFIRMED_FALSE claim is a distortion of that provision.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "blind_v0"

T, F = "CONFIRMED_TRUE", "CONFIRMED_FALSE"
LAW_SRC = ("vbpl.vn", 1)
MATH_SRC = ("sgk_toan_thpt", 1)

# (topic, gold, claim, evidence, source_citation)
LAW = [
    ("Labor_AnnualLeave", T, "Người lao động làm việc trong điều kiện bình thường được nghỉ hằng năm 12 ngày làm việc khi làm đủ 12 tháng cho một người sử dụng lao động.",
     "Theo Điều 113 Bộ luật Lao động 2019, người lao động làm việc đủ 12 tháng cho một người sử dụng lao động thì được nghỉ hằng năm hưởng nguyên lương 12 ngày làm việc đối với người làm công việc trong điều kiện bình thường.", "BLLD 2019, Điều 113"),
    ("Labor_AnnualLeave", F, "Người lao động làm việc trong điều kiện bình thường được nghỉ hằng năm 15 ngày làm việc khi làm đủ 12 tháng cho một người sử dụng lao động.",
     "Theo Điều 113 Bộ luật Lao động 2019, người lao động làm việc đủ 12 tháng cho một người sử dụng lao động thì được nghỉ hằng năm hưởng nguyên lương 12 ngày làm việc đối với người làm công việc trong điều kiện bình thường.", "BLLD 2019, Điều 113"),
    ("Labor_Probation", T, "Thời gian thử việc đối với công việc cần trình độ cao đẳng trở lên không quá 60 ngày.",
     "Theo Điều 25 Bộ luật Lao động 2019, thời gian thử việc tối đa là 60 ngày đối với công việc có chức danh cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên.", "BLLD 2019, Điều 25"),
    ("Labor_Probation", F, "Thời gian thử việc đối với công việc cần trình độ cao đẳng trở lên không quá 90 ngày.",
     "Theo Điều 25 Bộ luật Lao động 2019, thời gian thử việc tối đa là 60 ngày đối với công việc có chức danh cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên.", "BLLD 2019, Điều 25"),
    ("Labor_Probation", T, "Đối với công việc khác, thời gian thử việc không quá 6 ngày làm việc.",
     "Theo Điều 25 Bộ luật Lao động 2019, thời gian thử việc tối đa là 6 ngày làm việc đối với công việc khác.", "BLLD 2019, Điều 25"),
    ("Labor_Overtime", T, "Người lao động làm thêm giờ vào ngày nghỉ hằng tuần được trả lương ít nhất bằng 200% tiền lương giờ làm việc bình thường.",
     "Theo Điều 98 Bộ luật Lao động 2019, người lao động làm thêm giờ vào ngày nghỉ hằng tuần được trả lương ít nhất bằng 200% so với tiền lương của ngày làm việc bình thường.", "BLLD 2019, Điều 98"),
    ("Labor_Overtime", F, "Người lao động làm thêm giờ vào ngày nghỉ hằng tuần được trả lương ít nhất bằng 150% tiền lương của ngày làm việc bình thường.",
     "Theo Điều 98 Bộ luật Lao động 2019, người lao động làm thêm giờ vào ngày nghỉ hằng tuần được trả lương ít nhất bằng 200% so với tiền lương của ngày làm việc bình thường.", "BLLD 2019, Điều 98"),
    ("Labor_WorkingHours", T, "Thời giờ làm việc bình thường không quá 8 giờ trong 1 ngày và không quá 48 giờ trong 1 tuần.",
     "Theo Điều 105 Bộ luật Lao động 2019, thời giờ làm việc bình thường không quá 08 giờ trong 01 ngày và không quá 48 giờ trong 01 tuần.", "BLLD 2019, Điều 105"),
    ("Labor_WorkingHours", F, "Thời giờ làm việc bình thường không quá 10 giờ trong 1 ngày và không quá 48 giờ trong 1 tuần.",
     "Theo Điều 105 Bộ luật Lao động 2019, thời giờ làm việc bình thường không quá 08 giờ trong 01 ngày và không quá 48 giờ trong 01 tuần.", "BLLD 2019, Điều 105"),
    ("Labor_Maternity", T, "Lao động nữ sinh con được nghỉ thai sản trước và sau khi sinh là 6 tháng.",
     "Theo Điều 139 Bộ luật Lao động 2019, lao động nữ sinh con được nghỉ thai sản trước và sau khi sinh con là 06 tháng.", "BLLD 2019, Điều 139"),
    ("Labor_Maternity", F, "Lao động nữ sinh con được nghỉ thai sản trước và sau khi sinh là 4 tháng.",
     "Theo Điều 139 Bộ luật Lao động 2019, lao động nữ sinh con được nghỉ thai sản trước và sau khi sinh con là 06 tháng.", "BLLD 2019, Điều 139"),
    ("Labor_Notice", T, "Người lao động làm việc theo hợp đồng không xác định thời hạn phải báo trước ít nhất 45 ngày khi đơn phương chấm dứt hợp đồng.",
     "Theo Điều 35 Bộ luật Lao động 2019, người lao động có quyền đơn phương chấm dứt hợp đồng lao động nhưng phải báo trước ít nhất 45 ngày nếu làm việc theo hợp đồng lao động không xác định thời hạn.", "BLLD 2019, Điều 35"),
    ("Labor_Notice", F, "Người lao động làm việc theo hợp đồng không xác định thời hạn chỉ phải báo trước ít nhất 15 ngày khi đơn phương chấm dứt hợp đồng.",
     "Theo Điều 35 Bộ luật Lao động 2019, người lao động có quyền đơn phương chấm dứt hợp đồng lao động nhưng phải báo trước ít nhất 45 ngày nếu làm việc theo hợp đồng lao động không xác định thời hạn.", "BLLD 2019, Điều 35"),
    ("Civil_Interest", T, "Lãi suất vay theo thỏa thuận không được vượt quá 20% một năm của khoản tiền vay.",
     "Theo Điều 468 Bộ luật Dân sự 2015, lãi suất vay do các bên thỏa thuận nhưng không được vượt quá 20%/năm của khoản tiền vay, trừ trường hợp luật khác có liên quan quy định khác.", "BLDS 2015, Điều 468"),
    ("Civil_Interest", F, "Lãi suất vay theo thỏa thuận không được vượt quá 30% một năm của khoản tiền vay.",
     "Theo Điều 468 Bộ luật Dân sự 2015, lãi suất vay do các bên thỏa thuận nhưng không được vượt quá 20%/năm của khoản tiền vay, trừ trường hợp luật khác có liên quan quy định khác.", "BLDS 2015, Điều 468"),
    ("Civil_Age", T, "Người từ đủ 18 tuổi trở lên là người thành niên.",
     "Theo Điều 18 Bộ luật Dân sự 2015, người từ đủ mười tám tuổi trở lên là người thành niên.", "BLDS 2015, Điều 18"),
    ("Civil_Age", F, "Người từ đủ 16 tuổi trở lên là người thành niên.",
     "Theo Điều 18 Bộ luật Dân sự 2015, người từ đủ mười tám tuổi trở lên là người thành niên.", "BLDS 2015, Điều 18"),
    ("Family_MarriageAge", T, "Nam từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên mới được kết hôn.",
     "Theo Điều 8 Luật Hôn nhân và gia đình 2014, nam từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên mới được kết hôn.", "Luật HN&GĐ 2014, Điều 8"),
    ("Family_MarriageAge", F, "Nam từ đủ 18 tuổi trở lên, nữ từ đủ 18 tuổi trở lên mới được kết hôn.",
     "Theo Điều 8 Luật Hôn nhân và gia đình 2014, nam từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên mới được kết hôn.", "Luật HN&GĐ 2014, Điều 8"),
]

MATH = [
    ("Algebra_Quadratic", T, "Phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) có hai nghiệm phân biệt khi biệt thức delta = b^2 - 4ac lớn hơn 0.",
     "Trong SGK Toán 10: phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) có biệt thức delta = b^2 - 4ac; nếu delta > 0 phương trình có hai nghiệm phân biệt.", "SGK Toán 10"),
    ("Algebra_Quadratic", F, "Phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) có hai nghiệm phân biệt khi biệt thức delta = b^2 - 4ac nhỏ hơn 0.",
     "Trong SGK Toán 10: phương trình bậc hai ax^2 + bx + c = 0 (a khác 0) có biệt thức delta = b^2 - 4ac; nếu delta > 0 phương trình có hai nghiệm phân biệt.", "SGK Toán 10"),
    ("Sequence_Arithmetic", T, "Tổng n số hạng đầu của cấp số cộng là S_n = n*(u_1 + u_n)/2.",
     "Trong SGK Toán 11: tổng n số hạng đầu của một cấp số cộng được tính bằng S_n = n*(u_1 + u_n)/2.", "SGK Toán 11"),
    ("Sequence_Arithmetic", F, "Tổng n số hạng đầu của cấp số cộng là S_n = n*(u_1 * u_n)/2.",
     "Trong SGK Toán 11: tổng n số hạng đầu của một cấp số cộng được tính bằng S_n = n*(u_1 + u_n)/2.", "SGK Toán 11"),
    ("Sequence_Geometric", T, "Số hạng tổng quát của cấp số nhân có số hạng đầu u_1 và công bội q là u_n = u_1 * q^(n-1).",
     "Trong SGK Toán 11: số hạng tổng quát của cấp số nhân có số hạng đầu u_1 và công bội q là u_n = u_1 * q^(n-1).", "SGK Toán 11"),
    ("Sequence_Geometric", F, "Số hạng tổng quát của cấp số nhân có số hạng đầu u_1 và công bội q là u_n = u_1 * q^n.",
     "Trong SGK Toán 11: số hạng tổng quát của cấp số nhân có số hạng đầu u_1 và công bội q là u_n = u_1 * q^(n-1).", "SGK Toán 11"),
    ("Calculus_Derivative", T, "Đạo hàm của hàm số y = sin x là y' = cos x.",
     "Trong SGK Toán 11: đạo hàm của hàm số y = sin x là y' = cos x.", "SGK Toán 11"),
    ("Calculus_Derivative", F, "Đạo hàm của hàm số y = cos x là y' = sin x.",
     "Trong SGK Toán 11: đạo hàm của hàm số y = cos x là y' = -sin x.", "SGK Toán 11"),
    ("Calculus_Derivative", T, "Đạo hàm của hàm số y = ln x trên khoảng (0; +vô cùng) là y' = 1/x.",
     "Trong SGK Toán 12: đạo hàm của hàm số y = ln x trên khoảng (0; +vô cùng) là y' = 1/x.", "SGK Toán 12"),
    ("Calculus_Derivative", F, "Đạo hàm của hàm số y = e^x là y' = x*e^(x-1).",
     "Trong SGK Toán 12: đạo hàm của hàm số y = e^x là y' = e^x.", "SGK Toán 12"),
    ("Calculus_Integral", T, "Nguyên hàm của hàm số f(x) = cos x là sin x + C.",
     "Trong SGK Toán 12: nguyên hàm của hàm số f(x) = cos x là F(x) = sin x + C.", "SGK Toán 12"),
    ("Calculus_Integral", F, "Nguyên hàm của hàm số f(x) = cos x là -sin x + C.",
     "Trong SGK Toán 12: nguyên hàm của hàm số f(x) = cos x là F(x) = sin x + C.", "SGK Toán 12"),
    ("Geometry_Solid", T, "Thể tích khối cầu bán kính R là V = (4/3)*pi*R^3.",
     "Trong SGK Toán 12: thể tích khối cầu bán kính R là V = (4/3)*pi*R^3.", "SGK Toán 12"),
    ("Geometry_Solid", F, "Thể tích khối nón có bán kính đáy r và chiều cao h là V = pi*r^2*h.",
     "Trong SGK Toán 12: thể tích khối nón có bán kính đáy r và chiều cao h là V = (1/3)*pi*r^2*h.", "SGK Toán 12"),
    ("Geometry_Oxyz", T, "Khoảng cách giữa hai điểm A(x1; y1; z1) và B(x2; y2; z2) là AB = sqrt((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2).",
     "Trong SGK Toán 12: khoảng cách giữa hai điểm A(x1; y1; z1) và B(x2; y2; z2) trong không gian Oxyz là AB = sqrt((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2).", "SGK Toán 12"),
    ("Geometry_Oxyz", F, "Khoảng cách giữa hai điểm A(x1; y1; z1) và B(x2; y2; z2) là AB = (x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2.",
     "Trong SGK Toán 12: khoảng cách giữa hai điểm A(x1; y1; z1) và B(x2; y2; z2) trong không gian Oxyz là AB = sqrt((x2-x1)^2 + (y2-y1)^2 + (z2-z1)^2).", "SGK Toán 12"),
    ("Combinatorics", T, "Số tổ hợp chập k của n phần tử là C(n,k) = n!/(k!*(n-k)!).",
     "Trong SGK Toán 11: số tổ hợp chập k của n phần tử (0 <= k <= n) là C(n,k) = n!/(k!*(n-k)!).", "SGK Toán 11"),
    ("Combinatorics", F, "Số chỉnh hợp chập k của n phần tử là A(n,k) = n!/k!.",
     "Trong SGK Toán 11: số chỉnh hợp chập k của n phần tử (1 <= k <= n) là A(n,k) = n!/(n-k)!.", "SGK Toán 11"),
    ("Trigonometry", T, "Công thức nhân đôi của côsin: cos 2a = 2*cos^2 a - 1.",
     "Trong SGK Toán 11: công thức nhân đôi cos 2a = cos^2 a - sin^2 a = 2*cos^2 a - 1 = 1 - 2*sin^2 a.", "SGK Toán 11"),
    ("Trigonometry", F, "Công thức nhân đôi của côsin: cos 2a = 2*sin a*cos a.",
     "Trong SGK Toán 11: công thức nhân đôi cos 2a = cos^2 a - sin^2 a = 2*cos^2 a - 1 = 1 - 2*sin^2 a, còn sin 2a = 2*sin a*cos a.", "SGK Toán 11"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for branch, items, src, prefix in (("law", LAW, LAW_SRC, "BL"), ("math_textbook", MATH, MATH_SRC, "BM")):
        for i, (topic, gold, claim, ev, cite) in enumerate(items, 1):
            rows.append({
                "id": f"{prefix}{i:02d}", "branch": branch, "sub_topic": topic,
                "hallucination_type": "Factual_Gold" if gold == T else "Blind_Distortion",
                "difficulty": "Unrated", "gold": gold, "claim": claim,
                "evidences": [{"domain": src[0], "tier": src[1], "text": ev, "raw_nli": "ENTAILMENT", "score": 0.9}],
                "provenance": cite, "label_status": "provisional_single_annotator",
            })
    (OUT / "blind_v0.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf8")
    print(len(rows), sum(r["gold"] == T for r in rows), "true;", sum(r["gold"] == F for r in rows), "false")


if __name__ == "__main__":
    main()
