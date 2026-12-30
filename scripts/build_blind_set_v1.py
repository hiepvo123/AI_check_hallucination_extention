"""Build blind evaluation set v1 (law + curriculum mathematics), written AFTER the
consistency guard was finalised and without running the guard on these claims.

Each entry is a (true claim, distorted claim) pair that share one evidence passage. About
a third of the distortions are deliberately NOT numeric or formula-surface changes
(deontic reversals, units the guard does not cover, formulas without an equals sign) so the
set can also reveal what the guard misses. Labels are provisional until a second annotator
confirms them.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "blind_v1"
T, F = "CONFIRMED_TRUE", "CONFIRMED_FALSE"

# (topic, true_claim, false_claim, evidence, citation)
LAW = [
    ("Labor_TetLeave", "Người lao động được nghỉ 5 ngày làm việc nhân dịp Tết Âm lịch và vẫn hưởng nguyên lương.",
     "Người lao động được nghỉ 3 ngày làm việc nhân dịp Tết Âm lịch và vẫn hưởng nguyên lương.",
     "Theo Điều 112 Bộ luật Lao động 2019, người lao động được nghỉ làm việc, hưởng nguyên lương 5 ngày Tết Âm lịch.", "BLLD 2019, Điều 112"),
    ("Labor_NationalDay", "Dịp Quốc khánh, người lao động được nghỉ 2 ngày hưởng nguyên lương.",
     "Dịp Quốc khánh, người lao động được nghỉ 3 ngày hưởng nguyên lương.",
     "Theo Điều 112 Bộ luật Lao động 2019, Quốc khánh người lao động được nghỉ 2 ngày hưởng nguyên lương gồm 01 ngày là 02/9 và 01 ngày liền kề.", "BLLD 2019, Điều 112"),
    ("Labor_SeniorityLeave", "Cứ đủ 5 năm làm việc cho một người sử dụng lao động thì số ngày nghỉ hằng năm được tăng thêm tương ứng 1 ngày.",
     "Cứ đủ 3 năm làm việc cho một người sử dụng lao động thì số ngày nghỉ hằng năm được tăng thêm tương ứng 1 ngày.",
     "Theo Điều 114 Bộ luật Lao động 2019, cứ đủ 05 năm làm việc cho một người sử dụng lao động thì số ngày nghỉ hằng năm của người lao động được tăng thêm tương ứng 01 ngày.", "BLLD 2019, Điều 114"),
    ("Labor_EmployerNotice", "Người sử dụng lao động phải báo trước ít nhất 30 ngày khi chấm dứt hợp đồng xác định thời hạn từ 12 tháng đến 36 tháng.",
     "Người sử dụng lao động chỉ phải báo trước ít nhất 15 ngày khi chấm dứt hợp đồng xác định thời hạn từ 12 tháng đến 36 tháng.",
     "Theo Điều 36 Bộ luật Lao động 2019, người sử dụng lao động phải báo trước ít nhất 30 ngày đối với hợp đồng lao động xác định thời hạn có thời hạn từ 12 tháng đến 36 tháng.", "BLLD 2019, Điều 36"),
    ("Labor_ContractTerm", "Hợp đồng lao động xác định thời hạn có thời hạn không quá 36 tháng.",
     "Hợp đồng lao động xác định thời hạn có thời hạn không quá 60 tháng.",
     "Theo Điều 20 Bộ luật Lao động 2019, hợp đồng lao động xác định thời hạn là hợp đồng mà trong đó hai bên xác định thời hạn, thời điểm chấm dứt hiệu lực của hợp đồng trong thời gian không quá 36 tháng kể từ thời điểm có hiệu lực của hợp đồng.", "BLLD 2019, Điều 20"),
    ("Labor_OvertimeCap", "Số giờ làm thêm của người lao động không quá 40 giờ trong 1 tháng.",
     "Số giờ làm thêm của người lao động không quá 60 giờ trong 1 tháng.",
     "Theo Điều 107 Bộ luật Lao động 2019, người sử dụng lao động bảo đảm số giờ làm thêm của người lao động không quá 40 giờ trong 01 tháng.", "BLLD 2019, Điều 107"),
    ("Labor_NightWork", "Giờ làm việc ban đêm được tính từ 22 giờ đến 6 giờ sáng ngày hôm sau.",
     "Giờ làm việc ban đêm được tính từ 20 giờ đến 6 giờ sáng ngày hôm sau.",
     "Theo Điều 106 Bộ luật Lao động 2019, giờ làm việc ban đêm được tính từ 22 giờ đến 06 giờ sáng ngày hôm sau.", "BLLD 2019, Điều 106"),
    ("Labor_Prohibition", "Người sử dụng lao động không được giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động.",
     "Người sử dụng lao động được phép giữ bản chính văn bằng, chứng chỉ của người lao động khi giao kết hợp đồng lao động.",
     "Theo Điều 17 Bộ luật Lao động 2019, người sử dụng lao động không được giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động.", "BLLD 2019, Điều 17"),
    ("Civil_Minor", "Người chưa đủ 6 tuổi thì giao dịch dân sự do người đại diện theo pháp luật xác lập, thực hiện.",
     "Người chưa đủ 6 tuổi được tự mình xác lập, thực hiện giao dịch dân sự mà không cần người đại diện theo pháp luật.",
     "Theo Điều 21 Bộ luật Dân sự 2015, giao dịch dân sự của người chưa đủ 6 tuổi do người đại diện theo pháp luật của người đó xác lập, thực hiện.", "BLDS 2015, Điều 21"),
    ("Civil_Limitation", "Thời hiệu khởi kiện để yêu cầu giải quyết tranh chấp hợp đồng là 3 năm kể từ ngày người có quyền yêu cầu biết quyền lợi bị xâm phạm.",
     "Thời hiệu khởi kiện để yêu cầu giải quyết tranh chấp hợp đồng là 2 năm kể từ ngày người có quyền yêu cầu biết quyền lợi bị xâm phạm.",
     "Theo Điều 429 Bộ luật Dân sự 2015, thời hiệu khởi kiện để yêu cầu Tòa án giải quyết tranh chấp hợp đồng là 03 năm, kể từ ngày người có quyền yêu cầu biết hoặc phải biết quyền, lợi ích hợp pháp của mình bị xâm phạm.", "BLDS 2015, Điều 429"),
    ("Labor_Retirement", "Từ năm 2021, tuổi nghỉ hưu của lao động nam trong điều kiện lao động bình thường là đủ 60 tuổi 3 tháng.",
     "Từ năm 2021, tuổi nghỉ hưu của lao động nam trong điều kiện lao động bình thường là đủ 61 tuổi 3 tháng.",
     "Theo Điều 169 Bộ luật Lao động 2019 và Nghị định 135/2020/NĐ-CP, từ năm 2021 tuổi nghỉ hưu của lao động nam trong điều kiện lao động bình thường là đủ 60 tuổi 3 tháng.", "BLLD 2019, Điều 169; NĐ 135/2020"),
    ("Labor_HolidayPay", "Người lao động làm thêm giờ vào ngày lễ, tết được trả lương ít nhất bằng 300% tiền lương của ngày làm việc bình thường, chưa kể lương ngày lễ, tết.",
     "Người lao động làm thêm giờ vào ngày lễ, tết được trả lương ít nhất bằng 250% tiền lương của ngày làm việc bình thường, chưa kể lương ngày lễ, tết.",
     "Theo Điều 98 Bộ luật Lao động 2019, người lao động làm thêm giờ vào ngày lễ, tết được trả lương ít nhất bằng 300% tiền lương của ngày làm việc bình thường, chưa kể tiền lương của ngày lễ, tết.", "BLLD 2019, Điều 98"),
]

MATH = [
    ("Sequence_GeometricSum", "Tổng n số hạng đầu của cấp số nhân với công bội q khác 1 là S_n = u_1*(1 - q^n)/(1 - q).",
     "Tổng n số hạng đầu của cấp số nhân với công bội q khác 1 là S_n = u_1*(1 - q^(n-1))/(1 - q).",
     "Trong SGK Toán 11: tổng n số hạng đầu của cấp số nhân có công bội q khác 1 là S_n = u_1*(1 - q^n)/(1 - q).", "SGK Toán 11"),
    ("Calculus_PowerRule", "Đạo hàm của hàm số y = x^n là y' = n*x^(n-1).",
     "Đạo hàm của hàm số y = x^n là y' = n*x^(n+1).",
     "Trong SGK Toán 11: đạo hàm của hàm số y = x^n (n là số tự nhiên lớn hơn 1) là y' = n*x^(n-1).", "SGK Toán 11"),
    ("Calculus_Tan", "Đạo hàm của hàm số y = tan x là y' = 1/cos^2 x.",
     "Đạo hàm của hàm số y = tan x là y' = 1/sin^2 x.",
     "Trong SGK Toán 11: đạo hàm của hàm số y = tan x là y' = 1/cos^2 x.", "SGK Toán 11"),
    ("Calculus_Antiderivative", "Nguyên hàm của hàm số f(x) = 1/x trên khoảng không chứa 0 là ln|x| + C.",
     "Nguyên hàm của hàm số f(x) = 1/x trên khoảng không chứa 0 là x^2 + C.",
     "Trong SGK Toán 12: nguyên hàm của hàm số f(x) = 1/x trên mỗi khoảng không chứa 0 là F(x) = ln|x| + C.", "SGK Toán 12"),
    ("Geometry_Pyramid", "Thể tích khối chóp có diện tích đáy B và chiều cao h là V = (1/3)*B*h.",
     "Thể tích khối chóp có diện tích đáy B và chiều cao h là V = B*h.",
     "Trong SGK Toán 12: thể tích khối chóp có diện tích đáy B và chiều cao h là V = (1/3)*B*h.", "SGK Toán 12"),
    ("Geometry_SphereArea", "Diện tích mặt cầu bán kính R là S = 4*pi*R^2.",
     "Diện tích mặt cầu bán kính R là S = (4/3)*pi*R^3.",
     "Trong SGK Toán 12: diện tích mặt cầu bán kính R là S = 4*pi*R^2.", "SGK Toán 12"),
    ("Trigonometry_Cosine", "Trong tam giác ABC, định lí côsin phát biểu a^2 = b^2 + c^2 - 2*b*c*cos A.",
     "Trong tam giác ABC, định lí côsin phát biểu a^2 = b^2 + c^2 + 2*b*c*cos A.",
     "Trong SGK Toán 10: định lí côsin trong tam giác ABC: a^2 = b^2 + c^2 - 2*b*c*cos A.", "SGK Toán 10"),
    ("Trigonometry_Identity", "Với mọi góc a ta có sin^2 a + cos^2 a = 1.",
     "Với mọi góc a ta có sin^2 a + cos^2 a = 2.",
     "Trong SGK Toán 10 và 11: với mọi góc a ta có sin^2 a + cos^2 a = 1.", "SGK Toán 10-11"),
    ("Algebra_Vieta", "Nếu phương trình ax^2 + bx + c = 0 có hai nghiệm x1, x2 thì x1 + x2 = -b/a.",
     "Nếu phương trình ax^2 + bx + c = 0 có hai nghiệm x1, x2 thì x1 + x2 = b/a.",
     "Trong SGK Toán 9-10 (định lí Vi-ét): nếu phương trình ax^2 + bx + c = 0 có hai nghiệm x1, x2 thì x1 + x2 = -b/a và x1*x2 = c/a.", "SGK Toán 9-10"),
    ("Geometry_Circle", "Phương trình đường tròn tâm I(a; b) bán kính R là (x-a)^2 + (y-b)^2 = R^2.",
     "Phương trình đường tròn tâm I(a; b) bán kính R là (x-a)^2 + (y-b)^2 = R.",
     "Trong SGK Toán 10: phương trình đường tròn tâm I(a; b) bán kính R là (x-a)^2 + (y-b)^2 = R^2.", "SGK Toán 10"),
    ("Algebra_Log", "Với a > 0, a khác 1 và b, c > 0 ta có log_a(b*c) = log_a b + log_a c.",
     "Với a > 0, a khác 1 và b, c > 0 ta có log_a(b*c) = log_a b * log_a c.",
     "Trong SGK Toán 11-12: với a > 0, a khác 1 và b, c > 0 ta có log_a(b*c) = log_a b + log_a c.", "SGK Toán 11-12"),
    ("Calculus_Periodic", "Hàm số y = sin x tuần hoàn với chu kì 2*pi.",
     "Hàm số y = sin x tuần hoàn với chu kì pi.",
     "Trong SGK Toán 11: hàm số y = sin x là hàm số tuần hoàn với chu kì 2*pi.", "SGK Toán 11"),
    ("Calculus_ProductRule", "Đạo hàm của tích hai hàm số là (u*v)' = u'*v + u*v'.",
     "Đạo hàm của tích hai hàm số là (u*v)' = u'*v'.",
     "Trong SGK Toán 11: đạo hàm của tích hai hàm số là (u*v)' = u'*v + u*v'.", "SGK Toán 11"),
    ("Trigonometry_AddCos", "Công thức cộng: cos(a + b) = cos a*cos b - sin a*sin b.",
     "Công thức cộng: cos(a + b) = cos a*cos b + sin a*sin b.",
     "Trong SGK Toán 11: công thức cộng cos(a + b) = cos a*cos b - sin a*sin b.", "SGK Toán 11"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for branch, items, dom, prefix in (("law", LAW, "vbpl.vn", "VL"), ("math_textbook", MATH, "sgk_toan_thpt", "VM")):
        k = 0
        for topic, t_claim, f_claim, ev, cite in items:
            for gold, claim in ((T, t_claim), (F, f_claim)):
                k += 1
                rows.append({
                    "id": f"{prefix}{k:02d}", "branch": branch, "sub_topic": topic,
                    "hallucination_type": "Factual_Gold" if gold == T else "Blind_Distortion",
                    "difficulty": "Unrated", "gold": gold, "claim": claim,
                    "evidences": [{"domain": dom, "tier": 1, "text": ev, "raw_nli": "ENTAILMENT", "score": 0.9}],
                    "provenance": cite, "label_status": "provisional_single_annotator",
                })
    (OUT / "blind_v1.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf8")
    print(len(rows), sum(r["gold"] == T for r in rows), "true")


if __name__ == "__main__":
    main()
