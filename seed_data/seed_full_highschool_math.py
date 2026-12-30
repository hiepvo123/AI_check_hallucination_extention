"""
Seed Full High School Math Curriculum (Toan Cap 3: Lop 10, 11, 12 - 6 SGK Tap 1 & 2)
========================================================================================
Source: Bộ sách "Kết nối tri thức với cuộc sống" - NXB Giáo dục Việt Nam (GDPT 2018)
Phủ trọn vẹn 6 tập SGK PDF:
  1. Toán 10 - Tập 1 (sgk-ket-noi-tri-thuc-toan-10-tap-1.pdf)
  2. Toán 10 - Tập 2 (sach-giao-khoa-toan-10-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf)
  3. Toán 11 - Tập 1 (sach-giao-khoa-toan-11-tap-1-ket-noi-tri-thuc-voi-cuoc-song.pdf)
  4. Toán 11 - Tập 2 (sach-giao-khoa-toan-11-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf)
  5. Toán 12 - Tập 1 (sach-giao-khoa-toan-12-tap-1-ket-noi-tri-thuc-voi-cuoc-song.pdf)
  6. Toán 12 - Tập 2 (sach-giao-khoa-toan-12-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf)

Chuẩn hoá công thức kép (Văn bản tiếng Việt + Ký hiệu toán học chuẩn / LaTeX / biểu thức tương đương)
nhằm tối ưu hoá Semantic Search (Cosine Similarity) và NLI Entailment (RoBERTa / Cross-Encoder).
"""

import sys
import os
import sqlite3

# Configure paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', 'nlp_engine'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from configs.config import DB_FILE

PUBLISHER = "NXB Giáo dục Việt Nam"

BOOK_10_T1 = {
    "name": "Toán 10 - Tập 1 (Kết nối tri thức với cuộc sống)",
    "grade": "10",
    "doc": "sgk-ket-noi-tri-thuc-toan-10-tap-1.pdf"
}
BOOK_10_T2 = {
    "name": "Toán 10 - Tập 2 (Kết nối tri thức với cuộc sống)",
    "grade": "10",
    "doc": "sach-giao-khoa-toan-10-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf"
}
BOOK_11_T1 = {
    "name": "Toán 11 - Tập 1 (Kết nối tri thức với cuộc sống)",
    "grade": "11",
    "doc": "sach-giao-khoa-toan-11-tap-1-ket-noi-tri-thuc-voi-cuoc-song.pdf"
}
BOOK_11_T2 = {
    "name": "Toán 11 - Tập 2 (Kết nối tri thức với cuộc sống)",
    "grade": "11",
    "doc": "sach-giao-khoa-toan-11-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf"
}
BOOK_12_T1 = {
    "name": "Toán 12 - Tập 1 (Kết nối tri thức với cuộc sống)",
    "grade": "12",
    "doc": "sach-giao-khoa-toan-12-tap-1-ket-noi-tri-thuc-voi-cuoc-song.pdf"
}
BOOK_12_T2 = {
    "name": "Toán 12 - Tập 2 (Kết nối tri thức với cuộc sống)",
    "grade": "12",
    "doc": "sach-giao-khoa-toan-12-tap-2-ket-noi-tri-thuc-voi-cuoc-song.pdf"
}

# ==============================================================================
# PASSAGES DATABASE: 6 SÁCH TOÁN CẤP 3
# ==============================================================================
CURRICULUM_PASSAGES = [
    # --------------------------------------------------------------------------
    # 1. TOÁN 10 - TẬP 1
    # --------------------------------------------------------------------------
    (
        "Mệnh đề là một khẳng định đúng hoặc một khẳng định sai. Một mệnh đề không thể vừa đúng vừa sai.",
        BOOK_10_T1
    ),
    (
        "Mệnh đề phủ định của mệnh đề P được ký hiệu là P_ngang. Nếu P đúng thì P_ngang sai; nếu P sai thì P_ngang đúng.",
        BOOK_10_T1
    ),
    (
        "Mệnh đề kéo theo P => Q chỉ sai khi P đúng và Q sai, đúng trong các trường hợp còn lại. Mệnh đề đảo của P => Q là Q => P.",
        BOOK_10_T1
    ),
    (
        "Mệnh đề tương đương P <=> Q đúng khi và chỉ khi cả hai mệnh đề P và Q có cùng giá trị chân lý (cùng đúng hoặc cùng sai).",
        BOOK_10_T1
    ),
    (
        "Tập hợp các số thực được ký hiệu là R, bao gồm toàn bộ số hữu tỉ (Q) và số vô tỉ (I). Mọi số tự nhiên N đều thuộc Z, Z thuộc Q, Q thuộc R.",
        BOOK_10_T1
    ),
    (
        "Giao của hai tập hợp A và B, ký hiệu A ∩ B, là tập hợp gồm các phần tử vừa thuộc A vừa thuộc B: A ∩ B = {x | x ∈ A và x ∈ B}.",
        BOOK_10_T1
    ),
    (
        "Hợp của hai tập hợp A và B, ký hiệu A ∪ B, là tập hợp gồm các phần tử thuộc A hoặc thuộc B: A ∪ B = {x | x ∈ A hoặc x ∈ B}.",
        BOOK_10_T1
    ),
    (
        "Hiệu của tập hợp A và B, ký hiệu A \\ B, là tập hợp các phần tử thuộc A nhưng không thuộc B. Nếu B là tập con của A thì A \\ B được gọi là phần bù của B trong A, ký hiệu C_A(B).",
        BOOK_10_T1
    ),
    (
        "Bất phương trình bậc nhất hai ẩn x và y là bất phương trình có dạng ax + by < c (hoặc ax + by <= c, ax + by > c, ax + by >= c) trong đó a, b, c là các số thực đã cho và a^2 + b^2 khác 0.",
        BOOK_10_T1
    ),
    (
        "Trong mặt phẳng toạ độ Oxy, đường thẳng d: ax + by = c chia mặt phẳng thành hai nửa mặt phẳng bờ d. Miền nghiệm của bất phương trình ax + by <= c là nửa mặt phẳng chứa các điểm có toạ độ thoả mãn bất phương trình.",
        BOOK_10_T1
    ),
    (
        "Hệ bất phương trình bậc nhất hai ẩn là hệ gồm hai hay nhiều bất phương trình bậc nhất hai ẩn. Miền nghiệm của hệ là giao các miền nghiệm của các bất phương trình trong hệ.",
        BOOK_10_T1
    ),
    (
        "Giá trị lượng giác của góc alpha (0 độ <= alpha <= 180 độ): sin(180° - alpha) = sin(alpha), cos(180° - alpha) = -cos(alpha), tan(180° - alpha) = -tan(alpha), cot(180° - alpha) = -cot(alpha).",
        BOOK_10_T1
    ),
    (
        "Các hệ thức lượng giác cơ bản: sin^2(alpha) + cos^2(alpha) = 1 với mọi góc alpha; 1 + tan^2(alpha) = 1 / cos^2(alpha) (alpha khác 90 độ); 1 + cot^2(alpha) = 1 / sin^2(alpha) (alpha khác 0 độ, 180 độ); tan(alpha) * cot(alpha) = 1.",
        BOOK_10_T1
    ),
    (
        "Định lý côsin trong tam giác ABC: Bình phương một cạnh bằng tổng bình phương hai cạnh còn lại trừ đi hai lần tích của chúng nhân với côsin góc xen giữa: a^2 = b^2 + c^2 - 2bc*cos(A); b^2 = a^2 + c^2 - 2ac*cos(B); c^2 = a^2 + b^2 - 2ab*cos(C).",
        BOOK_10_T1
    ),
    (
        "Hệ quả định lý côsin tính góc trong tam giác: cos(A) = (b^2 + c^2 - a^2) / (2bc); cos(B) = (a^2 + c^2 - b^2) / (2ac); cos(C) = (a^2 + b^2 - c^2) / (2ab).",
        BOOK_10_T1
    ),
    (
        "Định lý sin trong tam giác ABC: Tỉ số giữa độ dài mỗi cạnh và sin của góc đối diện bằng hai lần bán kính R của đường tròn ngoại tiếp tam giác: a / sin(A) = b / sin(B) = c / sin(C) = 2R.",
        BOOK_10_T1
    ),
    (
        "Các công thức tính diện tích tam giác ABC: S = 1/2 * a * h_a; S = 1/2 * b * c * sin(A) = 1/2 * a * c * sin(B) = 1/2 * a * b * sin(C); S = (a * b * c) / (4R); S = p * r (với p là nửa chu vi, r là bán kính đường tròn nội tiếp); Công thức Heron: S = sqrt(p * (p - a) * (p - b) * (p - c)).",
        BOOK_10_T1
    ),
    (
        "Vectơ là một đoạn thẳng có hướng. Hai vectơ được gọi là cùng phương nếu giá của chúng song song hoặc trùng nhau. Hai vectơ cùng hướng hoặc ngược hướng nếu chúng cùng phương.",
        BOOK_10_T1
    ),
    (
        "Hai vectơ bằng nhau nếu chúng có cùng hướng và cùng độ dài. Vectơ-không, ký hiệu 0_vec, là vectơ có điểm đầu và điểm cuối trùng nhau, độ dài bằng 0 và cùng phương, cùng hướng với mọi vectơ.",
        BOOK_10_T1
    ),
    (
        "Quy tắc ba điểm trong phép cộng vectơ: Với ba điểm A, B, C bất kì, ta luôn có AB_vec + BC_vec = AC_vec. Quy tắc hình bình hành: Nếu ABCD là hình bình hành thì AB_vec + AD_vec = AC_vec.",
        BOOK_10_T1
    ),
    (
        "Quy tắc trừ vectơ: Với ba điểm O, A, B bất kì, ta có OA_vec - OB_vec = BA_vec. Hiệu của vectơ a_vec và b_vec là tổng a_vec + (-b_vec).",
        BOOK_10_T1
    ),
    (
        "Tính chất trung điểm và trọng tâm tam giác qua vectơ: I là trung điểm AB <=> IA_vec + IB_vec = 0 <=> OA_vec + OB_vec = 2*OI_vec với mọi O. G là trọng tâm tam giác ABC <=> GA_vec + GB_vec + GC_vec = 0 <=> OA_vec + OB_vec + OC_vec = 3*OG_vec với mọi O.",
        BOOK_10_T1
    ),
    (
        "Tích vô hướng của hai vectơ a_vec và b_vec: a_vec . b_vec = |a_vec| * |b_vec| * cos(a_vec, b_vec). Nếu một trong hai vectơ bằng 0 thì tích vô hướng bằng 0. Hai vectơ vuông góc khi và chỉ khi tích vô hướng của chúng bằng 0: a_vec vuông góc b_vec <=> a_vec . b_vec = 0.",
        BOOK_10_T1
    ),
    (
        "Biểu thức toạ độ của tích vô hướng: Cho u_vec = (x1, y1) và v_vec = (x2, y2), ta có u_vec . v_vec = x1*x2 + y1*y2. Độ dài vectơ: |u_vec| = sqrt(x1^2 + y1^2). Cosin góc giữa hai vectơ: cos(u_vec, v_vec) = (x1*x2 + y1*y2) / (sqrt(x1^2 + y1^2) * sqrt(x2^2 + y2^2)).",
        BOOK_10_T1
    ),
    (
        "Các số đặc trưng đo xu thế trung tâm: Số trung bình x_ngang = (x1 + x2 + ... + xn) / n. Trung vị Me là giá trị nằm chính giữa dãy số liệu đã xếp theo thứ tự không giảm. Mốt Mo là giá trị xuất hiện với tần số lớn nhất.",
        BOOK_10_T1
    ),
    (
        "Các số đặc trưng đo mức độ phân tán: Khoảng biến thiên R = x_max - x_min. Khoảng tứ phân vị Delta_Q = Q3 - Q1. Phương sai s^2 = 1/n * sum((xi - x_ngang)^2). Độ lệch chuẩn s = sqrt(s^2).",
        BOOK_10_T1
    ),

    # --------------------------------------------------------------------------
    # 2. TOÁN 10 - TẬP 2
    # --------------------------------------------------------------------------
    (
        "Hàm số bậc nhất y = ax + b (a khác 0) xác định trên R. Đồ thị là một đường thẳng có hệ số góc bằng a, cắt trục tung tại điểm (0, b). Hàm số đồng biến trên R khi a > 0 và nghịch biến trên R khi a < 0.",
        BOOK_10_T2
    ),
    (
        "Hàm số bậc hai y = ax^2 + bx + c (a khác 0) có tập xác định D = R. Đồ thị là một parabol có đỉnh I(-b/(2a), -Delta/(4a)) với Delta = b^2 - 4ac, nhận đường thẳng x = -b/(2a) làm trục đối xứng. Bề lõm quay lên trên khi a > 0 và quay xuống dưới khi a < 0.",
        BOOK_10_T2
    ),
    (
        "Sự biến thiên của hàm số bậc hai: Nếu a > 0, hàm số nghịch biến trên khoảng (-vô cực; -b/(2a)) và đồng biến trên khoảng (-b/(2a); +vô cực), đạt giá trị nhỏ nhất tại x = -b/(2a). Nếu a < 0, hàm số đồng biến trên (-vô cực; -b/(2a)) và nghịch biến trên (-b/(2a); +vô cực), đạt giá trị lớn nhất tại x = -b/(2a).",
        BOOK_10_T2
    ),
    (
        "Dấu của tam thức bậc hai f(x) = ax^2 + bx + c (a khác 0): Nếu Delta < 0 thì f(x) cùng dấu với hệ số a với mọi x thuộc R. Nếu Delta = 0 thì f(x) cùng dấu với a với mọi x khác -b/(2a). Nếu Delta > 0 thì f(x) có hai nghiệm phân biệt x1 < x2; f(x) trái dấu với a khi x thuộc (x1, x2) và cùng dấu với a khi x nằm ngoài đoạn [x1, x2].",
        BOOK_10_T2
    ),
    (
        "Phương trình tổng quát của đường thẳng Delta đi qua M(x0, y0) và có vectơ pháp tuyến n_vec = (a, b) (a^2 + b^2 > 0) là: a*(x - x0) + b*(y - y0) = 0 hay ax + by + c = 0 với c = -(ax0 + by0).",
        BOOK_10_T2
    ),
    (
        "Phương trình tham số của đường thẳng Delta đi qua M(x0, y0) có vectơ chỉ phương u_vec = (u1, u2) là: x = x0 + u1*t, y = y0 + u2*t (t thuộc R). Hệ số góc k = u2 / u1 (nếu u1 khác 0).",
        BOOK_10_T2
    ),
    (
        "Khoảng cách từ điểm M(x0, y0) đến đường thẳng Delta: ax + by + c = 0 được tính theo công thức: d(M, Delta) = |a*x0 + b*y0 + c| / sqrt(a^2 + b^2).",
        BOOK_10_T2
    ),
    (
        "Phương trình đường tròn tâm I(a, b), bán kính R là: (x - a)^2 + (y - b)^2 = R^2. Dạng khai triển x^2 + y^2 - 2ax - 2by + c = 0 là phương trình đường tròn khi và chỉ khi a^2 + b^2 - c > 0, bán kính R = sqrt(a^2 + b^2 - c).",
        BOOK_10_T2
    ),
    (
        "Phương trình tiếp tuyến của đường tròn (C): (x - a)^2 + (y - b)^2 = R^2 tại điểm M0(x0, y0) thuộc (C) là: (x0 - a)*(x - a) + (y0 - b)*(y - b) = R^2.",
        BOOK_10_T2
    ),
    (
        "Đường Elip chính tắc có phương trình x^2 / a^2 + y^2 / b^2 = 1 với a > b > 0. Tiêu cự 2c với c^2 = a^2 - b^2. Toạ độ các tiêu điểm F1(-c, 0) và F2(c, 0). Độ dài trục lớn 2a, độ dài trục nhỏ 2b.",
        BOOK_10_T2
    ),
    (
        "Đường Hypebol chính tắc có phương trình x^2 / a^2 - y^2 / b^2 = 1 với a, b > 0. Tiêu cự 2c với c^2 = a^2 + b^2. Toạ độ tiêu điểm F1(-c, 0) và F2(c, 0). Trục thực 2a, trục ảo 2b, hai đường tiệm cận y = +-(b/a)*x.",
        BOOK_10_T2
    ),
    (
        "Đường Parabol chính tắc có phương trình y^2 = 2px với p > 0 (tham số tiêu). Tiêu điểm F(p/2, 0), phương trình đường chuẩn Delta: x = -p/2.",
        BOOK_10_T2
    ),
    (
        "Quy tắc cộng và quy tắc nhân: Nếu một công việc có thể hoàn thành bởi một trong hai hành động không giao nhau (hành động A có m cách, hành động B có n cách) thì có m + n cách. Nếu một công việc gồm hai công đoạn liên tiếp (công đoạn 1 có m cách, ứng với mỗi cách đó có n cách cho công đoạn 2) thì có m * n cách.",
        BOOK_10_T2
    ),
    (
        "Hoán vị của n phần tử: P_n = n! = n * (n - 1) * ... * 2 * 1 (quy ước 0! = 1). Chỉnh hợp chập k của n phần tử (1 <= k <= n): A_n^k = n! / (n - k)! = n * (n - 1) * ... * (n - k + 1).",
        BOOK_10_T2
    ),
    (
        "Tổ hợp chập k của n phần tử (0 <= k <= n): C_n^k = n! / (k! * (n - k)!). Tính chất đối xứng: C_n^k = C_n^(n-k). Công thức Pascal: C_n^k = C_(n-1)^(k-1) + C_(n-1)^k.",
        BOOK_10_T2
    ),
    (
        "Khai triển nhị thức Newton cho số mũ n = 4 và n = 5: (a + b)^4 = a^4 + 4a^3*b + 6a^2*b^2 + 4a*b^3 + b^4; (a + b)^5 = a^5 + 5a^4*b + 10a^3*b^2 + 10a^2*b^3 + 5a*b^4 + b^5.",
        BOOK_10_T2
    ),
    (
        "Định nghĩa cổ điển của xác suất: Cho không gian mẫu Omega gồm hữu hạn kết quả đồng khả năng. Xác suất của biến cố A là P(A) = n(A) / n(Omega), với n(A) là số phần tử thuận lợi cho A, n(Omega) là số phần tử của không gian mẫu.",
        BOOK_10_T2
    ),
    (
        "Tính chất của xác suất: 0 <= P(A) <= 1 với mọi biến cố A; P(biến cố chắc chắn) = 1; P(biến cố không thể) = 0. Biến cố đối A_ngang có xác suất P(A_ngang) = 1 - P(A). Công thức cộng xác suất cho hai biến cố xung khắc A và B: P(A ∪ B) = P(A) + P(B).",
        BOOK_10_T2
    ),

    # --------------------------------------------------------------------------
    # 3. TOÁN 11 - TẬP 1
    # --------------------------------------------------------------------------
    (
        "Công thức lượng giác cơ bản: sin^2(x) + cos^2(x) = 1; 1 + tan^2(x) = 1 / cos^2(x) (x khác pi/2 + k*pi); 1 + cot^2(x) = 1 / sin^2(x) (x khác k*pi); tan(x) * cot(x) = 1.",
        BOOK_11_T1
    ),
    (
        "Công thức cộng lượng giác: cos(a - b) = cos(a)*cos(b) + sin(a)*sin(b); cos(a + b) = cos(a)*cos(b) - sin(a)*sin(b); sin(a - b) = sin(a)*cos(b) - cos(a)*sin(b); sin(a + b) = sin(a)*cos(b) + cos(a)*sin(b); tan(a + b) = (tan(a) + tan(b)) / (1 - tan(a)*tan(b)); tan(a - b) = (tan(a) - tan(b)) / (1 + tan(a)*tan(b)).",
        BOOK_11_T1
    ),
    (
        "Công thức nhân đôi: sin(2x) = 2*sin(x)*cos(x); cos(2x) = cos^2(x) - sin^2(x) = 2*cos^2(x) - 1 = 1 - 2*sin^2(x); tan(2x) = (2*tan(x)) / (1 - tan^2(x)).",
        BOOK_11_T1
    ),
    (
        "Công thức hạ bậc: cos^2(x) = (1 + cos(2x)) / 2; sin^2(x) = (1 - cos(2x)) / 2.",
        BOOK_11_T1
    ),
    (
        "Công thức biến đổi tích thành tổng: cos(a)*cos(b) = 1/2 * [cos(a - b) + cos(a + b)]; sin(a)*sin(b) = 1/2 * [cos(a - b) - cos(a + b)]; sin(a)*cos(b) = 1/2 * [sin(a + b) + sin(a - b)].",
        BOOK_11_T1
    ),
    (
        "Công thức biến đổi tổng thành tích: cos(u) + cos(v) = 2*cos((u+v)/2)*cos((u-v)/2); cos(u) - cos(v) = -2*sin((u+v)/2)*sin((u-v)/2); sin(u) + sin(v) = 2*sin((u+v)/2)*cos((u-v)/2); sin(u) - sin(v) = 2*cos((u+v)/2)*sin((u-v)/2).",
        BOOK_11_T1
    ),
    (
        "Hàm số lượng giác: y = sin(x) và y = cos(x) có tập xác định D = R, tập giá trị [-1; 1], tuần hoàn với chu kì 2*pi. Hàm số y = sin(x) là hàm số lẻ, y = cos(x) là hàm số chẵn. Hàm số y = tan(x) và y = cot(x) là hàm số lẻ, tuần hoàn với chu kì pi.",
        BOOK_11_T1
    ),
    (
        "Phương trình lượng giác cơ bản: sin(x) = sin(alpha) <=> x = alpha + k*2*pi hoặc x = pi - alpha + k*2*pi (k thuộc Z). cos(x) = cos(alpha) <=> x = alpha + k*2*pi hoặc x = -alpha + k*2*pi (k thuộc Z). tan(x) = tan(alpha) <=> x = alpha + k*pi (k thuộc Z).",
        BOOK_11_T1
    ),
    (
        "Cấp số cộng (CSC) là dãy số (u_n) thoả mãn u_(n+1) = u_n + d với mọi n >= 1 (d là công sai không đổi). Số hạng tổng quát: u_n = u_1 + (n - 1)*d. Tổng n số hạng đầu: S_n = n * (u_1 + u_n) / 2 = n/2 * [2*u_1 + (n - 1)*d].",
        BOOK_11_T1
    ),
    (
        "Cấp số nhân (CSN) là dãy số (u_n) thoả mãn u_(n+1) = u_n * q với mọi n >= 1 (q là công bội không đổi). Số hạng tổng quát: u_n = u_1 * q^(n - 1). Tổng n số hạng đầu: S_n = u_1 * (1 - q^n) / (1 - q) với q khác 1. Nếu |q| < 1 thì tổng CSN lùi vô hạn S = u_1 / (1 - q).",
        BOOK_11_T1
    ),
    (
        "Giới hạn của dãy số: Dãy số (u_n) có giới hạn là 0 khi n tiến ra dương vô cực nếu |u_n| có thể nhỏ hơn một số dương bé tuỳ ý kể từ một số hạng nào đó trở đi. Một số giới hạn cơ bản: lim(1/n^k) = 0 (k > 0); lim(q^n) = 0 nếu |q| < 1; lim(c) = c (c là hằng số). Giới hạn lim(1 + 1/n)^n = e xấp xỉ 2.71828.",
        BOOK_11_T1
    ),
    (
        "Giới hạn của hàm số tại một điểm: lim_{x -> x0} f(x) = L nếu với mọi dãy số (xn) tiến về x0 thì dãy f(xn) đều tiến về L. Giới hạn vô cực: lim_{x -> 0^+} (1/x) = +vô cực; lim_{x -> 0^-} (1/x) = -vô cực.",
        BOOK_11_T1
    ),
    (
        "Hàm số liên tục: Hàm số y = f(x) được gọi là liên tục tại điểm x0 thuộc tập xác định nếu lim_{x -> x0} f(x) = f(x0). Hàm số f(x) liên tục trên đoạn [a, b] nếu nó liên tục trên khoảng (a, b) và lim_{x -> a^+} f(x) = f(a), lim_{x -> b^-} f(x) = f(b).",
        BOOK_11_T1
    ),
    (
        "Định lý giá trị trung gian: Nếu hàm số y = f(x) liên tục trên đoạn [a, b] và f(a) * f(b) < 0 thì tồn tại ít nhất một điểm c thuộc khoảng (a, b) sao cho f(c) = 0, tức phương trình f(x) = 0 có ít nhất một nghiệm trên (a, b).",
        BOOK_11_T1
    ),
    (
        "Đường thẳng song song với mặt phẳng: Đường thẳng d không nằm trong mặt phẳng (P) được gọi là song song với (P) nếu chúng không có điểm chung. Điều kiện: Nếu đường thẳng d song song với một đường thẳng d' nằm trong (P) thì d song song với mặt phẳng (P).",
        BOOK_11_T1
    ),
    (
        "Hai mặt phẳng song song: Hai mặt phẳng được gọi là song song nếu chúng không có điểm chung. Điều kiện: Nếu mặt phẳng (P) chứa hai đường thẳng cắt nhau a và b, và cả a lẫn b đều song song với mặt phẳng (Q) thì mặt phẳng (P) song song với mặt phẳng (Q).",
        BOOK_11_T1
    ),

    # --------------------------------------------------------------------------
    # 4. TOÁN 11 - TẬP 2 (ĐẠO HÀM, MŨ, LOGARIT, HÌNH VUÔNG GÓC)
    # --------------------------------------------------------------------------
    (
        "Lôgarit cơ số a của số thực dương b (a > 0, a khác 1), ký hiệu log_a(b), là số thực alpha sao cho a^alpha = b: alpha = log_a(b) <=> a^alpha = b. Các tính chất: log_a(1) = 0; log_a(a) = 1; a^(log_a(b)) = b; log_a(a^alpha) = alpha.",
        BOOK_11_T2
    ),
    (
        "Các quy tắc tính lôgarit: Với a > 0, a khác 1 và các số dương x, y ta có: log_a(x * y) = log_a(x) + log_a(y) (lôgarit của một tích); log_a(x / y) = log_a(x) - log_a(y) (lôgarit của một thương); log_a(x^alpha) = alpha * log_a(x).",
        BOOK_11_T2
    ),
    (
        "Công thức đổi cơ số của lôgarit: Cho a, b, c là các số dương với a khác 1, c khác 1: log_a(b) = log_c(b) / log_c(a). Hệ quả: log_a(b) = 1 / log_b(a) (b khác 1); log_(a^beta)(b) = 1/beta * log_a(b) (beta khác 0). Lôgarit tự nhiên ln(b) = log_e(b).",
        BOOK_11_T2
    ),
    (
        "Hàm số mũ y = a^x và hàm số lôgarit y = log_a(x) (với cơ số a > 0, a khác 1): Đồng biến trên tập xác định khi cơ số a > 1; nghịch biến trên tập xác định khi cơ số 0 < a < 1.",
        BOOK_11_T2
    ),
    (
        "Đường thẳng vuông góc với mặt phẳng: Đường thẳng d vuông góc với mặt phẳng (P) nếu d vuông góc với mọi đường thẳng a nằm trong (P). Điều kiện: Nếu đường thẳng d vuông góc với hai đường thẳng cắt nhau cùng nằm trong (P) thì d vuông góc với mặt phẳng (P).",
        BOOK_11_T2
    ),
    (
        "Hai mặt phẳng vuông góc: Hai mặt phẳng cắt nhau được gọi là vuông góc với nhau nếu góc giữa hai mặt phẳng đó bằng 90 độ. Điều kiện: Nếu một mặt phẳng chứa một đường thẳng vuông góc với mặt phẳng kia thì hai mặt phẳng đó vuông góc với nhau.",
        BOOK_11_T2
    ),
    (
        "Quy tắc cộng và nhân xác suất: Cho hai biến cố A và B. Nếu A và B xung khắc thì P(A ∪ B) = P(A) + P(B). Nếu A và B độc lập thì P(A ∩ B) = P(A) * P(B). Với hai biến cố bất kì: P(A ∪ B) = P(A) + P(B) - P(A ∩ B).",
        BOOK_11_T2
    ),
    (
        "Định nghĩa đạo hàm tại một điểm: Cho hàm số y = f(x) xác định trên khoảng (a, b) và x0 thuộc (a, b). Đạo hàm của f(x) tại x0 là giới hạn (nếu có): f'(x0) = lim_{x -> x0} [f(x) - f(x0)] / (x - x0) = lim_{Delta_x -> 0} [Delta_y / Delta_x].",
        BOOK_11_T2
    ),
    (
        "Ý nghĩa hình học của đạo hàm: Đạo hàm f'(x0) là hệ số góc của tiếp tuyến của đồ thị hàm số y = f(x) tại điểm M(x0, f(x0)). Phương trình tiếp tuyến của đồ thị hàm số tại điểm M0(x0, y0) là: y - y0 = f'(x0) * (x - x0) hay y = f'(x0)*(x - x0) + y0.",
        BOOK_11_T2
    ),
    (
        "Ý nghĩa vật lý của đạo hàm: Vận tốc tức thời của chuyển động s = s(t) tại thời điểm t0 là v(t0) = s'(t0). Gia tốc tức thời của chuyển động tại thời điểm t0 là a(t0) = v'(t0) = s''(t0).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm của các hàm số sơ cấp cơ bản: Đạo hàm hằng số (c)' = 0; Đạo hàm hàm số đồng nhất (x)' = 1; Đạo hàm hàm luỹ thừa (x^n)' = n * x^(n-1) với n nguyên dương (hoặc số thực alpha: (x^alpha)' = alpha * x^(alpha-1)); Đạo hàm căn bậc hai (sqrt(x))' = 1 / (2*sqrt(x)) với x > 0.",
        BOOK_11_T2
    ),
    (
        "Quy tắc tính đạo hàm cơ bản của tổng, hiệu, tích, thương: Đạo hàm của tổng: (u + v)' = u' + v'; Đạo hàm của hiệu: (u - v)' = u' - v'; Đạo hàm của tích: (u * v)' = u'*v + u*v'; Hệ quả với hằng số k: (k * u)' = k * u'; Đạo hàm của thương: (u / v)' = (u'*v - u*v') / (v^2) với v khác 0; Hệ quả: (1 / v)' = -v' / (v^2).",
        BOOK_11_T2
    ),
    (
        "Quy tắc đạo hàm hàm hợp (Chain rule): Cho hàm số y = f(u) với u = u(x). Nếu u(x) có đạo hàm tại x là u'_x và f(u) có đạo hàm tại u là y'_u thì hàm hợp y = f(u(x)) có đạo hàm tại x là: y'_x = y'_u * u'_x (hay dy/dx = dy/du * du/dx).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm của hàm hợp luỹ thừa: Với hàm số u = u(x), ta có công thức tính đạo hàm của u^n: (u^n)' = n * u^(n-1) * u'. Với n là số thực alpha: (u^alpha)' = alpha * u^(alpha-1) * u'.",
        BOOK_11_T2
    ),
    (
        "Ví dụ tính đạo hàm luỹ thừa hàm hợp: Đạo hàm của hàm số y = (2x + 1)^5 là: y' = 5 * (2x + 1)^4 * (2x + 1)' = 5 * (2x + 1)^4 * 2 = 10 * (2x + 1)^4.",
        BOOK_11_T2
    ),
    (
        "Đạo hàm của căn thức hàm hợp: Với u = u(x) > 0 có đạo hàm u', ta có công thức: (sqrt(u))' = u' / (2*sqrt(u)).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm các hàm số lượng giác cơ bản: (sin(x))' = cos(x); (cos(x))' = -sin(x); (tan(x))' = 1 / cos^2(x) = 1 + tan^2(x); (cot(x))' = -1 / sin^2(x) = -(1 + cot^2(x)).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm hàm lượng giác hợp (với u = u(x)): (sin(u))' = u' * cos(u); (cos(u))' = -u' * sin(u); (tan(u))' = u' / cos^2(u); (cot(u))' = -u' / sin^2(u).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm của hàm số mũ: Đạo hàm hàm số mũ tự nhiên (e^x)' = e^x; Với hàm hợp u = u(x): (e^u)' = u' * e^u. Đạo hàm hàm số mũ cơ số a: (a^x)' = a^x * ln(a) (với a > 0, a khác 1); Với hàm hợp: (a^u)' = u' * a^u * ln(a).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm của hàm số lôgarit: Đạo hàm lôgarit tự nhiên (ln(x))' = 1 / x (với x > 0); Với hàm hợp u = u(x) > 0: (ln(u))' = u' / u. Đạo hàm lôgarit cơ số a: (log_a(x))' = 1 / (x * ln(a)); Với hàm hợp: (log_a(u))' = u' / (u * ln(a)).",
        BOOK_11_T2
    ),
    (
        "Đạo hàm cấp hai: Đạo hàm cấp hai của hàm số y = f(x) là đạo hàm của đạo hàm cấp một: f''(x) = (f'(x))'. Ý nghĩa: Gia tốc tức thời của chuyển động s = s(t) là a(t) = s''(t).",
        BOOK_11_T2
    ),

    # --------------------------------------------------------------------------
    # 5. TOÁN 12 - TẬP 1
    # --------------------------------------------------------------------------
    (
        "Tính đơn điệu của hàm số và dấu của đạo hàm: Cho hàm số y = f(x) có đạo hàm trên khoảng K. Nếu f'(x) > 0 với mọi x thuộc K thì hàm số f(x) đồng biến trên khoảng K. Nếu f'(x) < 0 với mọi x thuộc K thì hàm số f(x) nghịch biến trên khoảng K. Nếu f'(x) = 0 với mọi x thuộc K thì hàm số f(x) là hàm hằng.",
        BOOK_12_T1
    ),
    (
        "Cực trị của hàm số: Giả sử hàm số f(x) liên tục trên khoảng (a, b) chứa điểm x0 và có đạo hàm trên (a, b) có thể trừ điểm x0. Nếu f'(x) đổi dấu từ dương sang âm khi x đi qua x0 thì x0 là điểm cực đại của f(x). Nếu f'(x) đổi dấu từ âm sang dương khi x đi qua x0 thì x0 là điểm cực tiểu của f(x).",
        BOOK_12_T1
    ),
    (
        "Dấu hiệu thứ hai tìm cực trị hàm số: Giả sử f'(x0) = 0 và f(x) có đạo hàm cấp hai f''(x0). Nếu f''(x0) < 0 thì x0 là điểm cực đại. Nếu f''(x0) > 0 thì x0 là điểm cực tiểu.",
        BOOK_12_T1
    ),
    (
        "Giá trị lớn nhất (GTLN) và giá trị nhỏ nhất (GTNN) của hàm số trên đoạn [a, b]: Quy tắc tìm GTLN và GTNN: 1. Tìm các điểm x1, x2, ..., xn thuộc (a, b) mà tại đó f'(x) = 0 hoặc f'(x) không xác định. 2. Tính các giá trị f(a), f(b), f(x1), ..., f(xn). 3. Số lớn nhất trong các giá trị đó là GTLN max f(x), số nhỏ nhất là GTNN min f(x).",
        BOOK_12_T1
    ),
    (
        "Đường tiệm cận đứng của đồ thị hàm số: Đường thẳng x = x0 được gọi là đường tiệm cận đứng của đồ thị hàm số y = f(x) nếu ít nhất một trong các điều kiện sau thoả mãn: lim_{x -> x0^+} f(x) = +vô cực, lim_{x -> x0^+} f(x) = -vô cực, lim_{x -> x0^-} f(x) = +vô cực, lim_{x -> x0^-} f(x) = -vô cực.",
        BOOK_12_T1
    ),
    (
        "Đường tiệm cận ngang của đồ thị hàm số: Đường thẳng y = y0 được gọi là đường tiệm cận ngang của đồ thị hàm số y = f(x) nếu lim_{x -> +vô cực} f(x) = y0 hoặc lim_{x -> -vô cực} f(x) = y0.",
        BOOK_12_T1
    ),
    (
        "Đường tiệm cận xiên của đồ thị hàm số: Đường thẳng y = ax + b (a khác 0) là tiệm cận xiên của đồ thị y = f(x) nếu lim_{x -> +vô cực} [f(x) - (ax + b)] = 0 hoặc lim_{x -> -vô cực} [f(x) - (ax + b)] = 0. Công thức tìm hệ số: a = lim_{x -> vô cực} [f(x) / x], b = lim_{x -> vô cực} [f(x) - a*x].",
        BOOK_12_T1
    ),
    (
        "Khảo sát và vẽ đồ thị hàm số bậc ba y = ax^3 + bx^2 + cx + d (a khác 0): Đạo hàm y' = 3ax^2 + 2bx + c. Nếu Delta_y' > 0, đồ thị có 2 điểm cực trị và nhận điểm uốn I(-b/(3a), y(-b/(3a))) làm tâm đối xứng. Nếu Delta_y' <= 0, hàm số đơn điệu trên R, không có cực trị.",
        BOOK_12_T1
    ),
    (
        "Khảo sát đồ thị hàm phân thức bậc nhất trên bậc nhất y = (ax + b) / (cx + d) (ad - bc khác 0, c khác 0): Đạo hàm y' = (ad - bc) / (cx + d)^2. Hàm số luôn đồng biến hoặc nghịch biến trên từng khoảng xác định. Tiệm cận đứng x = -d/c, tiệm cận ngang y = a/c. Giao điểm của hai đường tiệm cận là tâm đối xứng của đồ thị.",
        BOOK_12_T1
    ),
    (
        "Hệ toạ độ Oxyz trong không gian: Ba trục toạ độ Ox, Oy, Oz vuông góc với nhau từng đôi một tại gốc O. Vectơ đơn vị trên các trục là i_vec = (1, 0, 0), j_vec = (0, 1, 0), k_vec = (0, 0, 1). Toạ độ vectơ u_vec = (x, y, z) <=> u_vec = x*i_vec + y*j_vec + z*k_vec.",
        BOOK_12_T1
    ),
    (
        "Biểu thức toạ độ các phép toán vectơ trong Oxyz: Cho u_vec = (x1, y1, z1) và v_vec = (x2, y2, z2). Tổng: u_vec + v_vec = (x1+x2, y1+y2, z1+z2); Hiệu: u_vec - v_vec = (x1-x2, y1-y2, z1-z2); Tích với số k: k*u_vec = (k*x1, k*y1, k*z1); Tích vô hướng: u_vec . v_vec = x1*x2 + y1*y2 + z1*z2.",
        BOOK_12_T1
    ),
    (
        "Độ dài vectơ và khoảng cách hai điểm trong không gian Oxyz: Độ dài vectơ |u_vec| = sqrt(x^2 + y^2 + z^2). Khoảng cách giữa hai điểm A(xA, yA, zA) và B(xB, yB, zB) là AB = sqrt((xB - xA)^2 + (yB - yA)^2 + (zB - zA)^2). Toạ độ trung điểm M của AB là M((xA+xB)/2, (yA+yB)/2, (zA+zB)/2).",
        BOOK_12_T1
    ),
    (
        "Cosin góc giữa hai vectơ trong không gian Oxyz: cos(u_vec, v_vec) = (u_vec . v_vec) / (|u_vec| * |v_vec|) = (x1*x2 + y1*y2 + z1*z2) / (sqrt(x1^2 + y1^2 + z1^2) * sqrt(x2^2 + y2^2 + z2^2)). Điều kiện vuông góc: u_vec vuông góc v_vec <=> x1*x2 + y1*y2 + z1*z2 = 0.",
        BOOK_12_T1
    ),

    # --------------------------------------------------------------------------
    # 6. TOÁN 12 - TẬP 2 (NGUYÊN HÀM, TÍCH PHÂN, TOẠ ĐỘ KHÔNG GIAN, XÁC SUẤT)
    # --------------------------------------------------------------------------
    (
        "Định nghĩa nguyên hàm: Cho hàm số f(x) xác định trên khoảng K. Hàm số F(x) được gọi là một nguyên hàm của f(x) trên K nếu F'(x) = f(x) với mọi x thuộc K. Họ nguyên hàm của f(x) ký hiệu là integral f(x) dx = F(x) + C (C là hằng số tuỳ ý).",
        BOOK_12_T2
    ),
    (
        "Tính chất của nguyên hàm: integral f'(x) dx = f(x) + C; integral k * f(x) dx = k * integral f(x) dx (với k là hằng số khác 0); integral [f(x) +- g(x)] dx = integral f(x) dx +- integral g(x) dx.",
        BOOK_12_T2
    ),
    (
        "Bảng nguyên hàm của các hàm số thường gặp: integral 0 dx = C; integral 1 dx = x + C; integral x^alpha dx = x^(alpha+1) / (alpha + 1) + C (với alpha khác -1); integral (1/x) dx = ln|x| + C (x khác 0); integral e^x dx = e^x + C; integral a^x dx = a^x / ln(a) + C (a > 0, a khác 1); integral cos(x) dx = sin(x) + C; integral sin(x) dx = -cos(x) + C; integral (1 / cos^2(x)) dx = tan(x) + C; integral (1 / sin^2(x)) dx = -cot(x) + C.",
        BOOK_12_T2
    ),
    (
        "Phương pháp đổi biến số tính nguyên hàm: Nếu integral f(u) du = F(u) + C và u = u(x) có đạo hàm liên tục thì: integral f(u(x)) * u'(x) dx = F(u(x)) + C.",
        BOOK_12_T2
    ),
    (
        "Phương pháp nguyên hàm từng phần: Nếu hai hàm số u = u(x) và v = v(x) có đạo hàm liên tục trên K thì: integral u(x) * v'(x) dx = u(x) * v(x) - integral v(x) * u'(x) dx hay viết gọn là: integral u dv = u*v - integral v du.",
        BOOK_12_T2
    ),
    (
        "Định nghĩa tích phân (Công thức Newton-Leibniz): Cho hàm số f(x) liên tục trên đoạn [a, b]. Nếu F(x) là một nguyên hàm của f(x) trên [a, b] thì tích phân từ a đến b của f(x) là: integral_a^b f(x) dx = F(b) - F(a) = [F(x)]_a^b.",
        BOOK_12_T2
    ),
    (
        "Tính chất của tích phân: integral_a^a f(x) dx = 0; integral_a^b f(x) dx = -integral_b^a f(x) dx; integral_a^b k * f(x) dx = k * integral_a^b f(x) dx; integral_a^b [f(x) +- g(x)] dx = integral_a^b f(x) dx +- integral_a^b g(x) dx; Chèn điểm c: integral_a^b f(x) dx = integral_a^c f(x) dx + integral_c^b f(x) dx (với c thuộc đoạn [a, b]).",
        BOOK_12_T2
    ),
    (
        "Ứng dụng hình học của tích phân tính diện tích hình phẳng: Diện tích hình phẳng giới hạn bởi đồ thị hàm số y = f(x) liên tục, trục hoành Ox (y = 0) và hai đường thẳng x = a, x = b được tính bằng công thức: S = integral_a^b |f(x)| dx. Nếu giới hạn bởi hai đường cong y = f(x) và y = g(x) thì S = integral_a^b |f(x) - g(x)| dx.",
        BOOK_12_T2
    ),
    (
        "Ứng dụng hình học của tích phân tính thể tích vật thể tròn xoay: Thể tích khối tròn xoay tạo thành khi quay hình phẳng giới hạn bởi đồ thị hàm số y = f(x) liên tục, trục hoành và hai đường thẳng x = a, x = b quanh trục Ox là: V = pi * integral_a^b [f(x)]^2 dx.",
        BOOK_12_T2
    ),
    (
        "Phương trình tổng quát của mặt phẳng trong không gian Oxyz: Mặt phẳng (P) đi qua điểm M0(x0, y0, z0) và nhận vectơ n_vec = (A, B, C) (A^2 + B^2 + C^2 > 0) làm vectơ pháp tuyến có phương trình: A*(x - x0) + B*(y - y0) + C*(z - z0) = 0 hay Ax + By + Cz + D = 0 với D = -(A*x0 + B*y0 + C*z0).",
        BOOK_12_T2
    ),
    (
        "Khoảng cách từ điểm M0(x0, y0, z0) đến mặt phẳng (P): Ax + By + Cz + D = 0 trong không gian Oxyz: d(M0, P) = |A*x0 + B*y0 + C*z0 + D| / sqrt(A^2 + B^2 + C^2).",
        BOOK_12_T2
    ),
    (
        "Phương trình tham số và chính tắc của đường thẳng trong không gian Oxyz: Đường thẳng Delta đi qua M0(x0, y0, z0) có vectơ chỉ phương u_vec = (a, b, c) có phương trình tham số: x = x0 + a*t, y = y0 + b*t, z = z0 + c*t (t thuộc R). Phương trình chính tắc (khi a, b, c khác 0): (x - x0) / a = (y - y0) / b = (z - z0) / c.",
        BOOK_12_T2
    ),
    (
        "Phương trình mặt cầu trong không gian Oxyz: Mặt cầu (S) tâm I(a, b, c), bán kính R > 0 có phương trình: (x - a)^2 + (y - b)^2 + (z - c)^2 = R^2. Dạng khai triển x^2 + y^2 + z^2 - 2ax - 2by - 2cz + d = 0 là phương trình mặt cầu khi và chỉ khi a^2 + b^2 + c^2 - d > 0, với bán kính R = sqrt(a^2 + b^2 + c^2 - d).",
        BOOK_12_T2
    ),
    (
        "Khái niệm xác suất có điều kiện: Cho hai biến cố A và B với P(B) > 0. Xác suất của biến cố A với điều kiện biến cố B đã xảy ra, ký hiệu P(A|B), được tính bằng: P(A|B) = P(A ∩ B) / P(B). Quy tắc nhân xác suất: P(A ∩ B) = P(B) * P(A|B) = P(A) * P(B|A).",
        BOOK_12_T2
    ),
    (
        "Công thức xác suất toàn phần và công thức Bayes: Cho nhóm biến cố đầy đủ B1, B2, ..., Bn (xung khắc từng đôi và hợp bằng không gian mẫu, P(Bi) > 0). Với biến cố A bất kì, công thức xác suất toàn phần là: P(A) = sum_{i=1}^n P(Bi) * P(A|Bi). Công thức Bayes tính xác suất hậu nghiệm: P(Bk|A) = [P(Bk) * P(A|Bk)] / [sum_{i=1}^n P(Bi) * P(A|Bi)].",
        BOOK_12_T2
    ),
]


def _existing_texts(db_path: str) -> set:
    """Đọc trước tập text đã có trong bảng để tránh insert trùng."""
    if not os.path.isfile(db_path):
        return set()
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT text FROM textbook_passages").fetchall()
        return {r[0].strip() for r in rows}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def seed_full_curriculum(db_path: str | None = None):
    if db_path is None:
        db_path = os.path.join(os.path.dirname(__file__), '..', '2_Local_Edge_Node', DB_FILE)
        db_path = os.path.normpath(db_path)

    print("======================================================================")
    print("Seeding Complete High School Math Curriculum (Toan 10-11-12, 6 SGK)")
    print(f"Target DB: {db_path}")
    print("======================================================================")

    from textbook_verifier import TextbookPassageStore
    from nlp_engine.retriever import _load_embed_model
    _load_embed_model()

    store = TextbookPassageStore(db_path)
    before_count = store.count()
    existing = _existing_texts(db_path)
    print(f"Passages hiện có trước khi seed: {before_count}")

    added_count = 0
    skipped_count = 0

    for text, book_meta in CURRICULUM_PASSAGES:
        clean_t = text.strip()
        if clean_t in existing:
            skipped_count += 1
            continue

        store.add_passage(
            text=clean_t,
            subject="Toán",
            grade=book_meta["grade"],
            textbook_name=book_meta["name"],
            publisher=PUBLISHER,
            tier=1,
            source_doc=book_meta["doc"]
        )
        existing.add(clean_t)
        added_count += 1

    after_count = store.count()
    print(f"\n[Kết quả]")
    print(f"  + Đã thêm mới: {added_count} passages chuẩn hoá")
    print(f"  + Bỏ qua trùng lặp: {skipped_count}")
    print(f"  + Tổng số passages trong DB hiện tại: {after_count}")

    # Thống kê phân bố theo grade
    conn = sqlite3.connect(db_path)
    grade_stats = conn.execute("SELECT grade, COUNT(*) FROM textbook_passages GROUP BY grade ORDER BY grade").fetchall()
    print("\nThống kê theo khối lớp:")
    for g, cnt in grade_stats:
        print(f"  - Lớp {g}: {cnt} passages")

    doc_stats = conn.execute("SELECT source_doc, COUNT(*) FROM textbook_passages GROUP BY source_doc ORDER BY COUNT(*) DESC").fetchall()
    print("\nThống kê theo file tài liệu (source_doc):")
    for doc, cnt in doc_stats:
        print(f"  - {doc}: {cnt} passages")
    conn.close()
    print("======================================================================")


if __name__ == "__main__":
    import sys
    db_arg = sys.argv[1] if len(sys.argv) > 1 else None
    seed_full_curriculum(db_arg)
