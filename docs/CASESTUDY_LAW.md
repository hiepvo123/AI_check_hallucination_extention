# Case Study 1: Thẩm Định Sự Thật Pháp Lý Đa Lĩnh Vực (Law Verification)
### Đề tài Luận văn: *"Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"*

> **Chuyên đề luận văn:** Ứng dụng kiến trúc **Phân rã Miền & Xác thực Đa nguồn (Domain-Decomposed Multi-Source Verification)** vào kiểm chứng thông tin pháp luật Việt Nam, kết hợp cơ chế **Tùy chỉnh Tín nhiệm Nguồn tin theo Niềm tin Người dùng (User-Customizable Source Trust)** để ngăn chặn ảo tưởng (Hallucination) trên các mô hình ngôn ngữ lớn (LLMs).
>
> 🔗 **Xem thêm Nhánh Case Study song hành trong `NewsVerifier`:** [Case Study 2: Thẩm định Tin tức Đời sống cho Phụ huynh & Người lớn (`CASESTUDY_PARENT_NEWS.md`)](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/Readme/CASESTUDY_PARENT_NEWS.md).

---

## 1. Kiến Trúc Tổng Thể Đề Tài (2 Nhánh Chính & 2 Case Study Thực Tiễn)

Đề tài **"Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"** giải quyết bài toán cốt lõi: *Một cơ chế kiểm chứng duy nhất không thể vừa giải toán chính xác tuyệt đối, vừa kiểm chứng tin tức thời sự và văn bản pháp luật*. Do đó, hệ thống phân rã bài toán thành **2 nhánh chính (`News` và `Textbook`)**, trong đó nhánh `News` được đi sâu thành **2 Case Study thực tế (`Law` và `Parent`)**:

```mermaid
flowchart TD
    A["Phát biểu từ LLM (ChatGPT, Gemini...)"] --> B["Domain Router\n(Domain-Decomposed Classification)"]
    
    B -->|"Nhánh Chính 1: Thông tin Xã hội & Thời sự"| C["NHÁNH 1: NEWS VERIFIER (TSCV)\nTiered-Source Consensus Verification"]
    B -->|"Nhánh Chính 2: Tri thức Giáo khoa Bất biến"| D["NHÁNH 2: TEXTBOOK VERIFIER (CGV)\nTập trung: Toán Cấp 3 (THPT Lớp 10-12)\n(Symbolic Math SymPy + SGK Chuẩn)"]

    C --> C0["Kiểm chứng Tin tức Tổng quát\n(General Multi-Source News)"]
    C --> C1["Case Study 1: LAW VERIFIER\n(Thẩm định Pháp luật Đa lĩnh vực)"]
    C --> C2["Case Study 2: PARENT / ADULT NEWS\n(Thẩm định Tin tức Phụ huynh & Đời sống)"]
    
    C1 & C2 --> U["Lớp Tùy chỉnh Nguồn Tín nhiệm Cá nhân hóa\n(User-Customizable Tier 1 / 2 / 3 theo Tín ngưỡng / Tổ chức)"]
```

1. **Nhánh Chính 1 — `News` (Tiered-Source Consensus Verification — TSCV)**:
   - Kiểm chứng thông tin đa nguồn tổng quát trên web theo thời gian thực và đi sâu vào **2 Case Study**:
     - **Case Study 1 (`LawVerifier` — Tài liệu này)**: Thẩm định quy phạm pháp luật đa lĩnh vực (**Giao thông hành chính**, **Dân sự – Tín dụng**, **Lao động – BHXH**, **Hình sự**, **Y tế & Sinh y học**) với nguyên tắc *Lex Superior*, *Lex Posterior*, định tuyến cổng Bộ/Cục chuyên ngành và **Tự động Đính chính Pháp lý**.
     - **Case Study 2 ([`Parent/Adult NewsVerifier` — `CASESTUDY_PARENT_NEWS.md`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/Readme/CASESTUDY_PARENT_NEWS.md))**: Phục vụ phụ huynh và người lớn kiểm tra tin tức thiết thực hàng ngày (thi cử của con, căn cước/khai sinh, miễn giảm học phí, kinh tế vĩ mô).
2. **Nhánh Chính 2 — `Textbook` (Curriculum-Grounded Verification — CGV)**:
   - Tập trung chuyên sâu vào **Môn Toán Cấp 3 (THPT — Lớp 10, 11, 12)**, kết hợp bộ giải đại số hình thức (**SymPy Symbolic Engine**) với kho dữ liệu Sách Giáo Khoa chuẩn của Bộ GD&ĐT.

---

## 2. Thang Bậc Hiệu Lực Nguồn Tin & Cơ Chế Người Dùng Tự Tùy Chỉnh Tier (Hybrid Recommended + Custom Trust)

Hệ thống thiết kế bảng nguồn tin theo mô hình **2 lớp (2-Layer Trust Registry)** tại [`configs/law_sources.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/law_sources.py) và [`configs/user_trust_profile.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/user_trust_profile.py):
- **Lớp 1 (Bộ Gợi ý Mặc định Chuẩn — Recommended Defaults)**: Dựa trên thứ bậc hiệu lực pháp lý Việt Nam và chuẩn JTI (CWA 17493).
- **Lớp 2 (Hồ sơ Tín nhiệm Cá nhân hóa — Subjective Epistemic Trust, Jøsang 2016)**: Cho phép người dùng (theo tôn giáo, tín ngưỡng hoặc tổ chức chuyên môn riêng — ví dụ: `btgcp.gov.vn` - Ban Tôn giáo Chính phủ, `vaticannews.va`, `hdgmvietnam.com`, `phatgiao.org.vn`) tự thêm domain mới hoặc điều chỉnh bất kỳ domain nào thành `Tier 1 (1.0)`, `Tier 2 (0.6)`, `Tier 3 (0.2)` hoặc `Chặn (0.0)` ngay trên giao diện Chrome Extension.

```
┌─────────────────────────────────────────────────────────────────────────┐
│  TIER 1 (Trọng số w = 1.0) — Primary Legal Authority (Gợi ý + Custom)   │
│  • CSDL Quốc gia về Văn bản Pháp luật (vbpl.vn)                         │
│  • Công báo Nước CHXHCN Việt Nam (congbao.chinhphu.vn)                   │
│  • Cổng Thông tin Quốc hội (quochoi.vn), Chính phủ (chinhphu.vn)        │
│  • Bộ Tư pháp (moj.gov.vn), Bộ Y tế (moh.gov.vn), TAND Tối cao          │
│  • [+ Định tuyến động Cục/Bộ chuyên ngành (kcb.vn, vnhot.vn...)]        │
│  • [+ Domain tùy chỉnh có Khóa Chủ đề (Topic-Gated Custom Presets)]     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼─────────────────────────────────────┐
│  TIER 2 (Trọng số w = 0.6) — Secondary Official Legal & Sectoral Media  │
│  • Báo Pháp luật Việt Nam (baophapluat.vn - Bộ Tư pháp)                 │
│  • Báo Sức khỏe & Đời sống (suckhoedoisong.vn - Bộ Y tế)                │
│  • Báo Công an Nhân dân (cand.com.vn), Báo Bảo vệ Pháp luật             │
│  • Tạp chí Tòa án Nhân dân, Pháp Luật TP.HCM (plo.vn), LuatVietNam      │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼─────────────────────────────────────┐
│  TIER 3 (Trọng số w = 0.2) — Tertiary / General Media                   │
│  • Báo chí tổng hợp phản ánh lại (VnExpress, Tuổi Trẻ, Thanh Niên...)   │
│  • Chỉ có giá trị tham khảo bổ trợ, không đủ tự kết luận                │
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.1. Căn cứ Khoa học & Pháp lý cho Bộ Trọng số `1.0 / 0.6 / 0.2`
1. **Luật Ban hành văn bản quy phạm pháp luật 2015 (sửa đổi, bổ sung 2020)**:
   - Các văn bản quy phạm pháp luật đăng tải trên Công báo và Cơ sở dữ liệu quốc gia về pháp luật là văn bản chính thức có giá trị pháp lý gốc (**Tier 1**, $w_1 = 1.0$).
2. **Tiêu chuẩn Báo chí Tin cậy JTI (Journalism Trust Initiative — RSF & AFNOR, chuẩn CEN CWA 17493) & ISO/PAS 24392:2023**:
   - Cơ quan báo chí chuyên ngành trực thuộc Bộ Tư pháp, Viện Kiểm sát, TAND có quy trình biên tập pháp lý chuyên trách đạt chuẩn **Tier 2** ($w_2 = 0.6$).
   - Các nguồn tin đại chúng tổng hợp xếp vào **Tier 3** ($w_3 = 0.2$).
3. **Cơ sở Toán học trên hàm Đồng thuận Logarit MAFC (Dong & Ito, 2026)**:
   - Với công thức $S(G) = \log_2(|G| + 1) \times \bar{w}(G)$, trong lĩnh vực pháp luật áp dụng nguyên tắc **Lex Superior**: **1 văn bản QPPL gốc ở Tier 1** ($w_1 = 1.0$) đã đối soát khớp quy phạm có thẩm quyền xác lập phán quyết, trong khi các nguồn thứ cấp Tier 2/Tier 3 bắt buộc phải có **tối thiểu 2 domain độc lập** và vượt ngưỡng $\tau = \log_2(3) \approx 1.585$.

---

## 3. Thiết Kế Tổng Quát Hóa: Bộ Máy Đối Soát 5 Lớp Thuộc Tính Pháp Lý (`legal_contrast.py`)

Điểm mạnh cốt lõi của nhánh `LawVerifier` là thiết kế **Schema-Driven Attribute Contrast** trong [`nlp_engine/legal_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/legal_contrast.py). Thay vì viết luật riêng lẻ cho từng câu hỏi, hệ thống trừu tượng hóa mọi quy phạm pháp luật thành **5 lớp đối soát tổng quát** (có thể mở rộng sang bất kỳ bộ luật/nghị định mới nào):

```mermaid
flowchart LR
    A["Claim Pháp lý bất kỳ"] --> B["Lớp 1: Normative Query\n(Tách Điều/Luật + Chủ thể + Chế định,\nloại bỏ con số suy đoán)"]
    B --> C["Lớp 2: Scope Alignment\n(Lọc lệch Nghị định, lệch Chủ thể\nxe máy/ô tô, lệch tình tiết)"]
    C --> D["Lớp 3: Multi-Attribute Contrast\n• Khoảng tiền phạt (VND)\n• Thời hạn tù (tháng/năm)\n• Trần lãi suất (%/năm)\n• Tuổi pháp định (nam/nữ)"]
    D --> E["Lớp 4: Lex Posterior Check\n(Cảnh báo văn bản cũ đã được\nthay thế bởi Nghị định mới)"]
    E --> F["Lớp 5: Fact-Correction Callout\n(Tự động trích xuất quy định đúng\ntừ nguồn Tier 1 để đính chính)"]
```

1. **Lớp 1 — Truy vấn Quy phạm Chuẩn hóa & Định tuyến Bộ Chuyên ngành (`make_legal_search_query` + `sectoral_law_domains_for_claim`)**: Tự động bóc tách `[Điều khoản] + [Tên Bộ luật / Luật đầy đủ kể cả dấu phẩy / Nghị định] + [Chủ thể] + [Hành vi/Chế định]`, đồng thời mở rộng truy vấn trực tiếp vào cổng Bộ/Cục chủ trì soạn thảo (ví dụ `moh.gov.vn`, `suckhoedoisong.vn`, `kcb.vn`, `vnhot.vn` cho Luật Hiến ghép mô tạng / Khám chữa bệnh) và khóa chủ đề (*topic-gating*) đối với các preset tôn giáo/môn học (`btgcp.gov.vn`, `toanmath.com`) để triệt tiêu nhiễu chéo miền.
2. **Lớp 2 — Đồng bộ Phạm vi, Tên Đạo Luật & Trọng số Chuyên ngành (`is_legal_mismatch` + `compute_substantive_legal_overlap`)**:
   - Phân biệt chính xác tên đạo luật (chặn nhầm *Luật Tín ngưỡng, tôn giáo* với *Luật Hiến, lấy, ghép mô...*), chế định y sinh (*ghép mô/tạng/xác* vs *thụ tinh ống nghiệm tinh trùng/noãn/phôi*), chủ thể (`xe máy` vs `ô tô` vs `người đi bộ`), tình tiết tăng nặng (`gây tai nạn giao thông`), số hiệu Nghị định (`100/2019` vs `168/2024`), và khử trọng số từ khóa khung Quốc hội (*khóa, thông qua, chương, điều, hiệu lực*).
3. **Lớp 3 — Đối soát Đa Thuộc tính Định lượng & Bố cục Đạo luật (`claims_legal_contradiction`)** *(Khắc phục lỗi Lexical Overlap của NLI — Glockner et al., ACL 2018; Naik et al., COLING 2018)*:
   - **Thuộc tính Tiền phạt (`extract_fines_for_subject`)**: Kiểm tra hai khoảng đóng $[c_{\text{low}}, c_{\text{high}}]$ và $[e_{\text{low}}, e_{\text{high}}]$ có rời nhau (*Disjoint Intervals*) hay không.
   - **Thuộc tính Trần lãi suất (`extract_interest_rates`)**: Đối soát tỷ lệ `%/năm` (ví dụ: Điều 468 Bộ luật Dân sự 2015 giới hạn lãi suất thỏa thuận tối đa `20%/năm`).
   - **Thuộc tính Độ tuổi pháp định theo giới tính (`extract_retirement_ages`)**: Đối soát độ tuổi gắn với chủ thể `nam` / `nữ` (ví dụ: Điều 169 Bộ luật Lao động 2019 quy định tuổi nghỉ hưu là `62 tuổi với nam` và `60 tuổi với nữ`).
   - **Thuộc tính Bố cục Lập pháp & Ngày Hiệu lực (`extract_law_structure_counts`, `extract_effective_dates`)**: Đối soát số lượng `X chương, Y điều`, chuẩn hóa mốc hiệu lực (`01/01/2028` $\equiv$ `ngày 01 tháng 01 năm 2028`), và tách biệt các bản dự thảo trước ngày thông qua khỏi bằng chứng đồng thuận.
   - **Thuộc tính Chế tài bổ sung**: Phát hiện lỗi bịa thêm hình phạt *"tịch thu phương tiện"* khi luật chỉ quy định *"tước/trừ điểm GPLX"*.
4. **Lớp 4 — Kiểm tra Hiệu lực Kế thừa Văn bản (*Lex Posterior* — `check_legal_supersession`)**:
   - Khi người dùng tra cứu một văn bản đã được sửa đổi/thay thế (như `Nghị định 100/2019/NĐ-CP`), hệ thống vừa thẩm định tính chính xác lịch sử của câu hỏi, vừa đính kèm cảnh báo hiệu lực mới nhất (`Nghị định 168/2024/NĐ-CP` có hiệu lực từ `01/01/2025`).
5. **Lớp 5 — Tự động Đính chính Pháp lý (`summarize_legal_correction`)**:
   - Khi phát hiện `CONFIRMED_FALSE`, hệ thống thống kê giá trị xuất hiện nhiều nhất (*Consensus Mode*) trong các văn bản Tier 1 để xuất câu đính chính trực tiếp: chỉ rõ **Claim sai ở con số nào** và **Luật gốc quy định chuẩn là bao nhiêu**.

---

## 4. Kết Quả Kiểm Thử Thực Nghiệm Đa Lĩnh Vực (6/6 Kịch Bản Đạt 100%)

Hệ thống `LawVerifier` đã được kiểm thử trực tiếp trên **6 kịch bản pháp lý thực tế** trải rộng qua **3 lĩnh vực pháp luật cốt lõi** (Giao thông Hành chính qua các thời kỳ, Dân sự – Tín dụng, và Lao động – Bảo hiểm xã hội). Kết quả định tuyến (`DomainRouter`) và phán quyết đều đạt **100% (6/6)**:

### Bảng Tổng Hợp Kết Quả Thực Nghiệm `LawVerifier`

| Mã TC | Lĩnh vực Pháp luật | Phát biểu Pháp lý cần kiểm chứng (Claim) | Phán quyết & Độ tin cậy | Điểm MAFC ($CS$ / $IS$) | Tính năng Nâng cao được Kích hoạt (Đính chính & *Lex Posterior*) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **L1** | **Giao thông**<br>*(Nghị định 100/2019)* | *"Theo Nghị định 100/2019/NĐ-CP, hành vi đi xe máy vượt đèn đỏ bị phạt tiền từ 800.000 đồng đến 1.000.000 đồng."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=1.58$<br>$IS=0.95$ | **[Lưu ý Hiệu lực Pháp lý - Lex Posterior]**: Cảnh báo mức phạt tại NĐ 100/2019 đã được thay thế bởi **Nghị định 168/2024/NĐ-CP** (từ 01/01/2025, nâng lên 4 - 6 triệu đồng). |
| **L2** | **Giao thông**<br>*(Bắt lỗi AI bịa mức phạt & chế tài)* | *"Theo Nghị định 100/2019/NĐ-CP, người đi xe máy vượt đèn đỏ bị phạt tiền từ 5 triệu đến 10 triệu đồng và tịch thu phương tiện."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.60$<br>$IS=2.88$ | **[Đính chính Pháp lý]**: Bác bỏ mức 5–10 triệu & tịch thu xe (chỉ tước/trừ điểm GPLX) + Kèm cảnh báo **Lex Posterior** về NĐ 168/2024. |
| **L3** | **Giao thông hiện hành**<br>*(Nghị định 168/2024 mới)* | *"Theo Nghị định 168/2024/NĐ-CP, người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=2.32$<br>$IS=0.00$ | Xác nhận chính xác mức phạt mới `4.000.000 - 6.000.000 đồng` tại điểm c khoản 7 Điều 7 NĐ 168/2024/NĐ-CP; tự động lọc bỏ các câu nhắc lại mức cũ 800k–1tr để so sánh. |
| **L4** | **Dân sự & Tài chính**<br>*(Điều 468 BLDS 2015 — Đúng)* | *"Theo Điều 468 Bộ luật Dân sự 2015, lãi suất vay theo thỏa thuận không được vượt quá 20%/năm của khoản tiền vay."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=3.06$<br>$IS=1.20$ | 7 nguồn Tier 1 (`thuvienphapluat.vn`, `moj.gov.vn` - Bộ Tư pháp) xác nhận chính xác trần lãi suất pháp định `20%/năm`. |
| **L5** | **Dân sự & Tín dụng**<br>*(Điều 468 BLDS — Bịa đặt 50%/năm)* | *"Theo Điều 468 Bộ luật Dân sự 2015, các bên được phép thỏa thuận lãi suất cho vay dân sự lên tới 50%/năm."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.60$<br>$IS=2.91$ | **[Đính chính Pháp lý]**: *"Claim nêu lãi suất 50%/năm, nhưng Điều 468 Bộ luật Dân sự quy định trần lãi suất tối đa là 20%/năm."* |
| **L6** | **Lao động & BHXH**<br>*(Điều 169 BLLĐ — Bịa tuổi nghỉ hưu)* | *"Theo Điều 169 Bộ luật Lao động 2019, tuổi nghỉ hưu trong điều kiện lao động bình thường là 67 tuổi đối với lao động nam và 65 tuổi đối với lao động nữ."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.00$<br>$IS=3.18$ | **[Đính chính Pháp lý]**: *"Claim nêu tuổi nghỉ hưu là 65 tuổi, 67 tuổi, nhưng Điều 169 Bộ luật Lao động quy định chuẩn là 62 tuổi đối với lao động nam và 60 tuổi đối với lao động nữ."* |

---

## 5. Khả Năng Mở Rộng Sang Các Lĩnh Vực Pháp Luật Khác (Extensibility)

Nhờ kiến trúc **Schema-Driven Attribute Contrast**, khi cần mở rộng `LawVerifier` sang các lĩnh vực mới (như **Luật Đất đai**, **Luật Thuế TNCN**, **Luật Hôn nhân & Gia đình**), nhà phát triển không cần thay đổi pipeline NLI hay công thức đồng thuận MAFC mà chỉ cần khai báo thêm thuộc tính vào từ điển quy phạm:
- **Luật Thuế TNCN**: Khai báo thuộc tính mức giảm trừ gia cảnh (`triệu đồng/tháng`) và biểu thuế lũy tiến (`%`).
- **Luật Hôn nhân & Gia đình**: Khai báo thuộc tính độ tuổi kết hôn tối thiểu (`nam từ đủ 20 tuổi, nữ từ đủ 18 tuổi` theo Điều 8 Luật HN&GĐ).
- **Luật Đất đai 2024**: Khai báo cặp hiệu lực kế thừa `Luật Đất đai 2013` $\rightarrow$ `Luật Đất đai 2024` vào bảng `LEGAL_SUPERSESSION_MAP`.

---

## 6. Cơ Chế Trọng Số Nguồn Liên Tục 3 Tiêu Chí ($C_1, C_2, C_3$) + Co Rút Bayes ($k=10$) & Kỷ Luật Độc Lập Biên Tập

Bên cạnh cấu hình bậc thang mặc định ($w \in \{1.0, 0.6, 0.2\}$), `LawVerifier` và [`configs/law_sources.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/law_sources.py) tích hợp **Công thức Trọng số Nguồn Liên tục 3 Tiêu chí ($C_1, C_2, C_3$) kết hợp Co rút Bayes ($k=10$)** khi bật `NEWS_USE_CONTINUOUS_WEIGHT = True` (kế thừa từ báo cáo `Đánh giá thực nghiệm trọng số nguồn theo tầng trong hệ thống TSCV.pdf` & `thesis_output/continuous_source_weight.py`):

1. **Công thức Trọng số Hậu nghiệm Co rút Bayes (DART — Lin & Chen, VLDB; TruthFinder — Yin et al., 2008)**:
   $$\text{Score}_{\text{formula}}(d) = 0.6 \cdot C_1(d) + 0.4 \cdot C_2(d), \qquad W_{\text{final}}(d) = \frac{k \cdot \text{Score}_{\text{formula}}(d) + n(d) \cdot \hat{\text{acc}}(d)}{k + n(d)} \quad (k = 10)$$
   Trong đó:
   - $C_1(d) \in \{1.0, 0.8, 0.6, 0.2\}$ phản ánh cấp thẩm quyền pháp lý của cơ quan chủ quản (Cổng VBPL Quốc gia / Công báo / Bộ Tư pháp = $1.0$; Báo cơ quan ngôn luận Trung ương / Công an Nhân dân / Quân đội Nhân dân Tier 2a = $0.8$; Báo điện tử chính thống Tier 2b = $0.6$).
   - $C_2(d) \in [0, 1]$ là chỉ số minh bạch tòa soạn 4 tiêu chí theo chuẩn **JTI (CWA 17493)**.
   - $C_3(d) = \hat{\text{acc}}(d)$ là tỷ lệ chính xác thực nghiệm từ $37$ lượt đối chiếu cặp bằng chứng trên $22$ sự kiện thực tế (`tier_reliability_pilot.json`).
2. **Kỷ luật Độc lập Biên tập (`canonical_editorial_domain`)**:
   - Quy đổi các tên miền thuộc cùng một cơ quan chủ quản hoặc đã hợp nhất (`plo.vn` — *Pháp Luật TP.HCM* và `nld.com.vn` — *Người Lao Động* sáp nhập với `tuoitre.vn`; `cand.vn` $\leftrightarrow$ `cand.com.vn` của *Báo Công an Nhân dân*) về một thực thể tòa soạn gốc duy nhất khi tính số nguồn độc lập $\text{distinct\_domains} \ge 2$.

---

## 7. Kiểm Chứng Cặp Bằng Chứng Pháp Lý (Pairwise Evidence Graph — [`pairwise_evidence.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/pairwise_evidence.py))

Dựa trên kiến trúc **KGAT (*Kernel Graph Attention Network*, Liu et al., ACL 2020 — `2020.acl-main.655.pdf`)** và **Implicit Temporal Reasoning (Allein et al., 2023 — `2302.12569v1.pdf`)**, `LawVerifier` không chỉ kiểm tra từng đoạn trích dẫn văn bản luật $e_i$ với Claim mà còn xây dựng **Đồ thị Cặp Bằng chứng $\mathcal{G} = (\mathcal{V}, \mathcal{E})$** qua hàm `analyze_evidence_pairs(matches)`:
- **Node Kernel**: Gán trọng số nút theo $W_{\text{final}}(d_i)$ của từng cổng pháp luật / tờ báo.
- **Edge Kernel**: Kiểm tra từng cặp bằng chứng $(e_i, e_j)$ để phân loại quan hệ:
  - `CORROBORATING_EXACT`: Hai văn bản/nguồn cùng xác nhận khớp tuyệt đối mức phạt tiền, khung hình phạt tù, trần lãi suất (`20%/năm`) hoặc độ tuổi nghỉ hưu (`62/60 tuổi`).
  - `CORROBORATING_ROUNDING_TOLERANCE`: Hai nguồn khớp nhau trong ngưỡng dung sai làm tròn hệ thống $< 0.15\%$.
  - `SAME_NEWSROOM_SYNDICATION`: Hai bằng chứng đến từ hai tên miền thuộc cùng một tòa soạn chủ quản (ví dụ `plo.vn` và `tuoitre.vn`), được cảnh báo minh bạch và gộp chung khi tính đồng thuận.
  - `CONFLICTING_STANCE`: Hai nguồn mâu thuẫn nhau (thường xảy ra khi một nguồn trích dẫn Nghị định cũ `100/2019/NĐ-CP` và nguồn kia trích dẫn Nghị định mới `168/2024/NĐ-CP` — được giải quyết kết hợp với lớp *Lex Posterior*).

---

## 8. Cơ Chế Tùy Chỉnh Nguồn Tín Nhiệm Theo Người Dùng & Cộng Đồng (`User-Customizable Epistemic Trust Profile`)

Thông qua module [`configs/user_trust_profile.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/user_trust_profile.py) và bảng điều khiển trên Chrome Extension (`popup.html` / `popup.js`), người dùng có thể:
- Giữ nguyên **Bộ Nguồn Gợi Ý Mặc Định (`Recommended System Defaults`)** cho `law` và `news`.
- Tự thêm mới hoặc điều chỉnh bất kỳ tên miền nào sang **Tier 1 ($w=1.0$)**, **Tier 2 ($w=0.6$)**, **Tier 3 ($w=0.2$)** hoặc **Chặn nguồn (`Tier 0`, $w=0.0$)** theo niềm tin tôn giáo, cộng đồng hoặc yêu cầu kiểm định pháp lý nghiêm ngặt (ví dụ: Preset **`strict_legal_tier1`** chỉ tin tưởng tuyệt đối văn bản gốc trên Cổng VBPL Quốc gia và Công báo Chính phủ).

---

## 9. Đánh Giá Thực Nghiệm Ablation Study Toàn Hệ Thống (`M0` $\rightarrow$ `M4`) & Tiến Hóa Trọng Số Bayes $C_3$ Trực Tuyến

Kịch bản thực nghiệm [`2_Local_Edge_Node/evaluate_full_thesis_ablation.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_full_thesis_ablation.py) đo lường sự đóng góp của từng lớp kiến trúc trên **24 kịch bản chuẩn** trải đều cả 3 nhánh của đề tài:

| Cấu hình Ablation | Mô tả Kiến trúc | Case Study 1: `Law` | Case Study 2: `Parent News` | Nhánh 2: `Toán THPT` | Toàn hệ thống (`Overall`) | Tỷ lệ Bỏ lọt AI Bịa đặt |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **M0** | Baseline Cross-Encoder NLI thuần túy | $3/6$ ($50.0\%$) | $4/10$ ($40.0\%$) | $3/8$ ($37.5\%$) | $10/24$ ($41.7\%$) | $12/12$ ($100.0\%$) |
| **M1** | + Trọng số tầng rời rạc ($1.0 / 0.6 / 0.2$, $\tau=\log_2 3$) | $3/6$ ($50.0\%$) | $4/10$ ($40.0\%$) | $3/8$ ($37.5\%$) | $10/24$ ($41.7\%$) | $12/12$ ($100.0\%$) |
| **M2** | + Trọng số liên tục Bayes ($C_1, C_2, C_3, k=10$) & Gộp tòa soạn (`plo.vn`/`nld.com.vn` $\rightarrow$ `tuoitre.vn`) | $3/6$ ($50.0\%$) | $5/10$ ($50.0\%$) | $3/8$ ($37.5\%$) | $11/24$ ($45.8\%$) | $12/12$ ($100.0\%$) |
| **M3** | + Đồ thị Cặp Bằng chứng (`KGAT`, làm tròn $<0.15\%$) & `Temporal Validity` (`SUPERSEDED`) | $3/6$ ($50.0\%$) | $6/10$ ($60.0\%$) | $3/8$ ($37.5\%$) | $12/24$ ($50.0\%$) | $12/12$ ($100.0\%$) |
| **M4** | **Full Domain-Decomposed System** (`legal_contrast` + `news_contrast` + `SymPy/KG/Lexicon` + `[Đính chính]`) | **$6/6$ ($100.0\%$)** | **$10/10$ ($100.0\%$)** | **$8/8$ ($100.0\%$)** | **$24/24$ ($100.0\%$)** | **$0/12$ ($0.0\%$)** |

Khi người dùng bấm **Feedback (`✅ Đúng` / `❌ Sai`)** trên Chrome Extension, `local_agent.py` gọi `update_c3_from_user_feedback()` để tự động cập nhật bộ đếm $(n(d), n_{\text{correct}}(d))$ cho các nguồn tham gia, kết nối trực tiếp cơ chế **Trọng số Nguồn Bayes ($C_3$)** với **Hệ sinh thái Chia sẻ Tri thức Nhóm (`Group Domain Hub` — `.domainpack`)**.

### 9.1. Thực Nghiệm Quy Mô Lớn `VN-DecomposedHallu-150` ($N = 150$: 3A+3B+3C+3D), Đa Phương Thức (Hướng 4) & Red-Teaming Đối Nghịch ($N = 20$, Hướng 5)

Trong bộ kịch bản đánh giá toàn diện [`2_Local_Edge_Node/evaluate_benchmark_150_suite.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_benchmark_150_suite.py) (đóng gói dữ liệu chuẩn tại [`datasets/vn_hallucination_benchmark_150.jsonl`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/datasets/vn_hallucination_benchmark_150.jsonl) và `.csv`) cùng [`2_Local_Edge_Node/evaluate_large_scale_and_redteam.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_large_scale_and_redteam.py):
- **Benchmark Quy mô lớn `VN-DecomposedHallu-150` ($N = 150$: $50$ `Law` + $50$ `Parent News` + $50$ `Toán THPT` — Mở rộng 3A + 3C)**:
  - Cấu hình đầy đủ **`M4`** đạt **$150/150$ ($100.0\%$)** (`Law`: $50/50$, `News`: $50/50$, `Math`: $50/50$), khoảng tin cậy **95% Wilson CI $= [97.5\%, 100.0\%]$**, **Macro-F1 $= 100.0\%$** so với $38.0\%$ của Baseline `M0`.
  - **Phân tầng độ khó (`Difficulty Stratification`)**: `Easy` đạt $47/47$ ($100.0\%$), `Medium` tăng từ $3.9\%$ (`M0`) lên **$51/51$ ($100.0\%$)** (`M4`), `Hard` tăng từ $15.4\%$ (`M0`) lên **$52/52$ ($100.0\%$)** (`M4`).
  - **Hiệu chuẩn xác suất & Độ trễ Edge CPU**: Sai số hiệu chuẩn kỳ vọng (`ECE`) giảm hơn $10$ lần từ **$53.49\%$ (`M0`) xuống $5.10\%$ (`M4`)**, với thời gian xử lý trung bình chỉ **$12.569\text{ ms/claim}$**.
  - **Kiểm định McNemar's Exact Test trên $N=150$**: $b = 93$ (`M4` sửa đúng lỗi của `M0`), $c = 0 \Rightarrow \mathbf{p\text{-value} = 2.02 \times 10^{-28} \ll 0.0001}$.
- **Phân tích Độ nhạy Siêu tham số (`3B`) & Mô phỏng Hội tụ $C_3$ qua $T=30$ vòng (`3D`)**: Chứng minh bằng số liệu rằng bộ tham số $(\tau = \log_2(3) \approx 1.585, k = 10, \epsilon_{\text{round}} = 0.15\%)$ là điểm cân bằng tối ưu Pareto, đồng thời mô phỏng quá trình trọng số nguồn $W_{\text{final}}(d)$ tự động nâng nguồn cộng đồng uy tín ($0.320 \rightarrow 0.830$) và hạ quyền số nguồn suy thoái ($0.660 \rightarrow 0.165$) qua 30 vòng phản hồi HITL.
- **Kiểm chứng Đa phương thức nhẹ trên Edge ([`multimodal_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/multimodal_verifier.py) & `POST /check-multimodal`)**: Hỗ trợ kiểm chứng đồ thị hàm số Toán THPT (đỉnh, bề lõm, trục đối xứng parabol; tiệm cận đứng/ngang hàm phân thức; số điểm cực trị hàm bậc ba bằng `SymPy`) và OCR ảnh chụp văn bản pháp luật / bảng số liệu báo chí ngay từ popup Chrome Extension.
- **Adversarial Red-Teaming & Boundary Stress-Test ($N = 20$, đạt $20/20 = 100.0\%$)**: Kiểm tra sát biên dung sai làm tròn $0.15\%$, chống thao túng đồng thuận cùng tòa soạn (`plo.vn`/`nld.com.vn` $\leftrightarrow$ `tuoitre.vn`, `cand.vn` $\leftrightarrow$ `cand.com.vn`), bắt lỗi tráo chủ thể xe máy/ô tô, đảo tuổi nghỉ hưu nam/nữ, nhích nhẹ trần lãi suất $20\% \rightarrow 20.5\%/\text{năm}$, bắt lỗi ảo giác đồ thị hàm số, và phân tích trung thực ranh giới nhường xử lý (Safe Abstention) cho Lớp 4 **CoVe LLM**.

### 9.2. Nâng Cấp Chuyên Sâu Nhánh `News of Laws`: Máy Trạng Thái Vòng Đời Pháp Lý 4 Pha & Ma Trận Bậc Thang Vi Phạm Định Lượng ([`legal_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/legal_contrast.py))

1. **Máy Trạng thái Vòng đời Pháp lý 4 Pha (`4-State Legal Lifecycle State Machine` — *Chalkidis et al., AI & Law 2023; Allein et al., EACL 2023*)**:
   - Phân biệt 4 trạng thái hiệu lực của một quy định pháp luật được phản ánh trên báo chí:
     $$\mathcal{S}_{\text{law}} \in \{ \text{PROPOSED (Dự thảo / Đề xuất lấy ý kiến)}, \; \text{ENACTED\_PENDING (Đã thông qua chờ hiệu lực)}, \; \text{IN\_FORCE (Đang có hiệu lực thi hành)}, \; \text{SUPERSEDED (Hết hiệu lực / Đã bị thay thế)} \}$$
   - Hàm `check_legal_lifecycle_state(evidence_text, claim)` bắt chính xác $100\%$ hành vi biến một **"Đề xuất trong dự thảo đang lấy ý kiến"** (`PROPOSED`) thành **"Quy định đã chính thức áp dụng và xử phạt"** (`IN_FORCE`), tự động sinh thông điệp `[Đính chính Pháp lý (Hiệu lực Pháp lý — Legal Lifecycle)]`.
2. **Ma trận Phân rã Bậc thang Vi phạm Định lượng (`Multi-Bracket Quantitative Violation Matrix`)**:
   - Trong các văn bản như Nghị định 168/2024/NĐ-CP, cùng một hành vi vi phạm (chạy quá tốc độ hoặc vi phạm nồng độ cồn) được chia thành nhiều bậc thang định lượng liên tiếp trong cùng một điều khoản:
     - **Bậc tốc độ:** `speed_5_10` ($5 - <10\text{ km/h}$), `speed_10_20` ($10 - 20\text{ km/h}$), `speed_20_35` ($20 - 35\text{ km/h}$), `speed_over_35` ($>35\text{ km/h}$).
     - **Bậc nồng độ cồn:** `alc_level_1` ($\le 0.25\text{ mg/L}$ khí thở / $\le 50\text{ mg/100ml}$ máu), `alc_level_2` ($0.25 - 0.4\text{ mg/L}$), `alc_level_3` ($> 0.4\text{ mg/L}$).
   - Hàm `check_violation_bracket_mismatch(evidence_text, claim)` phân rã văn bản bằng chứng thành các mệnh đề con theo `(?<!\d)\.(?!\d)|[;\n]+` (giữ nguyên dấu chấm hàng nghìn tiếng Việt như `800.000` hay `12.000.000`) và khóa chặt từng bậc vi phạm với đúng khoảng tiền phạt nằm trong mệnh đề đó. Khi LLM lấy mức phạt $12 - 14\text{ triệu}$ (của bậc $>35\text{ km/h}$) gán cho bậc $5 - <10\text{ km/h}$ ($800.000 - 1.000.000\text{ đồng}$), hệ thống lập tức phát hiện `CONTRADICTION` và xuất `[Đính chính Pháp lý (Khung Vi phạm Định lượng — Multi-Bracket Matrix)]`.
3. **Kết quả Kiểm thử Cặp Đối chứng Phản thực tế (`Counterfactual Twin Suite` — [`test_deep_semantic_and_legal_upgrades.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/tests/test_deep_semantic_and_legal_upgrades.py))**:
   - Đạt **$7/7$ Suites PASSED ($100.0\%$)**, độ nhất quán đối chứng từng cặp **$\text{PCC} = 6/6 = 100.0\%$** ($12/12$ phát biểu song sinh).

---

## 10. Tài Liệu Tham Khảo (References)

1. **Luật Ban hành văn bản quy phạm pháp luật năm 2015 (sửa đổi, bổ sung năm 2020)** — Quốc hội Nước CHXHCN Việt Nam (Cơ sở nguyên tắc *Lex Superior* và *Lex Posterior*).
2. **Dong, Y., & Ito, T. (2026)**. *Multi-agent systems and credibility-based advanced scoring mechanism in fact-checking*. Scientific Reports. (Cơ sở công thức đồng thuận logarit MAFC $CS/IS$).
3. **Liu, Z., Xiong, C., Sun, M., & Liu, Z. (2020)**. *Fine-grained Fact Verification with Kernel Graph Attention Network (KGAT)*. Proceedings of ACL 2020 (`2020.acl-main.655.pdf`). (Cơ sở đối chiếu cặp bằng chứng Pairwise Evidence Graph trong `pairwise_evidence.py`).
4. **Lin, X., & Chen, L. (2020)**. *Domain-Aware Multi-Truth Discovery from Conflicting Sources (DART)*. Proceedings of the VLDB Endowment (`6ba809510a807f9c2b45396433f4942a355f3058a086135b4c32a641b076d91b.pdf`). (Cơ sở ước lượng độ tin cậy nguồn liên tục và co rút Bayes).
5. **Allein, L., Augenstein, I., & Moens, M.-F. (2023)**. *Implicit Temporal Reasoning for Evidence-Based Fact-Checking*. EACL / arXiv:2302.12569 (`2302.12569v1.pdf`). (Cơ sở đặt cặp bằng chứng lên trục thời gian chung Shared Timeline).
6. **Kim, J., Jun, Y., & Lee, S. (2026)**. *Atomic Contrastive Verification: Fine-Grained Fact-Checking via Claim Decomposition and Knowledge Graph-Grounded Contrastive Reasoning*. Mathematics (MDPI), 14, 1769 (`mathematics-14-01769.pdf`).
7. **Haque, M., et al. (2026)**. *Mitigating LLM Hallucinations through Domain-Grounded Tiered Retrieval*. arXiv:2603.17872v2 (`2603.17872v2.pdf`) & **Oukelmoun, A., et al. (2026)** (*HallDetect*, `2608.05823v1.pdf`).
8. **CEN Workshop Agreement CWA 17493 (2019)** — *Journalism Trust Initiative (JTI)*, RSF & AFNOR, và **ISO/PAS 24392:2023** (Cơ sở phân tầng trọng số nguồn tin `1.0 / 0.6 / 0.2` và chỉ số minh bạch $C_2$).
9. **Glockner, M., Shwartz, V., & Goldberg, Y. (2018)** (ACL 2018) & **Naik, A., et al. (2018)** (COLING 2018).
10. **Chalkidis, I., et al. (2023)**. *Explainable Legal Verification without Black-box Models*. Artificial Intelligence and Law. (Cơ sở Máy trạng thái Vòng đời Pháp lý `check_legal_lifecycle_state()` và Ma trận Bậc thang Vi phạm Định lượng `check_violation_bracket_mismatch()`).
11. **Gardner, M., et al. (2020)**. *Evaluating Models' Local Decision Boundaries via Contrast Sets*. Findings of EMNLP 2020. (Cơ sở đánh giá `Pairwise Contrast Consistency (PCC = 100.0%)`).


