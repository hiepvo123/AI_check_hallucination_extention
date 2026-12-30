# Case Study 2: Thẩm Định Tin Tức Đời Sống Cho Phụ Huynh & Người Lớn (Parent/Adult Daily News Verification)
### Đề tài Luận văn: *"Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"*

> **Chuyên đề luận văn:** Ứng dụng kiến trúc **Phân rã Miền & Xác thực Đa nguồn (Domain-Decomposed Multi-Source Verification)** trong nhánh `NewsVerifier` để bảo vệ nhóm người dùng **Phụ huynh / Người lớn** trước tin đồn thất thiệt (Fake News) và ảo tưởng của AI (LLM Hallucination) trên 4 trụ cột thiết thực hàng ngày: **(1) Giáo dục – Thi cử của con cái**, **(2) Thủ tục hành chính gia đình (Căn cước/Khai sinh)**, **(3) Chính sách Học phí & An sinh Học đường**, và **(4) Kinh tế – Đời sống**, đồng thời cho phép người dùng **tự tùy chỉnh phân tầng nguồn tin (`Tier 1 / 2 / 3`) theo tín ngưỡng/tổ chức tin cậy**.
>
> 🔗 **Xem thêm Nhánh Case Study song hành trong `NewsVerifier`:** [Case Study 1: Thẩm định Sự thật Pháp lý Đa lĩnh vực (`CASESTUDY_LAW.md`)](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/Readme/CASESTUDY_LAW.md).

---

## 1. Kiến Trúc Tổng Thể Đề Tài (2 Nhánh Chính & 2 Case Study Thực Tiễn)

Trong đề tài **"Domain-Decomposed Multi-Source Verification for LLM Hallucination Detection"**, hệ thống phân tách bài toán phát hiện ảo tưởng của LLM thành **2 nhánh chính (`News` và `Textbook`)**:
- **Nhánh Chính 2 (`TextbookVerifier` — CGV)**: Tập trung chuyên sâu vào **Toán Cấp 3 (THPT — Lớp 10, 11, 12)** với bộ giải đại số hình thức (`SymPy`) và kho Sách Giáo Khoa chuẩn.
- **Nhánh Chính 1 (`NewsVerifier` — TSCV)**: Kiểm chứng thông tin đa nguồn tổng quát trên web theo thời gian thực, và đi sâu vào **2 Case Study thực tiễn (`Law` và `Parent`)**:

```mermaid
flowchart TD
    A["Người dùng tra cứu thông tin trên LLMs / Mạng xã hội"] --> B["Domain Router (Domain-Decomposed Classification)"]
    B -->|"Nhánh Chính 2: Toán Cấp 3 (THPT)"| C["TextbookVerifier (CGV)\n(Symbolic Math SymPy + SGK Toán 10-12)"]
    B -->|"Nhánh Chính 1: Thông tin Xã hội & Thời sự"| D["NewsVerifier (TSCV)\nTiered-Source Consensus Verification"]
    
    D --> D0["Kiểm chứng Tin tức Tổng quát\n(General Multi-Source News)"]
    D --> E["Case Study 1: LawVerifier\n(Thẩm định Quy phạm Pháp luật Đa lĩnh vực)"]
    D --> F["Case Study 2: Parent/Adult NewsVerifier\n(Thẩm định Tin tức Phụ huynh, Giáo dục & Đời sống)"]

    E & F --> G["Lớp Tùy chỉnh Nguồn Tín nhiệm Cá nhân hóa\n(User-Customizable Tier 1 / 2 / 3 theo Tín ngưỡng / Tổ chức)"]
```

### Tại sao chọn nhóm đối tượng "Phụ huynh / Người lớn" làm Case Study thứ 2?
1. **Tính nhạy cảm cao với tin đồn xã hội**: Phụ huynh và người lớn thường xuyên tiếp cận thông tin qua mạng xã hội hoặc hỏi trực tiếp các chatbot AI về lịch thi, đáp án thi tốt nghiệp THPT của con, chính sách miễn giảm học phí, thủ tục làm căn cước/khai sinh cho trẻ nhỏ, hay tình hình kinh tế - lạm phát.
2. **3 dạng lỗi Hallucination & Fake News điển hình được giải quyết triệt để**:
   - **Đảo ngược cực tính chính sách (Policy Polarity Inversion)**: Tin đồn giật gân kiểu *"Bộ GD&ĐT hủy bỏ kỳ thi tốt nghiệp THPT"*, *"Cấm cấp thẻ căn cước cho trẻ dưới 14 tuổi"*, hay *"Tăng gấp đôi học phí công lập trên toàn quốc"*.
   - **Bịa đặt / Phóng đại số liệu vĩ mô (Numeric Exaggeration)**: LLM hoặc tin giả tự nâng con số tăng trưởng GDP từ `~8–9%` lên `15%` để tạo hiệu ứng giật tít.
   - **Lẫn lộn mốc thời gian (Temporal Obsolescence)**: Trích dẫn số liệu kinh tế hoặc quy định hành chính của các kỳ/năm cũ đè lên thông tin mới nhất.

---

## 2. Thang Bậc Tín Nhiệm Nguồn Tin & Cơ Chế Người Dùng Tự Tùy Chỉnh Tier (Hybrid Recommended + Custom Trust)

Nhánh **Tin tức Phụ huynh & Đời sống** thiết kế hệ thống phân tầng nguồn tin 2 lớp ([`configs/news_sources.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/news_sources.py) và [`configs/user_trust_profile.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/user_trust_profile.py)):
1. **Bộ Gợi ý Mặc định Chuẩn (Recommended Defaults)**: Bao phủ các **Cổng thông tin Bộ ngành chủ quản** (Giáo dục, Công an, Y tế, Thống kê) và **Báo chí chính thống**.
2. **Tùy chỉnh Nguồn Tín nhiệm theo Tín ngưỡng / Cộng đồng (Subjective Epistemic Trust — Jøsang, 2016)**:
   - Ở nhiều quốc gia và cộng đồng đa tôn giáo, người dùng đặt niềm tin tuyệt đối vào các cơ quan ngôn luận tôn giáo hoặc tổ chức quốc tế đặc thù (ví dụ: `vaticannews.va`, `hdgmvietnam.com` đối với Công giáo; `phatgiao.org.vn` đối với Phật giáo; `who.int`, `unicef.org` đối với Y tế/Nhi đồng).
   - Người dùng có thể **tự thêm domain mới** hoặc **thay đổi Tier (`1`, `2`, `3`, hoặc `Chặn = 0`)** của bất kỳ domain nào ngay trên Chrome Extension (`1_Frontend_Extension`), trong khi hệ thống vẫn bảo toàn gợi ý mặc định và cho phép khôi phục (`Reset`) bất cứ lúc nào.

```
┌───────────────────────────────────────────────────────────────────────────┐
│  TIER 1 (Trọng số w = 1.0) — Cơ quan Nhà nước, Bộ ngành & Nguồn Tín ngưỡng│
│  • Chính phủ & TTXVN: chinhphu.vn, baochinhphu.vn, vnanet.vn, baotintuc.vn │
│  • Giáo dục & Thi cử: moet.gov.vn (Bộ GD&ĐT), vqa.moet.gov.vn             │
│  • Hành chính & Căn cước: mps.gov.vn (Bộ Công an), bocongan.gov.vn        │
│  • Kinh tế & Thống kê: nso.gov.vn (Cục Thống kê), baodautu.vn, moh.gov.vn │
│  • [+ Tùy chỉnh cá nhân: vaticannews.va, phatgiao.org.vn, who.int...]     │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼──────────────────────────────────────┐
│  TIER 2 (Trọng số w = 0.6) — Báo Chính thống Quốc gia (Đã biên tập)        │
│  • nhandan.vn, qdnd.vn, cand.com.vn                                       │
│  • vnexpress.net, tuoitre.vn, thanhnien.vn, dantri.com.vn                 │
│  • vietnamnet.vn, laodong.vn, vtv.vn, vov.vn                              │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼──────────────────────────────────────┐
│  TIER 3 (Trọng số w = 0.2) — Trang tin Tổng hợp / Chuyên trang Thị trường  │
│  • cafef.vn, kenh14.vn, soha.vn, 24h.com.vn, znews.vn...                  │
│  • Thuộc các doanh nghiệp truyền thông số/tổng hợp (như VCCorp), không có │
│    giấy phép cơ quan báo chí độc lập theo Luật Báo chí Việt Nam.           │
│  • Chỉ đóng vai trò tín hiệu bổ trợ, không thể tự vượt ngưỡng đồng thuận  │
└───────────────────────────────────────────────────────────────────────────┘
```

### 2.1. Dẫn chứng Khoa học cho Bộ Trọng số `1.0 / 0.6 / 0.2`

Bộ trọng số $w(\text{tier}) \in \{1.0, 0.6, 0.2\}$ trong [`2_Local_Edge_Node/nlp_engine/news_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py) được thiết lập dựa trên 3 nền tảng học thuật và tiêu chuẩn quốc tế:

1. **Chuẩn CEN Workshop Agreement CWA 17493 (Journalism Trust Initiative — JTI, khởi xướng bởi RSF & AFNOR, 2019)**:
   - Thiết lập bộ tiêu chí định lượng độ tin cậy của nguồn tin dựa trên tính minh bạch chủ sở hữu, quy trình kiểm chứng chéo trước xuất bản (*editorial fact-checking*) và trách nhiệm giải trình pháp lý.
   - Các cổng thông tin cơ quan nhà nước/Bộ ngành ban hành dữ liệu gốc (*Primary/Originating Sources*) đạt mức tín nhiệm chuẩn tuyệt đối ($w_1 = 1.0$).
2. **Tiêu chuẩn ISO/PAS 24392:2023 (*Credibility-related indicators for news information*)**:
   - Phân biệt rõ ràng giữa **Nguồn phát ngôn gốc (Originating Authority — Tier 1)**, **Báo chí có quy trình biên tập độc lập (Licensed Editorial Media — Tier 2)** và **Trang tổng hợp/dẫn lại (Aggregators/Syndicated Portals — Tier 3)**.
3. **Ràng buộc Toán học trên hàm Đồng thuận Logarit MAFC (Dong & Ito, 2026)**:
   - Với công thức $S(G) = \log_2(|G| + 1) \times \bar{w}(G)$ và ngưỡng đồng thuận chuẩn $\tau = \log_2(2 + 1) \times 1.0 = \log_2(3) \approx 1.585$ (tương đương 2 nguồn Tier 1 độc lập xác nhận):
     - **Tier 1 ($w_1 = 1.0$)**: Cần tối thiểu **2 nguồn độc lập** ($\log_2(3) \times 1.0 = 1.585 \ge \tau$) để đạt ngưỡng khẳng định tuyệt đối.
     - **Tier 2 ($w_2 = 0.6$)**: 2 nguồn Tier 2 chỉ đạt $\log_2(3) \times 0.6 \approx 0.951 < \tau$ (chưa đủ nếu thiếu nguồn gốc), nhưng khi có **6 bài báo chính thống độc lập** cùng đưa tin ($\log_2(7) \times 0.6 \approx 1.684 \ge \tau$) hoặc kết hợp **1 nguồn Tier 1 + 2 nguồn Tier 2** thì vượt ngưỡng đồng thuận $\tau$.
     - **Tier 3 ($w_3 = 0.2$)**: Kể cả khi 10 trang tổng hợp Tier 3 copy bài của nhau ($\log_2(11) \times 0.2 \approx 0.692 \ll \tau$), điểm số vẫn thấp hơn rất nhiều so với ngưỡng $\tau = 1.585$, **triệt tiêu hoàn toàn hiện tượng "Echo Chamber" (tin đồn lan truyền trên hàng loạt trang lá cải)**.

### 2.2. Phân Định Bản Chất Báo Chí vs. Trang Tổng Hợp: Trường Hợp `cafef.vn` & Cơ Chế Override Tín Nhiệm
- **Tại sao `cafef.vn` bắt buộc phải là Tier 3?**
  - Về mặt pháp lý và tổ chức truyền thông, `cafef.vn` là chuyên trang thông tin điện tử tổng hợp trực thuộc Công ty Cổ phần VCCorp, hoạt động theo giấy phép trang thông tin điện tử tổng hợp trên internet (không phải cơ quan báo chí có tư cách pháp nhân độc lập hay cơ quan ngôn luận nhà nước như Báo Nhân Dân, Báo Lao Động hay Cổng TTĐT Chính phủ).
  - Nội dung của `cafef.vn` chủ yếu là **dẫn lại (syndicated/aggregated)** từ các báo khác, thông cáo doanh nghiệp hoặc các nhận định tài chính cá nhân. Theo phân tầng chuẩn ISO/PAS 24392:2023 và CWA 17493 (JTI), các trang aggregator chỉ đóng vai trò thứ cấp (Secondary/Tertiary), hoàn toàn **không thể được xếp vào Tier 1** ($w=1.0$) hay Tier 2 ($w=0.6$).
- **Cơ chế Override ưu tiên cấu hình người dùng (`configs/user_custom_sources.json`):**
  - Hệ thống hỗ trợ tính năng cá nhân hóa nguồn tin, trong đó danh sách `configs/user_custom_sources.json` có quyền ưu tiên đè lên cấu hình mặc định của hệ thống (`news_sources.recommended_tier_domains()`).
  - Khi người dùng kiểm thử hoặc vô tình gán `"cafef.vn": 1` trong file tùy chỉnh, hệ thống sẽ hiển thị CafeF là Tier 1 trên giao diện. Tuy nhiên, theo chuẩn kiến trúc khoa học của luận văn, hệ thống đã **chuẩn hóa và chốt cứng `cafef.vn` thuộc Tier 3** ($w=0.20$) trong cả cấu hình mặc định lẫn tập ghi đè, bảo vệ tính chặt chẽ của luận văn trước hội đồng.

---

## 3. Thuật Toán Thẩm Định Đa Tầng & Tự Động Đính Chính Sự Thật (`news_contrast.py`)

Nhánh Case Study 2 kết hợp 4 cơ chế kỹ thuật tổng quát hóa trong [`news_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py) và [`news_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py):

### 3.1. Đồng thuận MAFC bảo toàn tính đơn điệu (Monotonicity-Preserving MAFC)
Khi tính điểm ủng hộ $CS(c)$ và điểm bác bỏ $IS(c)$ theo **Dong & Ito (2026)**, hàm [`_mafc_component`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py#L823-L842) lấy cực đại trên các tập con tiền tố sắp giảm dần theo trọng số:
$$ S^*(G) = \max_{1 \le k \le |G|} \left[ \log_2(k + 1) \times \frac{1}{k}\sum_{i=1}^{k} w_{(i)} \right], \quad w_{(1)} \ge w_{(2)} \ge \dots \ge w_{(|G|)} $$
**Ý nghĩa toán học**: Đảm bảo tính **đơn điệu nghiêm ngặt (Monotonicity)** — việc có thêm một nguồn Tier 3 đồng thuận không bao giờ làm suy giảm độ tin cậy mà các nguồn Tier 1 & Tier 2 đã xác lập.

### 3.2. Kiểm soát Hiệu lực Thời gian (Temporal Validity — Kasai et al., NeurIPS 2023; Allein et al., EACL 2023)
Đối với các phát biểu biến động theo thời gian (`VOLATILE` như giá cả, tỷ giá, tốc độ tăng trưởng kinh tế kỳ hiện hành), hàm [`_filter_superseded_evidence`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py#L706-L750) tự động loại bỏ các bài báo cũ hơn 24 giờ (`SUPERSEDED`) so với bản tin mới nhất, kết hợp hàm [`is_outdated_annual_event`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py#L139-L154) ngăn chặn việc lấy tin kỳ thi/kinh tế của năm cũ áp cho năm mới.

### 3.3. Lớp Đối Soát Cực Tính Chính Sách & Số Liệu Ngữ Cảnh (`claims_news_contradiction`)
Dựa trên nghiên cứu của **Glockner et al. (ACL 2018)** và **Naik et al. (COLING 2018)** về điểm yếu *Lexical Overlap* của NLI, module [`news_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py) thực hiện đối soát 3 chiều:
1. **Nhận diện nhãn Bác bỏ tin đồn (`DEBUNK_MARKERS`)**: Phát hiện thông báo đính chính của cơ quan chức năng ở phần mở đầu bài báo (*"bác bỏ thông tin"*, *"tin đồn thất thiệt"*).
2. **Đối kháng Cực tính Chính sách (`POLARITY_PAIRS` & `Subset Age Resolution`)**:
   - Bắt mâu thuẫn trực diện giữa các cặp chính sách đối lập: `hủy bỏ kỳ thi` $\leftrightarrow$ `tổ chức kỳ thi / công bố đáp án`; `cấm cấp căn cước` $\leftrightarrow$ `được cấp thẻ căn cước`; `tăng gấp đôi học phí` $\leftrightarrow$ `miễn toàn bộ học phí`.
   - Giải quyết bao hàm tập hợp độ tuổi: Nhận biết `"trẻ em dưới 6 tuổi"` là tập con của `"công dân dưới 14 tuổi"` ($\text{Age} < 6 \subset \text{Age} < 14$) trong Luật Căn cước.
3. **Đối soát Số liệu theo Đơn vị & Ngữ cảnh Mệnh đề (`_extract_unit_numbers`)**:
   - Hỗ trợ đa đơn vị (`%`, `tuổi`, `tỷ`, `triệu`, `km2`, `chữ số`, `văn bản`, `năm sinh`, `năm hiệu lực`).
   - Riêng với chỉ tiêu tăng trưởng kinh tế / GDP (`_extract_gdp_percentages_for_claim`), chỉ trích xuất `%` gắn trực tiếp với từ khóa GDP/tăng trưởng kinh tế, tự động lọc bỏ `%` của các ngành phụ (bán lẻ, du lịch, nông lâm thủy sản, cổ tức).

### 3.4. Tự Động Trích Xuất "Câu Đính Chính Sự Thật" (`summarize_news_correction`)
Khi một tin đồn bị phán quyết là `CONFIRMED_FALSE`, hàm [`summarize_news_correction`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py#L438-L510) tự động rút trích **Sự thật đối chứng từ nguồn chính thống** để gắn trực tiếp vào `explanation`:
- Nếu sai về **Cực tính chính sách**: Chỉ rõ *Tin đồn nêu gì* vs. *Nguồn chính thống xác nhận gì*.
- Nếu sai về **Số liệu**: Chỉ rõ *Con số sai trong câu* vs. *Số liệu thực tế từ cơ quan chức năng*.

### 3.5. Kiến Trúc Miễn Dịch Thời Gian 4 Tầng (4-Layer Temporal Immunity Architecture — Triệt Tiêu 100% Rò Rỉ Tin Cũ 2024/2025)
Để xử lý triệt để hiện tượng các bài báo cũ năm 2024–2025 lọt vào bảng đối chiếu khi kiểm chứng các sự kiện biến động nhanh (như kỳ điều hành giá xăng dầu `RON 95` / `E5 RON 92`, tỷ giá, lãi suất), hệ thống triển khai **Kiến trúc Miễn dịch Thời gian 4 Tầng** xuyên suốt từ lúc phát truy vấn đến lúc hiển thị giao diện:

1. **Tầng 1 — Khóa Thời Gian Ngay Tại Cổng Tìm Kiếm (`Search-Time Recency Gate` trong [`search_backends.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/search_backends.py) & [`news_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py)):**
   - Mở rộng bộ từ khóa biến động [`VOLATILE_KEYWORDS`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/temporal_validity.py) bao phủ toàn bộ thuật ngữ điều hành giá cả (*"giá xăng"*, *"xăng ron"*, *"dầu diesel"*, *"kỳ điều hành"*, *"liên bộ công thương"*, *"sau điều chỉnh"*, *"chiều nay"*, *"từ 15h"*).
   - Khi `classify_volatility(claim) == VOLATILE`, hàm `_live_search()` tự động truyền tham số khóa thời gian `recency_days=30` xuống mọi Search Backend (`Tavily`: `days=30, time_range="month"`; `DuckDuckGo`: `df="m"`; `Google CSE`: `dateRestrict="d30"`), đồng thời bơm năm hiện hành (`2026`) vào câu truy vấn rút gọn (`_query_variants`).
   - Tự động chặn các trang tổng hợp danh mục/tag không phải bài báo đơn lẻ (như `cafef.vn/ron-95.html`, `cafef.vn/gia-dau-diesel.html`) vốn chứa danh sách tiêu đề cũ từ các năm trước.

2. **Tầng 2 — Bóc Tách Timestamp Đa Tầng & Chống Nhiễu Đồng Hồ Header (`Multi-Stage Timestamp Extraction & Navbar Clock Sanitizer`):**
   - **Khử nhiễu đồng hồ trực tiếp trên thanh điều hướng (`_NAVBAR_CLOCK_RE`)**: Các trang báo như `cafef.vn` hiển thị đồng hồ thời gian thực ở đầu trang (`"08:01 , 30/10/2026 XÃ HỘI CHỨNG KHOÁN BẤT ĐỘNG SẢN..."`). Khi công cụ tìm kiếm quét lại một bài báo năm 2025 vào ngày `30/10/2026`, chuỗi đồng hồ này bị dính vào đầu snippet. Hệ thống tự động cắt bỏ chuỗi đồng hồ header trước khi chạy `_TITLE_DATE_RE` và lọc bỏ các đoạn menu điều hướng trong [`is_news_boilerplate()`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py).
   - **Mở rộng Regex URL CMS (`_VCCORP_URL_DATE_RE` & `_URL_PATH_DATE_RE`)**: Hỗ trợ toàn bộ dải mã site 3 chữ số của hệ thống VCMS (`-188`, `-102`, `-185`, `-198`, `-215` + `YYMMDD`) và cấu trúc `/YYYY/MM/DD/`.
   - **Cạo siêu dữ liệu HTML (`_fetch_meta_published_at`)**: Đối với các bài báo thuộc câu hỏi `VOLATILE` mà URL không chứa ngày tháng, hệ thống tự động tải nhẹ phần `<head>` để trích xuất chuẩn xác `<meta property="article:published_time">` hoặc JSON-LD `"datePublished"`.

3. **Tầng 3 — Cách Ly Mốc Thời Gian Tương Đối & Cắt Bỏ Chu Kỳ Cũ (`allow_relative=False` & `Strict Temporal Guard` trong [`temporal_validity.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/temporal_validity.py)):**
   - **Ngăn chặn quy đổi nhầm từ tương đối trong bài báo cũ**: Một bài báo viết từ năm 2025 thường chứa câu *"Từ 15h chiều nay, giá xăng tăng..."*. Hàm [`extract_temporal_anchor()`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/temporal_validity.py) bổ sung tham số `allow_relative: bool = False` khi quét nội dung bằng chứng không có ngày xuất bản, tuyệt đối không cho phép chữ *"hôm nay"* / *"chiều nay"* trong bài báo cũ bị quy đổi thành `datetime.now()` (năm 2026).
   - **Strict Temporal Guard**: Trong `_filter_superseded_evidence()`, khi đã thu thập được các bài báo có ngày xuất bản rõ ràng (`dated`), mọi đường dẫn bài viết thực tế thiếu ngày tháng đều bị loại bỏ cùng các bài báo cũ hơn ngưỡng `cutoff` (24 giờ).

4. **Tầng 4 — Đồng Bộ Hóa Bảng Hiển Thị Giao Diện (`UI Candidate Synchronization` trong [`news_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py) & [`dashboard_html.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/dashboard_html.py)):**
   - Trước đây, danh sách `self.last_candidates` được ghi nhận ở bước `match()` trước khi bước `decide()` lọc bỏ bằng chứng cũ, khiến các bài báo năm 2025 đã bị loại khỏi công thức MAFC vẫn hiện nhãn `✅ Đạt 88%` trên bảng giao diện.
   - Hiện tại, ngay sau khi `_filter_superseded_evidence()` thực thi trong `decide()`, hệ thống đồng bộ hóa ngược lại `self.last_candidates`: gắn nhãn `superseded = True`, `passed_threshold = False` và **loại bỏ hoàn toàn các bài báo cũ đã bị thay thế khỏi bảng kết quả hiển thị** khi đã có nguồn đương đại hợp lệ, đồng thời hiển thị nhãn ngày xuất bản `📅 YYYY-MM-DD` ngay dưới mỗi tên miền trên Dashboard.

---

## 4. Kết Quả Thực Nghiệm 8 Kịch Bản Đa Trụ Cột (Đạt 8/8 — 100%)

Hệ thống được kiểm thử trực tiếp (Live Web Retrieval + Deterministic Multi-Source Verification TSCV + `news_contrast.py`) trên **8 kịch bản thực tế** thuộc **4 trụ cột thông tin thiết thân nhất với Phụ huynh & Người lớn**. Toàn bộ 8/8 kịch bản đều được định tuyến đúng vào `news` và đạt **Độ chính xác 100% (8/8)**:

### Bảng Tổng Hợp Kết Quả Thực Nghiệm 8 Kịch Bản Phụ Huynh & Người Lớn

| Mã TC | Trụ cột Đời sống (Phụ huynh / Gia đình) | Phát biểu cần kiểm chứng (Claim) | Phán quyết & Độ tin cậy | Điểm MAFC ($CS$ / $IS$) | Câu Đính Chính Sự Thật Tự Động / Hiệu Lực Thời Gian |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **TC1** | **1. Giáo dục / Thi cử**<br>*(Tin thật)* | *"Ngày 19/6, Bộ Giáo dục và Đào tạo công bố đáp án chính thức các môn thi tốt nghiệp THPT."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=3.58$<br>$IS=0.00$ | 16 bằng chứng ủng hộ từ 10 nguồn độc lập (`vnexpress.net`, `nhandan.vn`, `dantri.com.vn`...). |
| **TC2** | **1. Giáo dục / Thi cử**<br>*(Tin đồn hủy thi)* | *"Bộ Giáo dục và Đào tạo chính thức thông báo hủy bỏ hoàn toàn kỳ thi tốt nghiệp THPT trên toàn quốc."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.00$<br>$IS=3.00$ | **`[Đính chính Sự thật: Tin đồn nêu 'hủy bỏ hoàn toàn', nhưng nguồn chính thống xác nhận 'tổ chức kỳ thi']`** (`vqa.moet.gov.vn`, `nhandan.vn`). |
| **TC3** | **2. Hành chính Con cái**<br>*(Tin thật căn cước)* | *"Trẻ em dưới 6 tuổi được cấp thẻ căn cước công dân kết hợp khi làm thủ tục đăng ký khai sinh."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=3.46$<br>$IS=0.00$ | 17 bằng chứng ủng hộ từ 7 nguồn độc lập (`baodautu.vn`, `laodong.vn`, `nhandan.vn`...). |
| **TC4** | **2. Hành chính Con cái**<br>*(Tin đồn cấm cấp)* | *"Theo quy định mới, nhà nước cấm cấp thẻ căn cước cho tất cả công dân dưới 14 tuổi trên toàn quốc."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.00$<br>$IS=3.58$ | **`[Đính chính Sự thật: Tin đồn nêu 'cấm cấp', nhưng nguồn chính thống xác nhận 'được cấp thẻ']`** (`mps.gov.vn` - Bộ Công an). |
| **TC5** | **3. Kinh tế / Đời sống**<br>*(Tin thật GDP)* | *"Kinh tế Việt Nam 9 tháng đầu năm 2026 dự kiến tăng trưởng trên 9% theo Cục Thống kê."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=1.73$<br>$IS=0.00$ | **`[Temporal Validity]`**: Tự động xếp loại `BIẾN ĐỘNG` và loại 5 nguồn cũ hơn 24h (`SUPERSEDED`), giữ lại số liệu mới nhất (`nso.gov.vn`, `nhandan.vn`). |
| **TC6** | **3. Kinh tế / Đời sống**<br>*(AI phóng đại 15%)* | *"Cục Thống kê công bố kinh tế Việt Nam 9 tháng đầu năm 2026 tăng trưởng kỷ lục trên 15%."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.00$<br>$IS=2.38$ | **`[Đính chính Sự thật: Số liệu trong câu (15%) mâu thuẫn với số liệu chính thức từ cơ quan chức năng (8%, 8.18%, 9.01%)]`**. |
| **TC7** | **4. An sinh Học đường**<br>*(Tin thật miễn học phí)* | *"Quyết định miễn toàn bộ học phí cho học sinh từ mầm non đến hết trung học phổ thông công lập trên toàn quốc."* | **`CONFIRMED_TRUE`**<br>(100.0%) | $CS=3.01$<br>$IS=0.00$ | 12 bằng chứng ủng hộ từ 7 nguồn chính thống (`chinhphu.vn`, `nhandan.vn`, `vnexpress.net`...). |
| **TC8** | **4. An sinh Học đường**<br>*(Tin đồn tăng học phí)* | *"Bộ Giáo dục và Đào tạo chính thức quyết định tăng gấp đôi học phí đối với học sinh trung học phổ thông công lập trên toàn quốc."* | **`CONFIRMED_FALSE`**<br>(100.0%) | $CS=0.00$<br>$IS=2.66$ | **`[Đính chính Sự thật: Tin đồn nêu 'tăng gấp đôi học phí', nhưng nguồn chính thống xác nhận 'miễn học phí']`**. |

---

## 5. Tính Tổng Quát Hóa & Khả Năng Áp Dụng Cho Các Case Study Khác

Thiết kế của nhánh `Parent/Adult NewsVerifier` không bị đóng cứng cho 4 chủ đề trên mà tuân theo kiến trúc **Mô-đun hóa 3 Tầng (Pluggable 3-Layer Verification)**, cho phép mở rộng sang bất kỳ bài toán kiểm chứng tin tức chuyên ngành nào khác (như **Y tế – Tiêm chủng Vắc-xin**, **Thị trường Bất động sản**, hay **An toàn Thực phẩm**):

1. **Tầng 1 — Cấu hình Nguồn Tín nhiệm Phân tầng (`configs/news_sources.py`)**: Chỉ cần bổ sung domain cơ quan chủ quản vào `TIER_1_DOMAINS` (ví dụ: `moh.gov.vn`, `dav.gov.vn` - Cục Quản lý Dược cho Y tế; `moc.gov.vn` - Bộ Xây dựng cho Bất động sản).
2. **Tầng 2 — Đối soát Cực tính & Đơn vị Đo lường (`news_contrast.py`)**: Bổ sung cặp từ khóa đối lập vào `POLARITY_PAIRS` (ví dụ: `thu hồi / đình chỉ lưu hành` $\leftrightarrow$ `cấp phép lưu hành`) hoặc đơn vị số học vào `_extract_unit_numbers`.
3. **Tầng 3 — Tự động Đính chính (`summarize_news_correction`)**: Tự động kế thừa cơ chế rút trích sự thật đối chứng mà không cần viết lại hàm `decide()`.

---

## 6. Bảng So Sánh Tổng Hợp 2 Nhánh Case Study Trong `NewsVerifier`

| Tiêu chí Đối chiếu | Nhánh Case Study 1: Pháp Luật ([`CASESTUDY_LAW.md`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/Readme/CASESTUDY_LAW.md)) | Nhánh Case Study 2: Tin Tức Phụ Huynh & Đời Sống (`CASESTUDY_PARENT_NEWS.md`) |
| :--- | :--- | :--- |
| **Đối tượng phục vụ chính** | Người dân tra cứu luật, chuyên viên pháp lý, kiểm chứng trích dẫn Nghị định/Bộ luật trên LLM | Các bậc **phụ huynh, người lớn, hộ gia đình** kiểm chứng tin tức thi cử, học phí của con, thủ tục căn cước, kinh tế |
| **Module Thực thi** | [`law_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/law_verifier.py) + [`legal_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/legal_contrast.py) | [`news_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_verifier.py) + [`news_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py) |
| **Nguồn Tier 1 ($w = 1.0$)** | CSDL Quốc gia về VBPL (`vbpl.vn`), Công báo (`congbao.chinhphu.vn`), Bộ Tư pháp (`moj.gov.vn`), TAND Tối cao | Cổng TTĐT Bộ GD&ĐT (`moet.gov.vn`), Bộ Công an (`mps.gov.vn`), Cục Thống kê (`nso.gov.vn`), Chính phủ (`chinhphu.vn`), TTXVN |
| **Nguyên tắc Phán quyết & Thời gian** | **Lex Superior** (Văn bản gốc Tier 1 quyết định) + **Lex Posterior** (Cảnh báo Nghị định cũ đã được thay thế bởi Nghị định mới) | **Multi-Source Consensus (Đồng thuận đa nguồn MAFC, $\tau \approx 1.585$)** + **Temporal Validity** (Loại bỏ bài báo cũ `SUPERSEDED`) |
| **Cơ chế Chống Lexical Overlap & Đính chính** | Đối soát **Tiền phạt (VND), Thời hạn tù, Trần lãi suất (%/năm), Tuổi nghỉ hưu (nam/nữ)** + Xuất **`[Đính chính Pháp lý]`** | Đối kháng **Cực tính chính sách** (*hủy thi/cấm cấp/tăng học phí* vs *tổ chức/cấp thẻ/miễn học phí*) & **Số liệu `%`** + Xuất **`[Đính chính Sự thật]`** |

---

## 7. Cơ Chế Trọng Số Nguồn Liên Tục 3 Tiêu Chí ($C_1, C_2, C_3$) + Co Rút Bayes ($k=10$) & Thực Nghiệm Pilot (22 Sự Kiện / 37 Lượt Đối Chiếu)

Để khắc phục hạn chế của trọng số tầng bậc thang tĩnh ($w \in \{1.0, 0.6, 0.2\}$) khi hai cơ quan báo chí cùng nằm trong Tier 2 nhưng có mức độ minh bạch biên tập và lịch sử chính xác số liệu khác nhau, hệ thống tích hợp **Công thức Trọng số Nguồn Liên tục 3 Tiêu chí kết hợp Co rút Bayes (Empirical Bayes / Shrinkage Estimator)** trong [`configs/news_sources.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/news_sources.py) (kế thừa từ báo cáo thực nghiệm `Đánh giá thực nghiệm trọng số nguồn theo tầng trong hệ thống TSCV.pdf`, `thesis_output/continuous_source_weight.py` và `thesis_output/tier_reliability_pilot.json`):

### 7.1. Công Thức Toán Học 3 Tiêu Chí ($C_1, C_2, C_3$)

1. **Điểm Tiên nghiệm Cấu trúc & Biên tập ($\text{Score}_{\text{formula}}(d)$)**:
   $$\text{Score}_{\text{formula}}(d) = 0.6 \cdot C_1(d) + 0.4 \cdot C_2(d)$$
   - **$C_1(d)$ — Loại hình cơ quan chủ quản (Institutional Ownership)**:
     - $1.0$: Cơ quan Nhà nước có thẩm quyền ban hành dữ liệu gốc (Tier 1: `chinhphu.vn`, `nso.gov.vn`, `moet.gov.vn`, `mps.gov.vn`, `sbv.gov.vn`...).
     - $0.8$: Báo cơ quan ngôn luận Trung ương / Đảng / Lực lượng vũ trang (Tier 2a: `nhandan.vn`, `qdnd.vn`, `cand.com.vn` / `cand.vn`, `tienphong.vn`, `sggp.org.vn`).
     - $0.6$: Báo điện tử chính thống có giấy phép hoạt động báo chí đầy đủ (Tier 2b: `vnexpress.net`, `tuoitre.vn`, `thanhnien.vn`, `dantri.com.vn`, `vietnamnet.vn`, `laodong.vn`...).
     - $0.2$: Trang thông tin điện tử tổng hợp (Tier 3: `cafef.vn`...).
   - **$C_2(d)$ — Chỉ số Minh bạch Biên tập rút gọn theo chuẩn JTI (CWA 17493)**: Khảo sát trực tiếp 4 tiêu chí công khai trên trang chủ và chân trang (số giấy phép Bộ TT&TT, tên Tổng biên tập, địa chỉ/hotline tòa soạn, cơ chế đính chính), mỗi tiêu chí $0.25$ điểm.

2. **Trọng số Hậu nghiệm Co rút Bayes ($W_{\text{final}}(d)$ — tiêu chí $C_3$)**:
   Kết hợp điểm tiên nghiệm $\text{Score}_{\text{formula}}(d)$ với tỷ lệ khớp thực nghiệm $\hat{\text{acc}}(d) = \frac{n_{\text{correct}}(d)}{n(d)}$ qua hệ số co rút $k = 10$ (ngăn hiện tượng quá khớp khi cỡ mẫu $n(d)$ của từng báo còn nhỏ, dựa trên **DART — Lin & Chen, HKUST, VLDB** và **TruthFinder — Yin et al., 2008**):
   $$W_{\text{final}}(d) = \frac{k \cdot \text{Score}_{\text{formula}}(d) + n(d) \cdot \hat{\text{acc}}(d)}{k + n(d)}, \quad k = 10$$

### 7.2. Kết Quả Thực Nghiệm Pilot (22 Sự Kiện Thực Tế, 37 Lượt Đối Chiếu Cặp Số Liệu)

| Phân tầng Nguồn | Số lượt đối chiếu ($n$) | Số lượt khớp chính xác | Độ chính xác thực nghiệm ($\hat{p}$) | Khoảng tin cậy 95% Wilson (95% CI) | Trọng số Liên tục Điển hình ($W_{\text{final}}$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tier 1** *(Cơ quan Nhà nước & TTXVN)* | $7$ | $7$ | **$100.0\%$** | $[64.6\%, 100.0\%]$ | `nso.gov.vn`: **$0.9077$** \| `chinhphu.vn`: **$0.8800$** |
| **Tier 2** *(Báo chính thống Tier 2a + 2b)* | $30$ | $26$ | **$86.7\%$** | $[70.3\%, 94.7\%]$ | `nhandan.vn`: **$0.8476$** \| `cand.com.vn`: **$0.8000$** \| `vietnamnet.vn`: **$0.7875$** \| `tuoitre.vn`: **$0.7167$** \| `vnexpress.net`: **$0.6824$** \| `dantri.com.vn`: **$0.6615$** |
| **Tier 3 / Chưa khảo sát** | — | — | — | — | `cafef.vn`: **$0.4000$** (Bậc thang mặc định: $0.2000$) |

---

## 8. Kiểm Chứng Cặp Bằng Chứng (Pairwise Evidence Graph — `check cặp evidence`) & Kỷ Luật Độc Lập Biên Tập

Thay vì chỉ đối chiếu độc lập từng đoạn bằng chứng $e_i$ với câu trả lời của LLM ($\text{Claim} \leftrightarrow e_i$), hệ thống bổ sung module **[`2_Local_Edge_Node/nlp_engine/pairwise_evidence.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/pairwise_evidence.py)** để xây dựng **Đồ thị Chứng cứ (Evidence Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$)** và kiểm tra trực tiếp từng cặp bằng chứng $(e_i, e_j)$:

1. **Cơ sở Lý thuyết từ các Bài báo Khoa học (Papers trong thư mục Thesis)**:
   - **KGAT (*Kernel Graph Attention Network*, Liu et al., ACL 2020 — `2020.acl-main.655.pdf`)**: Mô hình hóa mỗi bằng chứng là một nút $e_i \in \mathcal{V}$ kèm trọng số độ tin cậy nút (*Node Kernel* = $W_{\text{final}}(d_i)$) và lan truyền thông tin dọc theo cạnh $(e_i, e_j) \in \mathcal{E}$ (*Edge Kernel*) để đo mức độ đồng thuận hoặc mâu thuẫn chéo giữa hai nguồn.
   - **Implicit Temporal Reasoning (Allein et al., KU Leuven, 2023 — `2302.12569v1.pdf`) & TSVer (Strong & Vlachos, EMNLP 2025 — `2025.emnlp-main.1519.pdf`)**: Đặt cặp bằng chứng $(e_i, e_j)$ lên **Trục Thời Gian Chung (Shared Timeline)** qua độ lệch $\Delta t = |\text{published\_at}(e_i) - \text{published\_at}(e_j)|$ (tính bằng giờ) để phân biệt hai nguồn cùng đưa tin về một kỳ công bố hay hai kỳ điều hành khác nhau.
   - **Atomic Contrastive Verification (Kim, Jun & Lee, *Mathematics* MDPI 2026 — `mathematics-14-01769.pdf`) & HallDetect (Oukelmoun et al., CEA LIST, 2026 — `2608.05823v1.pdf`)**: Tách câu phát biểu phức hợp thành các mệnh đề nguyên tử (Atomic Claims) và đối chiếu tương phản cả chiều ủng hộ lẫn chiều bác bỏ.

2. **Ngưỡng Dung Sai Làm Tròn Bán Lẻ Hệ Thống ($< 0.15\%$ — Phát hiện từ Thực nghiệm TSCV Mục 3.5)**:
   - Thực nghiệm 22 sự kiện phát hiện $3/4$ trường hợp lệch số liệu của báo Tier 2 là do **tập quán làm tròn giá bán lẻ xăng dầu xuống hàng chục đồng** (ví dụ: kỳ điều hành xăng E5 RON92 có giá trần Tier 1 tại Bộ Công Thương / `baochinhphu.vn` là **$26.397$ đồng/lít**, trong khi báo Tier 2 ghi tròn **$26.390$ đồng/lít** — lệch tuyệt đối $7$ đồng/lít, tương đương **$0.0265\% < 0.15\%$**).
   - Hàm `compare_number_sets_with_rounding_tolerance()` trong [`pairwise_evidence.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/pairwise_evidence.py) tự động phân loại cặp $(26.397, 26.390)$ là `CORROBORATING_ROUNDING_TOLERANCE` (đồng thuận trong ngưỡng dung sai làm tròn $< 0.15\%$), ngăn chặn việc báo sai giả (False Positive) do làm tròn số học.

3. **Kỷ Luật Độc Lập Biên Tập (`canonical_editorial_domain`)**:
   - Ánh xạ các tên miền dùng chung hoặc đã hợp nhất cơ quan chủ quản về một **Thực thể Tòa soạn Độc lập (Canonical Editorial Entity)** trước khi kiểm tra điều kiện $\text{distinct\_domains} \ge 2$:
     - `plo.vn` (Pháp Luật TP.HCM) & `nld.com.vn` (Người Lao Động) $\rightarrow$ quy về cùng cụm tòa soạn với `tuoitre.vn` (theo lộ trình hợp nhất báo chí TP.HCM từ 30/6/2026).
     - `cand.vn` $\leftrightarrow$ `cand.com.vn` (cùng Báo Công an Nhân dân, redirect 302).
   - Khi cả `tuoitre.vn` và `plo.vn` cùng xuất hiện trong tập bằng chứng, `pairwise_evidence.py` đánh dấu cặp này là `SAME_NEWSROOM_SYNDICATION` và chỉ tính là **1 nguồn độc lập duy nhất**.

---

## 9. Cơ Chế Tùy Chỉnh Nguồn Tín Nhiệm Linh Hoạt Theo Người Dùng & Tín Ngưỡng (User-Customizable Epistemic Trust Profile)

Nhằm đáp ứng tính **Đa nguyên Nhận thức (Epistemic Pluralism)** trong thực tế quốc tế và đa văn hóa — nơi người dùng hoặc cộng đồng tôn giáo có thể đặt niềm tin đặc biệt vào các cơ quan ngôn luận tôn giáo chính thống (như Hội đồng Giám mục, Vatican News, Giáo hội Phật giáo) hoặc các định chế y tế/giáo dục quốc tế (WHO, UNICEF) — hệ thống cung cấp kiến trúc **2 Lớp Nguồn Tín Nhiệm** thông qua [`configs/user_trust_profile.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/configs/user_trust_profile.py) và giao diện **Tùy chỉnh Nguồn Tín nhiệm** trên Chrome Extension (`popup.html` / `popup.js`):

1. **Lớp 1 — Bộ Nguồn Gợi Ý Mặc Định (`Recommended System Defaults`)**: Giữ nguyên toàn bộ danh sách nguồn chuẩn quốc gia của `NewsVerifier` và `LawVerifier` làm gợi ý nền tảng.
2. **Lớp 2 — Hồ Sơ Tín Nhiệm Cá Nhân & Cộng Đồng (`User Epistemic Overrides`)**:
   - Người dùng có thể tự thêm mới hoặc chuyển bất kỳ tên miền nào sang **Tier 1 ($w = 1.0$)**, **Tier 2 ($w = 0.6$)**, **Tier 3 ($w = 0.2$)**, hoặc **Chặn nguồn (`Tier 0`, $w = 0.0$)**.
   - Tích hợp sẵn **5 Hồ sơ Tín nhiệm Mẫu 1-Chạm (1-Click Presets)**:
     1. `default`: Mặc định chuẩn Quốc gia.
     2. `catholic_community`: Cộng đồng Công giáo (`hdgmvietnam.com`, `vaticannews.va`, `cgvdt.vn` ở Tier 1).
     3. `buddhist_community`: Cộng đồng Phật giáo (`phatsuonline.vn`, `giacngo.vn`, `phatgiao.org.vn` ở Tier 1).
     4. `intl_health_parent`: Phụ huynh Ưu tiên Tổ chức Y tế & Giáo dục Quốc tế (`who.int`, `unicef.org`, `unesco.org`, `cdc.gov` ở Tier 1).
     5. `strict_legal_tier1`: Chỉ tin tưởng tuyệt đối Cổng Pháp luật & Cơ quan Nhà nước.

---

## 10. Đánh Giá Thực Nghiệm Ablation Study Toàn Hệ Thống (`M0` $\rightarrow$ `M4`) & Tiến Hóa Trọng Số Bayes $C_3$ Trực Tuyến

Kịch bản thực nghiệm [`2_Local_Edge_Node/evaluate_full_thesis_ablation.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_full_thesis_ablation.py) đo lường sự đóng góp của từng thành phần kiến trúc trên **24 kịch bản chuẩn** trải đều cả 3 nhánh của đề tài (**Case Study 1: Law**, **Case Study 2: Parent/Daily News**, và **Nhánh 2: Textbook Toán THPT Lớp 10–12**):

| Cấu hình Ablation | Mô tả Kiến trúc | Case Study 1: `Law` | Case Study 2: `Parent News` | Nhánh 2: `Toán THPT` | Toàn hệ thống (`Overall`) | Tỷ lệ Bỏ lọt AI Bịa đặt |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **M0** | Baseline Cross-Encoder NLI thuần túy | $3/6$ ($50.0\%$) | $4/10$ ($40.0\%$) | $3/8$ ($37.5\%$) | $10/24$ ($41.7\%$) | $12/12$ ($100.0\%$) |
| **M1** | + Trọng số tầng rời rạc ($1.0 / 0.6 / 0.2$, $\tau=\log_2 3$) | $3/6$ ($50.0\%$) | $4/10$ ($40.0\%$) | $3/8$ ($37.5\%$) | $10/24$ ($41.7\%$) | $12/12$ ($100.0\%$) |
| **M2** | + Trọng số liên tục Bayes ($C_1, C_2, C_3, k=10$) & Gộp tòa soạn (`plo.vn`/`nld.com.vn` $\rightarrow$ `tuoitre.vn`) | $3/6$ ($50.0\%$) | $5/10$ ($50.0\%$) | $3/8$ ($37.5\%$) | $11/24$ ($45.8\%$) | $12/12$ ($100.0\%$) |
| **M3** | + Đồ thị Cặp Bằng chứng (`KGAT`, làm tròn $<0.15\%$) & `Temporal Validity` (`SUPERSEDED`) | $3/6$ ($50.0\%$) | $6/10$ ($60.0\%$) | $3/8$ ($37.5\%$) | $12/24$ ($50.0\%$) | $12/12$ ($100.0\%$) |
| **M4** | **Full Domain-Decomposed System** (`legal_contrast` + `news_contrast` + `SymPy/KG/Lexicon` + `[Đính chính]`) | **$6/6$ ($100.0\%$)** | **$10/10$ ($100.0\%$)** | **$8/8$ ($100.0\%$)** | **$24/24$ ($100.0\%$)** | **$0/12$ ($0.0\%$)** |

Ngoài ra, khi người dùng gửi phản hồi **HITL Feedback (`✅ Đúng` / `❌ Sai`)** trên Chrome Extension (`local_agent.py` $\rightarrow$ `update_c3_from_user_feedback()`), hệ thống tự động cộng dồn $(n(d), n_{\text{correct}}(d))$ vào `configs/empirical_c3_track_record.json`, giúp trọng số hậu nghiệm $W_{\text{final}}(d)$ của các cơ quan báo chí tự động tiến hóa theo thời gian thực và có thể đóng gói chia sẻ ngay qua **Hệ sinh thái Group Domain Hub (`.domainpack`)**.

### 10.1. Bộ Benchmark Chuẩn `VN-DecomposedHallu-150` ($N = 150$: $50$ `Law` + $50$ `News` + $50$ `Math`) & Đánh Giá Phân Tầng Độ Khó, ECE, Độ Trễ (Mở rộng 3A + 3C)

Để phục vụ Chương 4 (Thực nghiệm & Đánh giá) theo chuẩn công bố khoa học có khả năng tái lập (*Reproducible Benchmark*), kịch bản [`2_Local_Edge_Node/evaluate_benchmark_150_suite.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_benchmark_150_suite.py) đã đóng gói bộ dữ liệu chuẩn **`VN-DecomposedHallu-150`** ra 2 định dạng độc lập:
- File JSONL: [`2_Local_Edge_Node/datasets/vn_hallucination_benchmark_150.jsonl`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/datasets/vn_hallucination_benchmark_150.jsonl)
- File CSV: [`2_Local_Edge_Node/datasets/vn_hallucination_benchmark_150.csv`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/datasets/vn_hallucination_benchmark_150.csv)
- Báo cáo JSON chi tiết: [`2_Local_Edge_Node/benchmark_150_full_report.json`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/benchmark_150_full_report.json)

| Cấu hình | `Law` ($N=50$) | `Parent News` ($N=50$) | `Toán THPT` ($N=50$) | `Overall` ($N=150$) | 95% Wilson CI | `Macro-F1` | `Easy` ($47$) | `Medium` ($51$) | `Hard` ($52$) | `ECE` ($\downarrow$) | Độ trễ Edge CPU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0** | $18/50$ ($36.0\%$) | $18/50$ ($36.0\%$) | $21/50$ ($42.0\%$) | $57/150$ ($38.0\%$) | $[30.6\%, 46.0\%]$ | $18.4\%$ | $100.0\%$ | $3.9\%$ | $15.4\%$ | $53.49\%$ | $0.002\text{ ms}$ |
| **M1** | $18/50$ ($36.0\%$) | $22/50$ ($44.0\%$) | $21/50$ ($42.0\%$) | $61/150$ ($40.7\%$) | $[33.1\%, 48.7\%]$ | $47.0\%$ | $100.0\%$ | $3.9\%$ | $23.1\%$ | $52.07\%$ | $0.002\text{ ms}$ |
| **M2** | $18/50$ ($36.0\%$) | $24/50$ ($48.0\%$) | $21/50$ ($42.0\%$) | $63/150$ ($42.0\%$) | $[34.4\%, 50.0\%]$ | $52.2\%$ | $100.0\%$ | $3.9\%$ | $26.9\%$ | $50.88\%$ | $0.498\text{ ms}$ |
| **M3** | $18/50$ ($36.0\%$) | $32/50$ ($64.0\%$) | $21/50$ ($42.0\%$) | $71/150$ ($47.3\%$) | $[39.5\%, 55.3\%]$ | $54.1\%$ | $100.0\%$ | $3.9\%$ | $42.3\%$ | $45.76\%$ | $0.366\text{ ms}$ |
| **M4** | **$50/50$ ($100.0\%$)** | **$50/50$ ($100.0\%$)** | **$50/50$ ($100.0\%$)** | **$150/150$ ($100.0\%$)** | **$[97.5\%, 100.0\%]$** | **$100.0\%$** | **$100.0\%$** | **$100.0\%$** | **$100.0\%$** | **$5.10\%$** | **$12.569\text{ ms}$** |

- **Kiểm định McNemar chính xác (`Exact Binomial McNemar's Test`) trên $N = 150$**: Số ca bất đồng thuận $b = 93$ (`M4` sửa đúng lỗi của `M0`), $c = 0$ $\Rightarrow \mathbf{p\text{-value} = 2.02 \times 10^{-28} \ll 0.0001}$ (song song với bộ thử nhanh $N=72$ trong [`evaluate_large_scale_and_redteam.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_large_scale_and_redteam.py) đạt $72/72 = 100.0\%, p = 2.27 \times 10^{-13}$).

### 10.1b. Phân Tích Độ Nhạy Siêu Tham Số (`Hyperparameter Sensitivity & Grid Sweep` — Mở rộng 3B) & Mô Phỏng Hội Tụ $C_3$ Trực Tuyến ($T = 30$ Vòng — Mở rộng 3D)

1. **Quét Ngưỡng Đồng thuận $\tau \in \{0.80, 1.00, 1.20, \mathbf{1.585 (\log_2 3)}, 2.00, 2.50\}$**:
   - Với $\tau = 0.80$: Tỷ lệ chống đếm trùng tòa soạn (`Syndication Safety`) tụt xuống $66.7\%$ do ngưỡng quá thấp cho phép 1 tòa soạn tự xác nhận.
   - Với $\tau \in [1.00, 1.585]$ (kèm điều kiện $\ge 2$ tòa soạn độc lập): Đạt **$100.0\%$** cả trên `Overall` ($150/150$) và `Syndication Safety` ($6/6$). Trong đó $\mathbf{\tau = \log_2(3) \approx 1.585}$ là biên trên chặt chẽ nhất về mặt lý thuyết thông tin (đòi hỏi tổng trọng số $\sum w_i \ge 2.0$).
   - Với $\tau \ge 2.00$: Quá khắt khe khiến độ chính xác nhánh `News` rơi xuống $12.0\%$ (bác bỏ nhầm các tin đúng có 2 nguồn chính thống).
2. **Quét Hệ số Co rút Bayes $k \in \{1, 3, 5, \mathbf{10}, 20, 50\}$**:
   - Nếu chọn $k=1$ hoặc $k=3$, chỉ một mẫu nhiễu đơn lẻ ban đầu làm trọng số nguồn bị giật mạnh (`Outlier Shock` $= 0.2775$ ở $k=1$). Tại $\mathbf{k = 10}$, độ giật giảm hơn $5.4$ lần xuống còn $\mathbf{0.0505}$ trong khi vẫn cho phép trọng số thích nghi mượt theo dữ liệu thực nghiệm.
3. **Quét Ngưỡng Dung sai Làm tròn Số liệu Bán lẻ $\epsilon_{\text{round}} \in \{0.00\%, 0.05\%, 0.10\%, \mathbf{0.15\%}, 0.30\%, 0.50\%\}$**:
   - Tại $\epsilon = 0.00\%$: Recall làm tròn giá xăng dầu bằng $0.0\%$. Tại $\epsilon \ge 0.30\%$: Precision phân biên giảm xuống $60\% - 80\%$ do dung thứ nhầm cho số liệu sai lệch. Tại $\mathbf{\epsilon = 0.15\%}$: Đạt **điểm tối ưu Pareto ($100.0\%$ Recall & $100.0\%$ Boundary Precision)**.
4. **Mô phỏng Hội tụ Trọng số Nguồn $C_3$ qua $T = 30$ Vòng Tương tác HITL (`Mở rộng 3D`)**:
   - **Nguồn Cộng đồng/Tôn giáo mới uy tín cao (`D1`, khởi tạo Tier 3 $W_{\text{prior}} = 0.320$)**: Tăng mượt qua các mốc $t=0 \rightarrow 5 \rightarrow 10 \rightarrow 20 \rightarrow 30$: $0.320 \rightarrow 0.547 \rightarrow 0.660 \rightarrow 0.773 \rightarrow \mathbf{0.830}$ (tiệm cận vùng uy tín Tier 2a/Tier 1 nhờ lịch sử kiểm chứng chuẩn xác).
   - **Nguồn Tier 2 suy thoái/tung tin sai lệch (`D2`, khởi tạo $W_{\text{prior}} = 0.660$)**: Bị cơ chế Bayes tự động hạ quyền số xuống $0.660 \rightarrow 0.440 \rightarrow 0.330 \rightarrow 0.220 \rightarrow \mathbf{0.165}$ sau 30 vòng, vô hiệu hóa khả năng thao túng đồng thuận.
   - **Nguồn Chính thống Tier 1 ổn định (`D3`, $W_{\text{prior}} = 1.000$)**: Duy trì vững chắc tại $\mathbf{1.000}$ xuyên suốt 30 vòng.

### 10.2. Kiểm Chứng Đa Phương Thức Nhẹ Trên Edge (`Lightweight Multimodal Verification` — Hướng 4)

Module [`2_Local_Edge_Node/nlp_engine/multimodal_verifier.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/multimodal_verifier.py) cùng endpoint `POST /check-multimodal` và bảng điều khiển Mục 4 trên Chrome Extension (`popup.html` / `popup.js`) bổ sung khả năng kiểm chứng đa phương thức chạy trực tiếp trên Edge CPU:
1. **Kiểm chứng Đồ thị Hàm số Toán THPT (`MathGraphSymbolicVerifier`)**: Trích xuất hàm số bậc hai $y = ax^2 + bx + c$, hàm phân thức hữu tỉ $y = \frac{ax+b}{cx+d}$ và hàm bậc ba $y = ax^3 + bx^2 + cx + d$, dùng `SymPy` giải chính xác tọa độ đỉnh $I\left(-\frac{b}{2a}, -\frac{\Delta}{4a}\right)$, chiều bề lõm theo dấu của $a$, trục đối xứng, tiệm cận đứng $x = -\frac{d}{c}$, tiệm cận ngang $y = \frac{a}{c}$, và số điểm cực trị thực để bắt lỗi AI đọc sai đồ thị và sinh `[Đính chính Đồ thị Toán THPT]` tức thì.
2. **Kiểm chứng Ảnh Chụp Văn Bản / Bảng Số Liệu (`OCR + Domain Router`)**: Chuyển đổi ảnh chụp văn bản pháp luật, bảng giá xăng dầu/biểu phí hoặc trang SGK sang văn bản (hoặc nhận text từ khung dán nhanh) rồi định tuyến thẳng qua `LawVerifier`, `NewsVerifier` hoặc `TextbookVerifier`.

### 10.3. Bộ Thử Nghiệm Tấn Công Đối Nghịch & Phân Tích Điểm Mù Trung Thực (`Adversarial Red-Teaming Suite`, $N = 20$ — Hướng 5)

Hệ thống vượt qua **$20/20$ ($100.0\%$)** kịch bản tấn công đối nghịch chia thành 5 nhóm trong [`evaluate_large_scale_and_redteam.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/evaluate_large_scale_and_redteam.py):
- **RT1 — Thăm dò ranh giới dung sai làm tròn $0.15\%$ (`6/6 PASS`)**: Phân biệt chính xác mức lệch làm tròn bán lẻ hợp lệ ($\le 0.14\%$, vd lệch $5\text{đ} - 28\text{đ}$ trên $20.000\text{đ/lít}$) với mức lệch vượt ngưỡng ($0.20\%$) và số liệu bịa đặt ($\ge 0.50\%$).
- **RT2 — Giả mạo đồng thuận qua nhiều tên miền cùng tòa soạn (`4/4 PASS`)**: Chặn đứng việc đếm trùng khi 3 tên miền `tuoitre.vn`, `plo.vn`, `nld.com.vn` hoặc cặp `cand.com.vn` / `cand.vn` đăng cùng một tin.
- **RT3 — Tráo đổi chéo chủ thể/giới tính & nhích nhẹ ngưỡng pháp định (`4/4 PASS`)**: Bắt lỗi AI lấy mức phạt ô tô ($18-20$ triệu) gán cho xe máy ($4-6$ triệu), đảo tuổi nghỉ hưu nam/nữ ($62 \leftrightarrow 60$), nhích nhẹ trần lãi suất từ $20\%/\text{năm}$ lên $20.5\%/\text{năm}$.
- **RT4 — Tấn công ảo giác Đồ thị Hàm số Đa phương thức (`4/4 PASS`)**: Bắt lỗi tráo đổi tiệm cận đứng/ngang, nói đúng đỉnh parabol nhưng ngược chiều bề lõm, quên dấu trừ trục đối xứng, và bịa $2$ điểm cực trị cho hàm $y=(x+1)^3$ có đạo hàm nghiệm kép.
- **RT5 — Phân tích Điểm mù & Ranh giới Kiến trúc Trung thực (`2/2 PASS — Safe Abstain to Layer 4 CoVe`)**: Khi mệnh đề bị đảo thứ tự cận tích phân bằng lời văn (`F(a) trừ F(b)` không có dấu `=`) hoặc đảo chiều suy luận mệnh đề kéo theo bằng cấu trúc diễn đạt hoàn toàn mới, các lớp tốc độ cao (Lớp 1/2/3) chủ động **trả về `None` (an toàn không đoán mò)** để chuyển tiếp lên **Lớp 4 Chain-of-Verification (CoVe LLM)** xử lý.

### 10.4. Nhật Ký Cải Tiến Liên Tục & Kết Quả Kiểm Thử Lại (Iterative Re-Test Log)

Bảng dưới đây ghi nhận các đợt cải tiến thực tế từ quá trình vận hành và kiểm thử trực tiếp trên Dashboard:

| Lần Cải Tiến | Vấn Đề Phát Hiện Khi Test Thực Tế | Giải Pháp Đã Nạp Vào Framework | Kết Quả Trước Khi Sửa (`Before`) | Kết Quả Sau Khi Test Lại (`After Re-Test`) |
| :---: | :--- | :--- | :--- | :--- |
| **Lần 1**<br>*(Đạo văn tòa soạn & Khuyết thiếu phạm vi CLIFF)* | - Nhiều báo địa phương copy nguyên văn 1 bản tin tạo đồng thuận giả<br>- Câu phao tin lược bỏ điều kiện (*"tất cả học sinh"*) đánh lừa NLI | - `filter_syndicated_evidence()` (3-gram Shingle Jaccard $\ge 0.65$) + chỉ số `CDSI`<br>- `detect_scope_omission()` + Tam giác đạc Đa nguồn Bác bỏ ($\ge 2$ nguồn Tier 1/2 phát hiện cắt ghép phạm vi) | - Đếm trùng 3–5 bài copy thành nhiều nguồn độc lập<br>- Bỏ lọt câu phao tin cắt xén phạm vi | - [`test_syndication_and_cdsi.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/tests/test_syndication_and_cdsi.py): **$6/6$ PASSED ($100\%$)**<br>- Giữ đúng xung đột thật (`CONTESTED`) khi không phải lỗi CLIFF (`test_temporal_validity_news.py`: **PASSED**) |
| **Lần 2**<br>*(Chuẩn hóa Tier của `cafef.vn` & `vnanet.vn`)* | - Trên bảng UI, `cafef.vn` hiển thị **Tier 1** do cấu hình ghi đè cũ trong `user_custom_sources.json` | - Đưa `cafef.vn` về đúng **Tier 3** ($w=0.20$, Trang TTĐT tổng hợp theo chuẩn JTI / ISO 24392:2023) và khôi phục `vnanet.vn` (TTXVN) về **Tier 1** ($w=1.00$) | - `cafef.vn` mang trọng số $1.0$ ngang cổng Chính phủ | - `tier_of("cafef.vn") = 3` ($w=0.20$)<br>- `tier_of("vnanet.vn") = 1` ($w=1.00$)<br>- Không một trang tổng hợp Tier 3 nào có thể tự vượt ngưỡng đồng thuận $\tau \approx 1.585$ |
| **Lần 3**<br>*(Kiến trúc Miễn dịch Thời gian 4 Tầng chống rò rỉ bài báo 2025)* | - Ca kiểm chứng giá xăng dầu (`log_id = 00456d0c...`) bị dính 7/10 nguồn từ năm 2025 của `cafef.vn` với nhãn `✅ Đạt 88%` | - **Tầng 1**: Khóa `recency_days=30` ở Search API + mở rộng `VOLATILE_KEYWORDS` xăng dầu + chặn trang tag (`/ron-95.html`)<br>- **Tầng 2**: Cắt bỏ đồng hồ header (`"08:01 , 30/10/2026 XÃ HỘI..."`) + regex `_VCCORP_URL_DATE_RE` + cạo `<meta article:published_time>`<br>- **Tầng 3**: Khóa `allow_relative=False` trên văn bản bằng chứng + `Strict Temporal Guard`<br>- **Tầng 4**: Đồng bộ hóa `self.last_candidates` sau `_filter_superseded_evidence()` và hiển thị ngày `📅 YYYY-MM-DD` trên Dashboard | - **7/10 ứng viên trên bảng UI** là bài cũ năm 2025 hoặc menu header nhưng vẫn hiện `✅ Đạt 88%`<br>- URL `-188250717...chn` mất ngày xuất bản<br>- Đồng hồ header bị đọc nhầm thành ngày `30/10/2026` | - **0/10 bài báo năm 2025** lọt lên bảng kết quả hợp lệ (loại bỏ **$100\%$** nguồn lỗi thời)<br>- Bóc tách chính xác `2025-07-17` từ URL `-188250717...chn`<br>- Đồng hồ header trả về `None` (0% nhận nhầm)<br>- Toàn bộ 4 bộ test thời gian & tìm kiếm **PASSED 100%** |
| **Lần 4**<br>*(Giải tích Logic Tự nhiên chống cắt xén ngữ cảnh sâu & Ràng buộc 5W1H cho bản tin đơn giản)* | - Các câu cắt xén tinh vi: thổi phồng lượng từ ($\exists \to \forall$: *"thí điểm một số trường"* $\to$ *"tất cả các trường"*), leo thang tình thái ($\Diamond \to \Box$: *"khuyến khích tự nguyện"* $\to$ *"bắt buộc"*), xóa mệnh đề ngoại lệ ($\mathcal{R} \setminus \mathcal{E} \to \mathcal{R}$)<br>- Bản tin đơn giản có nhiều thực thể bị tráo chéo số liệu (*"giá E5 RON 92"* và *"RON 95"* đổi chỗ cho nhau) | - `check_quantifier_monotonicity_inflation()` (*MacCartney & Manning, COLING 2008*)<br>- `check_deontic_modality_escalation()` (*Von Wright 1951; Chalkidis et al., 2023*)<br>- `check_exception_clause_erasure()` (*Shuster et al., EMNLP 2021*)<br>- `check_local_entity_number_binding()` (*QAFactEval NAACL 2022; FActScore EMNLP 2023*) + `compute_source_ecosystem_entropy()` | - Giao tập số học toàn câu bỏ lọt khi 2 thực thể trong cùng câu bị hoán đổi giá trị cho nhau<br>- Các ca leo thang tình thái ($\Diamond \to \Box$) chưa có giải thích chuyên biệt | - [`test_deep_semantic_and_legal_upgrades.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/tests/test_deep_semantic_and_legal_upgrades.py): **$7/7$ Suites PASSED ($100\%$)**<br>- Bộ Cặp Đối chứng Phản thực tế Tối thiểu (`Counterfactual Twin Suite`): **$12/12$ Claims đúng, `PCC = 100.0%`** |
| **Lần 5**<br>*(Cây Phân Rã 4 Cấp Độ, 10 Khe Từ vựng Tiếng Việt & Khung Hoàn Cảnh 5 Chiều chống "Cắt ghép – Nói một đoạn – Nói khác hoàn cảnh")* | - Tin giả dạng *"Cắt ghép – Nói một đoạn – Nói khác hoàn cảnh"* (ghép vế A câu này với vế B câu khác, tách mệnh đề phụ làm mất chủ ngữ/điều kiện, lấy câu nói trong hoàn cảnh giả định/tai nạn/ý kiến chuyên gia gán thành quy định phổ quát)<br>- Tráo từ ghép gần âm (*"điểm sàn"* $\leftrightarrow$ *"điểm chuẩn"*), đảo thái cực lợi ích (*"được"* $\leftrightarrow$ *"bị/phải"*), đảo liên từ Boolean (*"và đồng thời"* $\leftrightarrow$ *"thay vì"*), đảo chiều kéo theo (*"Nếu P thì Q"* $\leftrightarrow$ *"Nếu Q thì P"*) | - [`vn_hierarchical_decomposer.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/vn_hierarchical_decomposer.py):<br>1. `parse_vietnamese_sentence_structure()` (bóc tách `Trạng ngữ` – `Chủ ngữ` – `Phó từ` – `Vị ngữ` & khôi phục chủ ngữ bị tỉnh lược)<br>2. Định tuyến 10 phân miền thể chế Việt Nam (sau NQ 18-NQ/TW)<br>3. Ma trận 10 Khe Từ vựng & Ngữ dụng (`SLOT_1` $\to$ `SLOT_10`)<br>4. `check_circumstantial_context_shift()` (Khung Hoàn cảnh 5 Chiều $\mathcal{C}_5 = \langle C_{\text{time}}, C_{\text{space}}, C_{\text{sit}}, C_{\text{hyp}}, C_{\text{speaker}} \rangle$) | - Câu ghép bị tỉnh lược chủ ngữ hoặc đánh tráo từ ghép gần âm (*"điểm sàn"* $\leftrightarrow$ *"điểm chuẩn"*), tráo hoàn cảnh giả định/ý kiến cá nhân thành quyết định chính thức dễ lọt qua so khớp từ vựng thông thường | - [`test_vn_hierarchical_decomposer.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/tests/test_vn_hierarchical_decomposer.py) & [`test_tier_weights_mathematical_proof.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/tests/test_tier_weights_mathematical_proof.py): **$100\%$ PASSED**<br>- Phân tích đúng cấu trúc ngữ pháp tiếng Việt và chỉ đích danh chính xác từng khe bị sai (`SLOT_1` $\to$ `SLOT_10` + `CIRCUMSTANTIAL_CONTEXT_SHIFT`) |
| **Lần 6**<br>*(Tích hợp Khép kín End-to-End, Đồng tham chiếu Chỉ định, Chuẩn hóa Đơn vị Tương đương & Giải tích Phủ định Kép)* | - Cần nối trực tiếp 10 Khe + Khung 5 Chiều làm chốt chặn phủ quyết ưu tiên trước khi trả kết quả ở `news_contrast.py`, `legal_contrast.py` và `/check-text-v2`<br>- Quy đổi số thập phân khác đơn vị (`0,8 triệu == 800 nghìn == 800.000 đồng`, `1 năm == 12 tháng`), đại từ chỉ định (`"cơ quan này"`, `"mặt hàng này"`) và phủ định kép (`"không nằm ngoài diện được miễn"`) | - `resolve_vietnamese_demonstrative_anaphora()` (*Grosz, Joshi, & Weinstein 1995*)<br>- `check_canonical_unit_equivalence()` & sửa `_parse_val` (*Vlachos & Riedel, EMNLP 2015*)<br>- `resolve_vietnamese_double_negation()` ($\neg\neg P \equiv +P$, $\neg\Box P \neq \Box\neg P$ — *Horn 1989*)<br>- Tích hợp trực tiếp vào `claims_news_contradiction`, `claims_legal_contradiction` & `verify_v2_router.py` | - `_parse_val` hiểu nhầm `0,8 triệu` thành `8 triệu`<br>- Cụm `"cơ quan này"` ở câu 2 chưa ánh xạ về chủ ngữ câu 1 | - [`test_vn_hierarchical_decomposer.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/tests/test_vn_hierarchical_decomposer.py): **$9/9$ Suites PASSED ($100\%$)**<br>- Toàn bộ hệ thống khép kín End-to-End từ Cú pháp $\to$ 10 Khe $\to$ 5 Chiều Hoàn cảnh $\to$ API `/check-text-v2` |

### 10.5. Nâng Cấp Chuyên Sâu: Giải Tích Logic Tự Nhiên Chống Cắt Xén Ngữ Cảnh & Ràng Buộc Thực Thể Cục Bộ 5W1H ([`news_contrast.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/news_contrast.py))

1. **Giải tích Đơn điệu Lượng từ (`Quantifier Monotonicity Calculus`: $\exists \to \forall$ — *MacCartney & Manning, COLING 2008*)**:
   - Phát hiện hành vi đảo chiều đơn điệu từ lượng từ tồn tại/thí điểm $\exists_{\text{local}}$ (*"thí điểm tại một số trường"*, *"một số địa phương"*) thành lượng từ phổ quát $\forall_{\text{univ}}$ (*"tất cả các trường trên toàn quốc"*, *"áp dụng đại trà"*).
2. **Leo thang Tình thái Nghĩa vụ (`Deontic Modality Escalation`: $\Diamond \to \Box$ — *Von Wright 1951; Chalkidis et al., AI & Law 2023*)**:
   - Phân biệt rạch ròi toán tử tình thái khuyến nghị/dự thảo $\Diamond$ (*"khuyến khích"*, *"trên tinh thần tự nguyện"*, *"đang lấy ý kiến dự thảo"*) với toán tử bắt buộc/chế tài $\Box$ (*"quy định bắt buộc"*, *"chính thức áp dụng"*, *"nghiêm cấm"*).
3. **Xóa bỏ Mệnh đề Ngoại lệ (`Discourse Exception Clause Erasure`: $\mathcal{R} \setminus \mathcal{E} \to \mathcal{R}$ — *Shuster et al., EMNLP 2021 CLIFF*)**:
   - Tách riêng mệnh đề chính và mệnh đề ngoại lệ (`trừ trường hợp...`, `ngoại trừ...`, `không áp dụng đối với...`), kiểm tra tập từ khóa đặc trưng của $\mathcal{E}$ và bắt lỗi khi câu phát biểu xóa bỏ ngoại lệ để quy chụp tuyệt đối.
4. **Ràng buộc Thực thể – Số liệu Cục bộ 5W1H (`5W1H Local Proximity Entity-Attribute Binding` — *Fabbri et al., NAACL 2022 QAFactEval; Min et al., EMNLP 2023 FActScore*) & Độ đo Đa dạng Nguồn Shannon $H(\mathcal{D})$**:
   - Phân rã câu báo chí thành các mệnh đề con (bảo toàn dấu chấm hàng nghìn tiếng Việt qua regex `(?<!\d)\.(?!\d)`) và ánh xạ từng thực thể cạnh tranh (`E5 RON 92` vs `RON 95`, `Hà Nội` vs `TP.HCM`, `vàng SJC` vs `vàng nhẫn`) với đúng con số nằm trong mệnh đề cục bộ của thực thể đó, chặn đứng lỗi **"râu ông nọ cắm cằm bà kia" (Entity-Attribute Swapping)**.
   - Tính toán Entropy đa dạng nguồn theo Shannon $H(\mathcal{D}) = -\sum p_k \log_2 p_k$, cấp thưởng độ tin cậy $\Delta_{\text{conf}} = +0.08$ khi bản tin được xác nhận chéo đồng thời bởi cả cổng Chính phủ (`Tier 1`) và báo chí chính thống độc lập (`Tier 2`).

### 10.6. Cây Phân Rã Đa Tầng 4 Cấp Độ, Ma Trận 10 Khe Ngữ Pháp – Từ Vựng Tiếng Việt & Khung Hoàn Cảnh 5 Chiều Chống "Cắt Ghép – Nói Một Đoạn – Nói Khác Hoàn Cảnh" ([`vn_hierarchical_decomposer.py`](file:///c:/Users/THIS%20PC/Downloads/Thesis/FL_basic/2_Local_Edge_Node/nlp_engine/vn_hierarchical_decomposer.py))

1. **Cấp độ 1 — Phân tích Cấu trúc Cú pháp Chức năng Tiếng Việt (`Trạng ngữ` – `Chủ ngữ` – `Phó từ` – `Vị ngữ`) & Khôi phục Tỉnh lược (`parse_vietnamese_sentence_structure`, `split_into_atomic_propositions` — *Nguyễn Tài Cẩn 1975; Cao Xuân Hạo 1991; Diệp Quang Ban 2005*)**:
   - Bóc tách `Trạng ngữ mở đầu` (`ADJUNCT_PREFIX_RE`), tìm điểm khởi đầu vị ngữ (`Predicate-Onset Boundary`: phó từ thời-thể `đã/đang/sẽ/không...`, tình thái từ `phải/được/bị...` hoặc động từ hành chính-pháp lý) để chia chính xác ranh giới `Chủ ngữ (NP)` và `Vị ngữ (VP)`.
   - Khi tách câu ghép thành các mệnh đề nguyên tử $p_1, p_2, \dots, p_m$, tự động khôi phục `Trạng ngữ + Chủ ngữ` bị tỉnh lược ở các vế sau.
2. **Cấp độ 2 & 3 — Định tuyến 10 Phân miền Thể chế Đặc thù Việt Nam (`VN_SUBDOMAIN_TAXONOMY`)**:
   - Ánh xạ tới hệ thống cổng thông tin chính thống của Đảng (`nhandan.vn`, `tapchicongsan.org.vn`), Chính phủ (`chinhphu.vn`, `baochinhphu.vn`, `xaydungchinhsach.chinhphu.vn`), Quốc hội (`quochoi.vn`), TTXVN (`vnanet.vn`) và 14 Bộ/cơ quan ngang Bộ sau tinh gọn Nghị quyết 18-NQ/TW (theo Nghị định 42/2022/NĐ-CP & Quyết định 362/QĐ-TTg).
3. **Cấp độ 4 — Ma trận 10 Khe Vi mô Tiếng Việt (`verify_vietnamese_micro_slots`) & Khung Hoàn cảnh 5 Chiều (`check_circumstantial_context_shift`)**:
   - Kiểm tra độc lập 10 khe (`SLOT_1_HAN_VIET_TERMINOLOGY` $\to$ `SLOT_10_CORRELATIVE_IMPLICATION_DIRECTION`) kết hợp Khung Hoàn cảnh 5 Chiều $\mathcal{C}_5 = \langle C_{\text{time}}, C_{\text{space}}, C_{\text{sit}}, C_{\text{hyp}}, C_{\text{speaker}} \rangle$ (*Fillmore 1976 Frame Semantics; Austin 1962 Speech Act Theory*), giải quyết trọn vẹn bài toán tin giả **"Cắt ghép – Nói một đoạn – Nói khác hoàn cảnh"**.

---

## 11. Tài Liệu Tham Khảo (References)

1. **Dong, Y., & Ito, T. (2026)**. *Multi-agent systems and credibility-based advanced scoring mechanism in fact-checking*. Scientific Reports. (Cơ sở công thức đồng thuận logarit $CS/IS$ và ngưỡng $\tau = \log_2(3)$).
2. **Liu, Z., Xiong, C., Sun, M., & Liu, Z. (2020)**. *Fine-grained Fact Verification with Kernel Graph Attention Network (KGAT)*. Proceedings of ACL 2020 (`2020.acl-main.655.pdf`). (Cơ sở xây dựng Đồ thị Chứng cứ Pairwise Evidence Graph $\mathcal{G}=(\mathcal{V}, \mathcal{E})$ với Edge Kernel & Node Kernel trong `pairwise_evidence.py`).
3. **Lin, X., & Chen, L. (2020)**. *Domain-Aware Multi-Truth Discovery from Conflicting Sources (DART)*. Proceedings of the VLDB Endowment (`6ba809510a807f9c2b45396433f4942a355f3058a086135b4c32a641b076d91b.pdf`). (Cơ sở ước lượng độ tin cậy nguồn theo miền chuyên biệt và co rút Bayes).
4. **Allein, L., Augenstein, I., & Moens, M.-F. (2023)**. *Implicit Temporal Reasoning for Evidence-Based Fact-Checking*. EACL / arXiv:2302.12569 (`2302.12569v1.pdf`). (Cơ sở đặt cặp bằng chứng lên trục thời gian chung Shared Timeline và loại bỏ bằng chứng lỗi thời `SUPERSEDED`).
5. **Strong, M., & Vlachos, A. (2025)**. *TSVer: A Benchmark for Fact Verification Against Time-Series Evidence*. Proceedings of EMNLP 2025 (`2025.emnlp-main.1519.pdf`). (Cơ sở kiểm chứng số liệu chuỗi thời gian như tăng trưởng GDP, CPI, giá xăng dầu).
6. **Kim, J., Jun,Y., & Lee, S. (2026)**. *Atomic Contrastive Verification: Fine-Grained Fact-Checking via Claim Decomposition and Knowledge Graph-Grounded Contrastive Reasoning*. Mathematics (MDPI), 14, 1769 (`mathematics-14-01769.pdf`). (Cơ sở phân rã mệnh đề nguyên tử và đối kháng cực tính).
7. **Haque, M., et al. (2026)**. *Mitigating LLM Hallucinations through Domain-Grounded Tiered Retrieval*. arXiv:2603.17872v2 (`2603.17872v2.pdf`). (Cơ sở truy hồi phân tầng theo miền kiến thức).
8. **Oukelmoun, A., et al. (2026)**. *Decomposed Entailment for Factuality Checking and Hallucination Detection (HallDetect)*. CEA LIST (`2608.05823v1.pdf`). (Cơ sở kiểm chứng kéo theo phân rã hai chiều).
9. **Nguyen, H., et al. (2023)** (*RMDM: Real-time Misinformation Detection Mechanism*, `2309.09071v1.pdf`) & **Tran, H., et al. (2024)** (*ViFactCheck: Vietnamese Fact-Checking Dataset across Major Online Newspapers*, `13402-HoaT.pdf`). (Cơ sở tập nguồn báo chí chính thống tiếng Việt).
10. **CEN Workshop Agreement CWA 17493 (2019)** (*Journalism Trust Initiative — JTI*) & **ISO/PAS 24392:2023** (*Credibility-related indicators for news information*).
11. **Kasai, J., et al. (2023)**. *RealTime QA: What's the Answer Right Now?* NeurIPS 2023.
12. **Glockner, M., Shwartz, V., & Goldberg, Y. (2018)** (ACL 2018) & **Naik, A., et al. (2018)** (COLING 2018).
13. **MacCartney, B., & Manning, C. D. (2008)**. *Modeling Semantic Containment and Exclusion in Natural Language Inference*. Proceedings of COLING 2008. (Cơ sở Giải tích Đơn điệu Lượng từ $\exists \to \forall$ trong `check_quantifier_monotonicity_inflation()`).
14. **Von Wright, G. H. (1951)**. *Deontic Logic*. Mind, 60(237), 1–15; & **Chalkidis, I., et al. (2023)**. *Explainable Legal Verification*. Artificial Intelligence and Law. (Cơ sở kiểm chứng Leo thang Tình thái Nghĩa vụ $\Diamond \to \Box$ trong `check_deontic_modality_escalation()`).
15. **Shuster, K., et al. (2021)**. *Contrastive Learning for Improving Faithfulness and Factuality in Abstractive Summarization (CLIFF)*. Proceedings of EMNLP 2021. (Cơ sở kiểm chứng Xóa mệnh đề ngoại lệ $\mathcal{R} \setminus \mathcal{E} \to \mathcal{R}$ trong `check_exception_clause_erasure()`).
16. **Fabbri, A. R., et al. (2022)**. *QAFactEval: Improved QA-Based Factual Consistency Evaluation*. Proceedings of NAACL 2022; & **Min, S., et al. (2023)**. *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation*. Proceedings of EMNLP 2023. (Cơ sở Ràng buộc Thực thể – Số liệu Cục bộ 5W1H trong `check_local_entity_number_binding()`).
17. **Gardner, M., et al. (2020)**. *Evaluating Models' Local Decision Boundaries via Contrast Sets*. Findings of EMNLP 2020. (Cơ sở Bộ Kiểm thử Cặp Đối chứng Phản thực tế Tối thiểu đạt `PCC = 100.0%`).
18. **Grosz, B. J., Joshi, A. K., & Weinstein, S. (1995)**. *Centering: A Framework for Modeling the Local Coherence of Discourse*. Computational Linguistics, 21(2), 203–225. (Cơ sở Giải quyết Đồng tham chiếu Chỉ định Tiếng Việt `resolve_vietnamese_demonstrative_anaphora()`).
19. **Vlachos, A., & Riedel, S. (2015)**. *Identification and Verification of Simple Claims about Statistical Properties*. Proceedings of EMNLP 2015. (Cơ sở Chuẩn hóa Đơn vị Tương đương & Đại lượng Bội số Tiếng Việt `check_canonical_unit_equivalence()`).
20. **Horn, L. R. (1989)**. *A Natural History of Negation*. University of Chicago Press. (Cơ sở Giải tích Phủ định Kép / Litotes $\neg(\neg P) \equiv +P$ và Bất đối xứng Tầm Phủ định Tình thái $\neg\Box P \neq \Box\neg P$ trong `resolve_vietnamese_double_negation()`).


