"""
Danh sách nguồn tin tức đã phân tầng (Tier 1/2/3) cho TSCV
=============================================================
Sửa file này để thêm/bớt nguồn — KHÔNG cần đụng vào news_verifier.py.
Trọng số w(tier) dùng làm W(a) trong công thức MAFC log-score (xem
news_verifier.py::decide(), cập nhật 2026-09-12) — trước đó dùng trực tiếp
trong tổng tuyến tính, nay vẫn dùng nguyên trọng số này nhưng qua công thức
có log-diminishing-return.

CƠ SỞ CHO CÁCH PHÂN TẦNG (không tự đặt tuỳ ý): tiêu chí "cơ quan nhà nước/
thông tấn chính thức > báo có giấy phép uy tín rộng > còn lại" tham khảo các
tiêu chí minh bạch sở hữu/tài chính + tuân thủ chuẩn biên tập của Journalism
Trust Initiative (RSF + AFNOR, chuẩn CWA 17493 — tiền đề ISO/PAS 24392).
https://rsf.org/en/journalism-trust-initiative — JTI không cho công thức số,
chỉ cho tiêu chí ĐỊNH TÍNH để xếp tier; trọng số SỐ (1.0/0.6/0.2) vẫn là giá
trị khởi điểm, cần validate lại bằng thực nghiệm (xem
claude/co-so-khoa-hoc-trong-so-nguon-tscv.md trong project Thesis) trước khi
dùng số liệu chính thức cho luận văn.
"""

TIER_WEIGHTS = {
    1: 1.0,
    2: 0.6,
    3: 0.2,
}

# Tier 1: cơ quan nhà nước / thông tấn chính thức
#
# CẬP NHẬT 2026-09-19: mở rộng từ 1 Cổng Chính phủ + 2 TTXVN + 1 Bộ (GD&ĐT) lên
# đầy đủ cổng TTĐT của các Bộ hiện hành (14 Bộ sau đợt sáp nhập 2025, theo cơ
# cấu Chính phủ nhiệm kỳ 2021-2026) + vài cơ quan ngang Bộ hay được trích dẫn
# trong tin tức thời sự. Lý do mở rộng: trước đó hệ thống chỉ có 4 domain
# Tier 1 nên nhiều tin từ 1 Bộ cụ thể (vd Bộ VHTTDL đưa tin thể thao) không
# bao giờ được search thấy — KHÔNG PHẢI vì domain đó kém uy tín, mà vì
# GoogleCustomSearchBackend chỉ query đúng các domain có trong danh sách này
# (search có kiểm soát, không phải web mở — xem search_backends.py). Tất cả
# domain dưới đây đã tự kiểm tra bằng web search 2026-09-19, không suy đoán từ
# kiến thức cũ (vài Bộ đổi tên/domain sau đợt sáp nhập tháng 2/2025). Bộ Dân
# tộc và Tôn giáo CHƯA thêm vì domain chính thức chưa rõ ràng (có nhiều domain
# cũ/mới lẫn lộn: cema.gov.vn, bdttg.gov.vn, ubdt.gov.vn) — cần xác nhận lại
# trước khi thêm.
#
# CẬP NHẬT 2026-09-19 (lần 2, mở rộng domain-decomposed/tiered-trust): thêm
# "quochoi.vn" (Cổng TTĐT Quốc hội — đã kiểm tra qua web search, có các trang
# con etv.quochoi.vn/media.quochoi.vn/hoidongbaucu.quochoi.vn xác nhận domain
# gốc còn hoạt động). CHỦ Ý KHÔNG thêm "báo điện tử Đảng Cộng sản Việt Nam":
# đã tra cứu và phát hiện tờ báo này VỪA HỢP NHẤT với Báo Nhân Dân (2025-2026),
# nội dung giờ nằm ở "dcs.nhandan.vn" (subdomain của nhandan.vn đã có sẵn trong
# Tier 2), còn domain "dangcongsan.vn"/"dangcongsan.org.vn" cũ có thể đã ngừng
# cập nhật — cần TỰ xác nhận lại thủ công trước khi thêm, giống lưu ý về Bộ Dân
# tộc và Tôn giáo ở trên (không suy đoán khi domain có dấu hiệu vừa đổi).
TIER_1_DOMAINS = [
    "chinhphu.vn",
    "baochinhphu.vn",  # Báo điện tử Chính phủ — domain BÁO (khác chinhphu.vn là domain CỔNG THÔNG TIN),
                       # phát hiện qua pilot dữ liệu thật 2026-09-22 (thấy dùng làm nguồn cho 2 sự kiện
                       # thật nhưng KHÔNG có trong danh sách cũ) — đã verify qua WebSearch/WebFetch
                       # 2026-09-22 là domain chính thức, còn hoạt động, cùng cơ quan chủ quản với
                       # chinhphu.vn (Văn phòng Chính phủ) — xem co-so-khoa-hoc-trong-so-nguon-tscv.md
                       # mục 8.5.1 để biết chi tiết kiểm chứng + điểm Score_formula/Weight_final.
    "vnanet.vn",       # TTXVN
    "baotintuc.vn",    # TTXVN
    "moet.gov.vn",     # Bộ Giáo dục và Đào tạo (dùng chéo cho domain textbook nếu cần)
    "bvhttdl.gov.vn",  # Bộ Văn hoá, Thể thao và Du lịch
    "mof.gov.vn",      # Bộ Tài chính (sáp nhập Tài chính + KH&ĐT)
    "moha.gov.vn",     # Bộ Nội vụ (sáp nhập Nội vụ + LĐTBXH)
    "moc.gov.vn",      # Bộ Xây dựng (sáp nhập Xây dựng + GTVT)
    "mst.gov.vn",      # Bộ Khoa học và Công nghệ (sáp nhập KH&CN + TT&TT)
    "mae.gov.vn",      # Bộ Nông nghiệp và Môi trường (sáp nhập NN&PTNT + TN&MT)
    "mps.gov.vn",      # Bộ Công an
    "moj.gov.vn",      # Bộ Tư pháp
    "mod.gov.vn",      # Bộ Quốc phòng
    "mofa.gov.vn",     # Bộ Ngoại giao
    "moh.gov.vn",      # Bộ Y tế
    "moit.gov.vn",     # Bộ Công Thương
    "sbv.gov.vn",      # Ngân hàng Nhà nước Việt Nam
    "thanhtra.gov.vn", # Thanh tra Chính phủ
    "quochoi.vn",      # Cổng TTĐT Quốc hội (thêm 2026-09-19)
    "nso.gov.vn",      # National Statistics Office (Cục Thống kê) — trực thuộc Bộ Tài chính (mof.gov.vn)
                       # sau sáp nhập 2025. Thêm 2026-09-24: nguồn gốc công bố CPI/GDP chính thức, đã
                       # verify qua WebFetch 2026-09-24 (nso.gov.vn/en/about-gso/ tự xác nhận "an agency
                       # under the umbrella of the Ministry of Finance").
    "thoibaotaichinhvietnam.vn",  # thêm 2026-09-26 — Thời báo Tài chính Việt Nam. Nguyên nhân thêm: pilot
                       # test tay claim "giá bạc hôm nay" cho thấy 2 nguồn Tier 2 (tuoitre.vn) tìm được
                       # đều SAI/CŨ (1 bài về vàng chứ không phải bạc, 1 bài ~8 tháng cũ) — danh sách
                       # domain trước đó thiếu hẳn báo tài chính chuyên biệt. Đã verify qua WebFetch
                       # 2026-09-26 (trang /thong-tin-toa-soan tự xác nhận "Cơ quan chủ quản: Bộ Tài
                       # chính", "Giấy phép báo điện tử: Số 182/GP-BVHTTDL ngày 16/12/2025") — cùng cơ
                       # quan chủ quản với mof.gov.vn (đã có sẵn Tier 1), giống đúng tiền lệ baochinhphu.vn
                       # (báo của Văn phòng Chính phủ, cùng chủ quản với chinhphu.vn).
    "baodautu.vn",     # thêm 2026-09-26 — Báo Đầu tư (thuộc Báo Tài chính - Đầu tư). Đã verify qua
                       # WebFetch 2026-09-26 (trang /toa-soan tự xác nhận "xuất bản phẩm thuộc Báo Tài
                       # chính - Đầu tư (Bộ Tài chính)", giấy phép số 1/GP-BC ngày 8/1/2026 của Cục Báo
                       # chí) — cùng lý do/tiền lệ với thoibaotaichinhvietnam.vn ở trên.
]

# Tier 2: báo có giấy phép, uy tín rộng, lượng độc giả lớn
#
# CẬP NHẬT 2026-09-19: tách thành 2 "tier con" (metadata, KHÔNG đổi hành vi
# mặc định — xem TIER_2_SUBTIER + TIER_WEIGHTS_FINE bên dưới, chỉ dùng khi
# bật NEWS_USE_FINE_TIER=true trong client_config.txt):
#   2a = báo Đảng / lực lượng vũ trang (cơ quan ngôn luận chính thức của 1 tổ
#        chức nhà nước/chính trị cụ thể, không phải doanh nghiệp báo chí)
#   2b = báo có giấy phép, tự chủ tài chính, tuân thủ biên tập — giấy phép báo
#        chí vẫn do cơ quan chủ quản (đoàn thể/tư nhân) cấp, không phải cơ
#        quan hành pháp/lập pháp trực tiếp như Tier 1
# Domain mới (dantri.com.vn, vietnamnet.vn, qdnd.vn, cand.com.vn) đã tự kiểm
# tra bằng web search 2026-09-19 trước khi thêm.
TIER_2_DOMAINS = [
    "thanhnien.vn",
    "tuoitre.vn",
    "vnexpress.net",
    "nhandan.vn",
    "laodong.vn",
    "dantri.com.vn",     # thêm 2026-09-19
    "vietnamnet.vn",     # thêm 2026-09-19
    "qdnd.vn",           # thêm 2026-09-19 — báo Quân đội nhân dân
    "cand.com.vn",       # thêm 2026-09-19 — báo Công an nhân dân
    "cand.vn",           # thêm 2026-10-19 — phát hiện qua pilot vòng 10 (tier_reliability_pilot.json):
                         # cand.com.vn redirect 302 sang cand.vn; giữ cả 2 domain để phủ cả bài cũ & mới.
    "tienphong.vn",      # thêm 2026-09-24 — báo Tiền Phong, cơ quan ngôn luận Trung ương Đoàn TNCS
                         # Hồ Chí Minh (subtier "2a", giống nhandan.vn/qdnd.vn/cand.com.vn) — đã verify
                         # qua WebSearch/WebFetch 2026-09-22, còn hoạt động độc lập, KHÔNG dính đợt sáp
                         # nhập báo chí TP.HCM 30/6/2026 (đó là báo TP.HCM, Tiền Phong là báo Trung ương
                         # Đoàn). Xem co-so-khoa-hoc-trong-so-nguon-tscv.md mục 8.5.1.
    "sggp.org.vn",       # thêm 2026-09-24 — báo Sài Gòn Giải Phóng, cơ quan ngôn luận Đảng bộ TP.HCM
                         # (subtier "2a"). Trong đợt sắp xếp báo chí TP.HCM 30/6/2026, đây là 1 trong 3
                         # cơ quan báo chí TP.HCM ĐƯỢC GIỮ LẠI/tổ chức lại (không giải thể) — tiếp nhận
                         # nội dung từ các báo bị giải thể (nld.com.vn, plo.vn — KHÔNG thêm 2 domain đó,
                         # xem mục 8.5.2 lý do). Đã verify qua WebFetch 2026-09-22.
    "suckhoedoisong.vn", # Báo Sức khỏe & Đời sống — Cơ quan ngôn luận chính thức của Bộ Y tế (subtier "2a")
    "vneconomy.vn",      # thêm 2026-09-26 — VnEconomy / Tạp chí Kinh tế Việt Nam, chủ quản Hội Khoa học
                         # Kinh tế Việt Nam (đoàn thể nghề nghiệp) — đã verify qua WebFetch 2026-09-26
                         # (trang giới thiệu tự xác nhận "Tạp chí Kinh tế Việt Nam thuộc Hội Khoa học
                         # Kinh tế Việt Nam"; KHÔNG tìm thấy số giấy phép cụ thể trong lần verify này —
                         # xếp subtier "2b" thay vì "2a" vì chủ quản là đoàn thể/hội nghề nghiệp, không
                         # phải cơ quan Đảng/lực lượng vũ trang). Thêm cùng đợt với thoibaotaichinhvietnam.vn/
                         # baodautu.vn ở TIER_1_DOMAINS — lý do: pilot claim "giá bạc hôm nay" cho thấy
                         # thiếu hẳn báo tài chính chuyên biệt trong danh sách domain.
]

# KHÔNG THÊM (đã tự kiểm tra 2026-09-26, ghi lại để không tra lại/thêm nhầm sau này):
#   - vietbao.vn: PHÁT HIỆN LỊCH SỬ VI PHẠM NGHIÊM TRỌNG qua WebFetch bài báo SGGP
#     (17/6/2008) — "hoạt động không phép" + "ăn cắp hàng chục ngàn tác phẩm báo chí"
#     từ 5 báo lớn (SGGP, Lao Động, Thanh Niên, Tuổi Trẻ, Tiền Phong), Thanh tra Bộ
#     TT-TT khi đó cân nhắc thu hồi tên miền. KHÔNG tìm được xác nhận đã khắc phục/
#     đổi chủ quản từ đó tới nay — TUYỆT ĐỐI không thêm domain này cho tới khi có
#     xác nhận rõ ràng hơn về tình trạng pháp lý hiện tại.
#   - phapluat.suckhoedoisong.vn: xác nhận qua WebSearch 2026-09-26 đây là chuyên
#     mục "Pháp luật" của Báo Sức khỏe & Đời sống (cơ quan ngôn luận Bộ Y tế) — domain
#     THẬT và có uy tín, nhưng KHÔNG liên quan chủ đề tài chính/giá cả hàng hoá (lý do
#     nó từng bị đề xuất ở phiên làm việc trước là NHẦM LẪN, cần đính chính thay vì
#     thêm oan vào danh sách nguồn tài chính).
#   - doanhnghiephoinhap.vn (Tạp chí Doanh nghiệp và Hội nhập): xác nhận đây là ấn
#     phẩm THẬT, đang hoạt động (có bài "ra mắt" trên nhandan.vn), nhưng CHƯA xác
#     minh được rõ cơ quan chủ quản + số giấy phép cụ thể trong lần tra cứu này —
#     để đó, CHƯA thêm cho tới khi tự xác nhận được, giống cách xử lý "Bộ Dân tộc và
#     Tôn giáo"/"dangcongsan.vn" ở TIER_1_DOMAINS phía trên (không suy đoán khi chưa
#     chắc).

# Tier con (metadata) cho Tier 2 — không nằm trong danh sách này mặc định là "2b".
TIER_2_SUBTIER = {
    "nhandan.vn": "2a",
    "qdnd.vn": "2a",
    "cand.com.vn": "2a",
    "cand.vn": "2a",
    "tienphong.vn": "2a",   # thêm 2026-09-24 — cơ quan ngôn luận Trung ương Đoàn, cùng nhóm 2a
    "sggp.org.vn": "2a",    # thêm 2026-09-24 — cơ quan ngôn luận Đảng bộ TP.HCM, cùng nhóm 2a
    "suckhoedoisong.vn": "2a", # Cơ quan ngôn luận của Bộ Y tế
    "thanhnien.vn": "2b",
    "tuoitre.vn": "2b",
    "vnexpress.net": "2b",
    "laodong.vn": "2b",
    "dantri.com.vn": "2b",
    "vietnamnet.vn": "2b",
    "vneconomy.vn": "2b",  # thêm 2026-09-26 — chủ quản là đoàn thể nghề nghiệp (Hội Khoa học Kinh tế
                           # Việt Nam), không phải cơ quan Đảng/lực lượng vũ trang -> "2b".
}

# Trọng số tier con — CHỈ dùng khi NEWS_USE_FINE_TIER=true (mặc định false,
# giữ nguyên hành vi/threshold đã calibrate của TIER_WEIGHTS ở trên). Giá trị
# 0.75/0.6 là giả định khởi điểm (2a nhỉnh hơn 2b vì gắn trực tiếp với 1 cơ
# quan nhà nước/chính trị cụ thể) — CẦN validate lại bằng benchmark thật
# trước khi dùng chính thức, cùng tinh thần với TIER_WEIGHTS phía trên.
TIER_WEIGHTS_FINE = {
    1: 1.0,
    "2a": 0.75,
    "2b": 0.6,
    3: 0.2,
    0: 0.0,
}

# Tier 3: nguồn còn lại — CHỈ dùng làm dự phòng, không đủ để tự kết luận
# một mình (xem luật NEWS_MIN_INDEPENDENT_SRC trong config.py)
#
# CẬP NHẬT 2026-09-26: thêm "cafef.vn" (đầu tiên trong danh sách này, trước đó để
# trống). Đã tự kiểm tra qua WebSearch 2026-09-26: cafef.vn do VCCorp (công ty
# truyền thông/công nghệ tư nhân) vận hành dưới dạng "trang thông tin điện tử
# tổng hợp" — một LOẠI GIẤY PHÉP KHÁC (thấp hơn) so với báo điện tử có giấy phép
# báo chí đầy đủ như các domain Tier 1/2 ở trên (không tìm được số giấy phép cụ
# thể trong lần tra cứu này để trích dẫn chính xác) — đây CHÍNH LÀ lý do xếp Tier
# 3 (dự phòng) thay vì Tier 2, đúng tinh thần JTI (tuân thủ chuẩn biên tập báo chí
# đầy đủ mới lên Tier 1/2). Lý do vẫn thêm: cafef.vn phủ sóng tin giá vàng/bạc/
# ngoại tệ cập nhật theo giờ rất rộng — pilot claim "giá bạc hôm nay" cho thấy hệ
# thống thiếu hẳn 1 nguồn kiểu này để tăng khả năng tìm được tin ĐÚNG MẶT HÀNG và
# ĐỦ MỚI (bổ trợ cho thoibaotaichinhvietnam.vn/baodautu.vn/vneconomy.vn ở trên).
TIER_3_DOMAINS: list[str] = ["cafef.vn"]

# =====================================================================
# KỶ LUẬT ĐỘC LẬP BIÊN TẬP (Editorial Independence Mapping)
# =====================================================================
# Căn cứ báo cáo "Đánh giá thực nghiệm trọng số nguồn theo tầng trong hệ thống TSCV"
# (Mục 2.4) và thesis_output/continuous_source_weight.py:
# - nld.com.vn và plo.vn đã sáp nhập vào tuoitre.vn từ 30/6/2026 (cùng 1 tòa soạn).
# - cand.vn và cand.com.vn là 2 tên miền của cùng 1 Báo Công an Nhân dân (redirect 302).
# Khi đếm số nguồn độc lập (distinct_support_domains / distinct_refute_domains >= 2),
# hệ thống phải quy về thực thể tòa soạn gốc để tránh đếm trùng 1 tòa soạn thành 2 nguồn.
EDITORIAL_PARENT_MAP: dict[str, str] = {
    "nld.com.vn": "tuoitre.vn",
    "plo.vn": "tuoitre.vn",
    "cand.vn": "cand.com.vn",
}


def canonical_editorial_domain(domain: str) -> str:
    """Quy đổi tên miền về định danh tòa soạn độc lập (Editorial Entity) để không đếm trùng."""
    if not domain:
        return ""
    d = domain.lower().replace("www.", "").strip()
    for child, parent in EDITORIAL_PARENT_MAP.items():
        if d == child or d.endswith("." + child):
            return parent
    for reg in list(TIER_1_DOMAINS) + list(TIER_2_DOMAINS) + list(TIER_3_DOMAINS):
        if d == reg or d.endswith("." + reg):
            return EDITORIAL_PARENT_MAP.get(reg, reg)
    return d


# =====================================================================
# CÔNG THỨC TRỌNG SỐ NGUỒN LIÊN TỤC 3 TIÊU CHÍ + CO RÚT BAYES (C1 + C2 + C3)
# =====================================================================
# Kế thừa trực tiếp từ thesis_output/continuous_source_weight.py & tier_reliability_pilot.json:
#   Score_formula(d) = 0.6 * C1(d) + 0.4 * C2(d)
#   Weight_final(d)  = (k * Score_formula(d) + n(d) * acc_hat(d)) / (k + n(d))  (k = 10)
# Cơ sở lý thuyết:
#   - DART: Domain-Aware Multi-Truth Discovery from Conflicting Sources (Lin & Chen, HKUST, VLDB)
#   - TruthFinder (Yin, Han & Yu, 2008)
#   - Journalism Trust Initiative (JTI — CWA 17493, 4 tiêu chí minh bạch tòa soạn)
C2_PLACEHOLDER_VALUE = 0.70
C2_SURVEYED: dict[str, float] = {
    "vnexpress.net": 0.75,
    "tienphong.vn": 1.00,
    "baochinhphu.vn": 0.75,
    "tuoitre.vn": 0.75,
    "vietnamnet.vn": 1.00,
    "dantri.com.vn": 0.75,
    "sggp.org.vn": 0.75,
    "thanhnien.vn": 0.50,
    "nhandan.vn": 0.50,
    "cand.com.vn": 0.75,
    "cand.vn": 0.75,
    "qdnd.vn": 0.50,
    "laodong.vn": 0.50,
}

# Dữ liệu thực nghiệm C3 (22 sự kiện / 37 lượt đối chiếu cặp bằng chứng trong tier_reliability_pilot.json)
PILOT_EMPIRICAL_FALLBACK: dict[str, dict[str, int]] = {
    "nso.gov.vn": {"n": 3, "correct": 3},
    "baochinhphu.vn": {"n": 2, "correct": 2},
    "vnanet.vn": {"n": 1, "correct": 1},
    "baotintuc.vn": {"n": 1, "correct": 1},
    "nhandan.vn": {"n": 11, "correct": 11},
    "vnexpress.net": {"n": 7, "correct": 5},
    "vietnamnet.vn": {"n": 6, "correct": 5},
    "dantri.com.vn": {"n": 3, "correct": 2},
    "tuoitre.vn": {"n": 2, "correct": 2},
    "cand.com.vn": {"n": 1, "correct": 1},
    "cand.vn": {"n": 1, "correct": 1},
}


def continuous_weight_info(domain: str, k_shrinkage: int = 10) -> dict:
    """
    Tính toán chi tiết trọng số liên tục 3 tiêu chí (C1, C2, C3) và Bayesian Shrinkage cho 1 domain.
    Nếu người dùng đã cấu hình tùy chỉnh cá nhân (User Epistemic Override), ưu tiên hiển thị cả hai.
    """
    d = (domain or "").lower().replace("www.", "").strip()
    coarse_tier = tier_of(d)
    if coarse_tier == 0:
        return {
            "domain": d,
            "C1": 0.0,
            "C2": 0.0,
            "C2_surveyed": True,
            "Score_formula": 0.0,
            "pilot_n": 0,
            "pilot_correct": 0,
            "Weight_final": 0.0,
            "blocked_by_user": True,
        }

    # Kiểm tra xem người dùng có override trực tiếp domain này không
    user_overridden = False
    try:
        from configs.user_trust_profile import get_custom_overrides
        overrides = get_custom_overrides("news")
        if d in overrides or any(d.endswith("." + reg) for reg in overrides):
            user_overridden = True
    except Exception:
        pass

    # C1: Loại cơ quan chủ quản
    matched_reg = d
    for reg in list(TIER_1_DOMAINS) + list(TIER_2_DOMAINS) + list(TIER_3_DOMAINS):
        if d == reg or d.endswith("." + reg):
            matched_reg = reg
            break

    if user_overridden:
        c1 = {1: 1.0, 2: 0.7, 3: 0.2}.get(coarse_tier, 0.2)
    elif matched_reg in TIER_1_DOMAINS:
        c1 = 1.0
    elif matched_reg in TIER_2_DOMAINS:
        sub = TIER_2_SUBTIER.get(matched_reg, "2b")
        c1 = 0.8 if sub == "2a" else 0.6
    else:
        c1 = 0.2

    # C2: Minh bạch biên tập (JTI 4 tiêu chí rút gọn)
    if matched_reg in C2_SURVEYED:
        c2 = C2_SURVEYED[matched_reg]
        c2_real = True
    else:
        c2 = C2_PLACEHOLDER_VALUE
        c2_real = False

    score_f = round(0.6 * c1 + 0.4 * c2, 4)

    # C3: Hồ sơ thực nghiệm đối chiếu cặp bằng chứng (pilot track record + online HITL/Tier-1 updates)
    pilot_stat = PILOT_EMPIRICAL_FALLBACK.get(matched_reg, {"n": 0, "correct": 0})
    delta_stat = {"n": 0, "correct": 0}
    try:
        from configs.user_trust_profile import load_empirical_c3_deltas
        deltas = load_empirical_c3_deltas()
        delta_stat = deltas.get(matched_reg, deltas.get(d, {"n": 0, "correct": 0}))
    except Exception:
        pass

    n_obs = pilot_stat["n"] + delta_stat.get("n", 0)
    n_corr = pilot_stat["correct"] + delta_stat.get("correct", 0)

    if user_overridden:
        w_final = TIER_WEIGHTS.get(coarse_tier, 0.2)
    elif n_obs == 0:
        w_final = score_f
    else:
        acc_hat = n_corr / n_obs
        w_final = round((k_shrinkage * score_f + n_obs * acc_hat) / (k_shrinkage + n_obs), 4)

    return {
        "domain": d,
        "canonical_editorial": canonical_editorial_domain(d),
        "C1": c1,
        "C2": c2,
        "C2_surveyed": c2_real,
        "Score_formula": score_f,
        "pilot_n": n_obs,
        "pilot_correct": n_corr,
        "online_delta_n": delta_stat.get("n", 0),
        "online_delta_correct": delta_stat.get("correct", 0),
        "Weight_final": w_final,
        "user_overridden": user_overridden,
    }


def recommended_tier_domains() -> dict:
    """Trả về dict {domain: tier} chuẩn GỢI Ý MẶC ĐỊNH của hệ thống (chưa áp tùy chỉnh người dùng)."""
    out = {}
    for d in TIER_1_DOMAINS:
        out[d] = 1
    for d in TIER_2_DOMAINS:
        out[d] = 2
    for d in TIER_3_DOMAINS:
        out[d] = 3
    return out


def all_tier_domains() -> dict:
    """Trả về dict {domain: tier} ĐÃ HỢP NHẤT giữa Bộ Gợi Ý Mặc Định và Tùy Chỉnh Của Người Dùng
    (xem configs/user_trust_profile.py — cho phép người dùng thêm domain tôn giáo/tổ chức tín nhiệm
    hoặc đổi Tier 1/2/3, hoặc Chặn=0 theo niềm tin cá nhân)."""
    out = recommended_tier_domains()
    try:
        from configs.user_trust_profile import get_custom_overrides
        overrides = get_custom_overrides("news")
        for dom, custom_tier in overrides.items():
            if custom_tier in (0, 1, 2, 3):
                out[dom] = custom_tier
    except Exception:
        pass
    return out


def tier_of(domain: str) -> int:
    """Tra tier (int, 1/2/3, hoặc 0 nếu bị người dùng chặn) của 1 domain (vd 'vnexpress.net').
    Không có trong danh sách -> Tier 3. Đây là hàm tier "thô" — dùng cho hành vi mặc định."""
    if not domain:
        return 3
    domain = domain.lower().replace("www.", "")
    tiers = all_tier_domains()
    if domain in tiers:
        return tiers[domain]
    for registered_domain, tier in tiers.items():
        if domain.endswith("." + registered_domain):
            return tier
    return 3


def fine_tier_of(domain: str) -> "int | str":
    """Tra tier CON (1 / '2a' / '2b' / 3 / 0) — chỉ có ý nghĩa khi
    NEWS_USE_FINE_TIER=true (xem TIER_WEIGHTS_FINE)."""
    if domain is None:
        return 3
    domain = domain.lower().replace("www.", "")
    coarse = tier_of(domain)
    if coarse == 2:
        return TIER_2_SUBTIER.get(domain, "2b")
    return coarse


def tier1_and_2_domains() -> list[str]:
    """Đưa các domain Tier 1/2 do người dùng tùy chỉnh lên ĐẦU danh sách để công cụ tìm kiếm ưu tiên."""
    tiers = all_tier_domains()
    priority: list[str] = []
    try:
        from configs.user_trust_profile import get_priority_custom_domains
        priority = [d for d in get_priority_custom_domains("news") if tiers.get(d) in (1, 2)]
    except Exception:
        pass
    rest = [d for d, t in tiers.items() if t in (1, 2) and d not in priority]
    return priority + rest



