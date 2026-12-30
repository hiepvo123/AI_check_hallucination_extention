"""
C-FedRAG Knowledge & Team Hub — Full Dashboard Page
===================================================
Giao diện Web toàn màn hình (Tab riêng) cho Local Edge Node:
  - Font to, rõ ràng, dễ nhìn, hiển thị đầy đủ chi tiết kiểm chứng
  - Diễn đàn Đánh giá & Bình luận Nguồn (Threaded Community Discussion)
  - Không gian Nhóm học tập / nghiên cứu (Teams Workspace - giống MS Teams/Discord)
"""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Domain-Decomposed Multi-Source Verification — Knowledge & Domain Hub</title>
  <style>
    :root {
      --bg: #181825;
      --card-bg: #1e1e2e;
      --card-border: #313244;
      --text: #cdd6f4;
      --text-muted: #a6adc8;
      --primary: #89b4fa;
      --green: #a6e3a1;
      --red: #f38ba8;
      --yellow: #f9e2af;
      --purple: #cba6f7;
      --orange: #fab387;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      font-size: 15px;
      line-height: 1.6;
      padding-bottom: 50px;
    }
    header {
      background: #11111b;
      border-bottom: 1px solid var(--card-border);
      padding: 16px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 1000;
    }
    .logo-box {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .logo-icon {
      font-size: 26px;
      background: #313244;
      border-radius: 8px;
      padding: 6px 10px;
    }
    .logo-text h1 {
      font-size: 20px;
      font-weight: 800;
      color: #fff;
      letter-spacing: -0.5px;
    }
    .logo-text p {
      font-size: 12.5px;
      color: var(--text-muted);
    }
    nav.nav-tabs {
      display: flex;
      gap: 8px;
    }
    nav.nav-tabs button {
      background: #1e1e2e;
      color: var(--text-muted);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 9px 18px;
      font-size: 14.5px;
      font-weight: 700;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 8px;
      transition: all 0.2s;
    }
    nav.nav-tabs button.active {
      background: var(--primary);
      color: #11111b;
      border-color: var(--primary);
    }
    nav.nav-tabs button:hover:not(.active) {
      background: #313244;
      color: #fff;
    }
    .container {
      max-width: 1200px;
      margin: 24px auto;
      padding: 0 20px;
    }
    .tab-content { display: none; }
    .tab-content.active { display: block; }
    
    /* Card standard */
    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 22px;
      margin-bottom: 20px;
      box-shadow: 0 4px 16px rgba(0,0,0,0.25);
    }
    .card-title {
      font-size: 17px;
      font-weight: 700;
      margin-bottom: 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .badge {
      display: inline-block;
      padding: 3px 9px;
      border-radius: 6px;
      font-size: 12.5px;
      font-weight: 700;
    }
    .badge-true { background: rgba(166,227,161,0.2); color: var(--green); border: 1px solid var(--green); }
    .badge-false { background: rgba(243,139,168,0.2); color: var(--red); border: 1px solid var(--red); }
    .badge-insufficient { background: rgba(203,166,247,0.2); color: var(--purple); border: 1px solid var(--purple); }
    .badge-contested { background: rgba(250,179,135,0.2); color: var(--orange); border: 1px solid var(--orange); }

    /* Verdict Banner */
    .verdict-banner {
      border-radius: 10px;
      padding: 16px 20px;
      display: flex;
      align-items: center;
      gap: 16px;
      margin-bottom: 18px;
    }
    .verdict-icon { font-size: 38px; }
    .verdict-main h2 { font-size: 22px; font-weight: 800; }
    .verdict-main p { font-size: 14.5px; margin-top: 3px; }

    /* Score gauge */
    .gauge-wrapper {
      margin: 16px 0;
    }
    .gauge-labels {
      display: flex;
      justify-content: space-between;
      font-size: 14px;
      font-weight: 700;
      margin-bottom: 6px;
    }
    .gauge-track {
      background: #313244;
      height: 14px;
      border-radius: 7px;
      overflow: hidden;
    }
    .gauge-fill {
      height: 100%;
      transition: width 0.4s ease;
    }

    /* Table */
    table.data-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 14px;
    }
    table.data-table th, table.data-table td {
      padding: 10px 12px;
      border-bottom: 1px solid var(--card-border);
      text-align: left;
    }
    table.data-table th {
      background: #11111b;
      color: var(--text-muted);
      font-weight: 700;
    }
    table.data-table tr:hover td {
      background: rgba(255,255,255,0.02);
    }

    /* Form controls */
    input[type="text"], textarea, select {
      background: #11111b;
      color: var(--text);
      border: 1px solid #45475a;
      border-radius: 8px;
      padding: 9px 12px;
      font-size: 14px;
      outline: none;
      transition: border 0.2s;
    }
    input[type="text"]:focus, textarea:focus, select:focus {
      border-color: var(--primary);
    }
    .btn {
      background: var(--primary);
      color: #11111b;
      border: none;
      border-radius: 8px;
      padding: 9px 16px;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: transform 0.15s, opacity 0.15s;
    }
    .btn:hover { opacity: 0.9; transform: translateY(-1px); }
    .btn-green { background: var(--green); }
    .btn-purple { background: var(--purple); }
    .btn-orange { background: var(--orange); }
    .btn-secondary { background: #313244; color: var(--text); border: 1px solid #585b70; }

    /* Teams Layout */
    .teams-grid {
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 20px;
    }
    .team-item {
      background: #11111b;
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 10px;
      cursor: pointer;
      transition: border 0.2s, background 0.2s;
    }
    .team-item.active {
      border-color: var(--purple);
      background: rgba(203,166,247,0.08);
    }
    .team-item:hover:not(.active) {
      border-color: #585b70;
    }
    .team-item h4 { font-size: 15px; color: #fff; margin-bottom: 2px; }
    .team-item p { font-size: 12.5px; color: var(--text-muted); }

    /* Review Card */
    .review-bubble {
      background: #11111b;
      border-left: 4px solid var(--primary);
      border-radius: 0 8px 8px 0;
      padding: 10px 14px;
      margin-bottom: 10px;
    }
    .review-meta {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--text-muted);
      margin-bottom: 4px;
    }
  </style>
</head>
<body>

  <header>
    <div class="logo-box">
      <div class="logo-icon">🛡️</div>
      <div class="logo-text">
        <h1>Domain-Decomposed Multi-Source Verification</h1>
        <p>Bảng Điều Khiển Kiểm Chứng Đa Nguồn Phân Rã Theo Miền & Hệ Sinh Thái Chia Sẻ Domain Hub</p>
      </div>
    </div>
    <nav class="nav-tabs">
      <button class="active" onclick="switchTab('inspector')">🔍 Chi Tiết Kiểm Chứng</button>
      <button onclick="switchTab('discussions')">⭐ Diễn Đàn Nguồn</button>
      <button onclick="switchTab('teams')">👥 Không Gian Nhóm (Teams)</button>
    </nav>
  </header>

  <div class="container">

    <!-- ==================== TAB 1: INSPECTOR ==================== -->
    <div id="tab-inspector" class="tab-content active">
      <div class="card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
        <div style="display:flex; align-items:center; gap:10px; flex:1;">
          <label style="font-weight:700; white-space:nowrap;">Mã Kiểm Chứng (Log ID):</label>
          <input type="text" id="insp-log-id" placeholder="Nhập Log ID hoặc để trống để xem lần check mới nhất..." style="flex:1; max-width:420px;" />
          <button class="btn" onclick="loadInspectionData()">Xem Chi Tiết</button>
        </div>
        <div style="font-size:13px; color:var(--text-muted);">
          Trạng thái Edge Node: <b style="color:var(--green)">● Online (Port 8000)</b>
        </div>
      </div>

      <!-- Verdict Banner -->
      <div id="insp-banner" class="verdict-banner" style="background:rgba(203,166,247,0.15); border:1px solid var(--purple);">
        <div class="verdict-icon" id="insp-icon">?</div>
        <div class="verdict-main">
          <h2 id="insp-verdict" style="color:var(--purple);">CHƯA ĐỦ CĂN CỨ (INSUFFICIENT_EVIDENCE)</h2>
          <p id="insp-expl" style="color:var(--text-muted);">Đang tải dữ liệu kiểm chứng từ Local Edge Node...</p>
        </div>
      </div>

      <!-- Score Bar -->
      <div class="card">
        <div class="gauge-wrapper">
          <div class="gauge-labels">
            <span id="insp-gauge-title">Độ chắc chắn của Hệ thống</span>
            <span id="insp-gauge-value" style="color:var(--purple); font-size:18px;">0%</span>
          </div>
          <div class="gauge-track">
            <div id="insp-gauge-fill" class="gauge-fill" style="width:0%; background:var(--purple);"></div>
          </div>
        </div>
        <div id="insp-callout" style="background:rgba(203,166,247,0.12); border-left:4px solid var(--purple); padding:10px 14px; border-radius:0 8px 8px 0; font-size:13.5px; line-height:1.5;">
          💡 <b>Độ chắc chắn 0% = "Chưa đủ bài báo mới trong 24h qua để kết luận", KHÔNG PHẢI AI nói sai!</b><br>
          Đối với tin tức biến động theo ngày (giá xăng dầu, vàng bạc), hệ thống áp dụng cơ chế Temporal Validity bảo vệ để loại trừ các bài viết cũ của kỳ trước nhằm đảm bảo tính chính xác tuyệt đối.
        </div>
      </div>

      <!-- Content Checked -->
      <div class="card">
        <div class="card-title">
          <span>📝 Nội Dung Bôi Đen Được Đối Chiếu</span>
          <span id="insp-domain-badge" class="badge badge-insufficient">Domain: news</span>
        </div>
        <div style="background:#11111b; border:1px solid var(--card-border); border-radius:8px; padding:14px; font-size:15px; margin-bottom:12px;" id="insp-response-text">
          Đang tải nội dung...
        </div>
        <div style="display:flex; justify-content:flex-end; gap:8px;">
          <button class="btn btn-purple" onclick="openShareToTeamModal()">👥 Chia sẻ vào Nhóm Lớp Học</button>
        </div>
      </div>

      <!-- Pairwise Graph (KGAT) -->
      <div class="card" id="insp-pairwise-card">
        <div class="card-title">
          <span>📊 Đồ Thị Đối Chiếu Cặp Bằng Chứng Đa Nguồn (KGAT Pairwise Graph)</span>
          <span id="insp-pairwise-count" class="badge" style="background:#313244; color:var(--primary);">0 cặp đối chiếu</span>
        </div>
        <div id="insp-pairwise-list" style="font-size:14px; color:var(--text); line-height:1.6;">
          Không có cặp đối chiếu nào.
        </div>
      </div>

      <!-- Candidate Sources Table -->
      <div class="card">
        <div class="card-title">
          <span>📚 Danh Sách Toàn Bộ Nguồn / Bằng Chứng Đối Chiếu</span>
          <span style="font-size:13px; color:var(--text-muted);">Đã tra cứu qua bộ nguồn tin cậy chuẩn C1+C2+C3</span>
        </div>
        <table class="data-table">
          <thead>
            <tr>
              <th style="width:180px;">Nguồn / Domain</th>
              <th style="width:110px;">Tier (Trọng số)</th>
              <th style="width:130px;">Tương Đồng RAG</th>
              <th>Trích đoạn bằng chứng</th>
              <th style="width:130px;">Hành động</th>
            </tr>
          </thead>
          <tbody id="insp-sources-tbody">
            <tr><td colspan="5" style="text-align:center; color:var(--text-muted); padding:20px;">Đang tải danh sách nguồn...</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- ==================== TAB 2: DISCUSSIONS ==================== -->
    <div id="tab-discussions" class="tab-content">
      <div style="display:grid; grid-template-columns:360px 1fr; gap:20px;">
        <!-- Form đánh giá nguồn -->
        <div class="card">
          <div class="card-title">⭐ Viết Đánh Giá & Khen Nguồn</div>
          <div style="font-size:13px; color:var(--text-muted); margin-bottom:14px;">
            Đóng góp nhận xét để củng cố độ tin cậy cộng đồng (C3 Bayes) cho các bạn trong lớp.
          </div>
          <div style="margin-bottom:12px;">
            <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Tên Miền (Domain):</label>
            <input type="text" id="disc-domain" placeholder="vd: toanmath.com, chinhphu.vn..." style="width:100%;" />
          </div>
          <div style="margin-bottom:12px;">
            <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Chuyên đề / Môn học:</label>
            <input type="text" id="disc-tag" placeholder="vd: #Toan12, #GiaXang, #GDCD..." value="#Toan12" style="width:100%;" />
          </div>
          <div style="margin-bottom:12px;">
            <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Mức Độ Uy Tín:</label>
            <select id="disc-rating" style="width:100%;">
              <option value="5">⭐⭐⭐⭐⭐ Tuyệt đối tin cậy (5/5)</option>
              <option value="4">⭐⭐⭐⭐ Rất tốt & chuẩn mực (4/5)</option>
              <option value="3">⭐⭐⭐ Tham khảo được (3/5)</option>
              <option value="1">⚠️ Cảnh báo nguồn không chuẩn (1/5)</option>
            </select>
          </div>
          <div style="margin-bottom:12px;">
            <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Nhận xét / Lời bình:</label>
            <textarea id="disc-comment" rows="3" placeholder="Nguồn này rất hay và chuẩn vì..." style="width:100%; resize:none;">Nguồn này cập nhật đúng giờ điều hành, giải thích rõ ràng và số liệu rất chuẩn!</textarea>
          </div>
          <div style="margin-bottom:14px;">
            <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Tên của bạn / Biệt danh:</label>
            <input type="text" id="disc-author" placeholder="vd: Bạn Nam (Lớp 12A1)" value="Học sinh / Sinh viên" style="width:100%;" />
          </div>
          <button class="btn btn-green" style="width:100%; justify-content:center;" onclick="submitDiscussionReview()">💖 Gửi Đánh Giá Nguồn Này</button>
        </div>

        <!-- Danh sách nhận xét -->
        <div class="card">
          <div class="card-title">
            <span>🏆 Diễn Đàn & Bảng Xếp Hạng Uy Tín Nguồn Cộng Đồng</span>
            <button class="btn btn-secondary" style="font-size:12px; padding:4px 8px;" onclick="loadCommunityDiscussions()">🔄 Làm mới</button>
          </div>
          <div id="disc-reviews-container">
            Đang tải dữ liệu diễn đàn nguồn...
          </div>
        </div>
      </div>
    </div>

    <!-- ==================== TAB 3: TEAMS ==================== -->
    <div id="tab-teams" class="tab-content">
      <div class="teams-grid">
        <!-- Sidebar danh sách nhóm -->
        <div>
          <div class="card" style="padding:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
              <span style="font-weight:700; font-size:16px;">Danh Sách Nhóm</span>
              <button class="btn btn-purple" style="font-size:12px; padding:4px 8px;" onclick="showCreateTeamModal()">➕ Tạo Nhóm</button>
            </div>
            <div id="teams-list-box">
              Đang tải danh sách nhóm...
            </div>
            <div style="margin-top:10px; border-top:1px solid var(--card-border); padding-top:10px;">
              <input type="text" id="join-team-code" placeholder="Nhập mã nhóm (vd: TEAM-12A1)..." style="width:100%; margin-bottom:6px; font-size:12.5px;" />
              <button class="btn btn-secondary" style="width:100%; font-size:12.5px; justify-content:center;" onclick="joinTeamByCode()">🔑 Vào Nhóm Theo Mã</button>
            </div>
          </div>
        </div>

        <!-- Chi tiết nhóm đã chọn -->
        <div>
          <div class="card" id="team-detail-card">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:14px;">
              <div>
                <h2 id="team-header-name" style="font-size:22px; font-weight:800; color:#fff;">📐 Nhóm Ôn thi Toán THPT 12A1</h2>
                <div style="font-size:13.5px; color:var(--text-muted); margin-top:3px;" id="team-header-meta">Môn học: Toán học | Trưởng nhóm: Thầy Tuấn</div>
              </div>
              <div style="background:#11111b; border:1px solid var(--purple); padding:6px 12px; border-radius:8px; text-align:right;">
                <div style="font-size:11px; color:var(--text-muted);">MÃ MỜI VÀO NHÓM</div>
                <div id="team-header-code" style="font-size:16px; font-weight:800; color:var(--purple); letter-spacing:1px;">TEAM-TOAN-12</div>
              </div>
            </div>

            <!-- Team Description & Pack -->
            <div style="background:#11111b; border-radius:8px; padding:12px 16px; margin-bottom:16px; display:flex; justify-content:space-between; align-items:center;">
              <div>
                <div style="font-size:13px; color:var(--text-muted);" id="team-desc-text">Mô tả nhóm...</div>
                <div style="font-size:12.5px; color:var(--green); margin-top:2px;">🎒 Hồ sơ nguồn của nhóm: <b>Ưu tiên nguồn chuẩn môn học</b></div>
              </div>
              <button class="btn btn-green" onclick="syncActiveTeamProfile()">📥 Đồng Bộ Nguồn Về Máy Tôi</button>
            </div>

            <!-- Shared Claims in Team -->
            <div class="card-title" style="margin-top:20px;">
              <span>💬 Nhật Ký Kiểm Chứng Chia Sẻ Trong Nhóm</span>
              <span id="team-claims-count" class="badge" style="background:#313244; color:var(--primary);">0 bài</span>
            </div>
            <div id="team-claims-container">
              Đang tải bài viết của nhóm...
            </div>
          </div>
        </div>
      </div>
    </div>

  </div>

  <!-- Modal: Comment nhanh cho 1 nguồn cụ thể -->
  <div id="modal-review-source" style="display:none; position:fixed; inset:0; background:rgba(0,0,0,0.65); z-index:99999; justify-content:center; align-items:center;">
    <div style="background:var(--card-bg); border:1px solid var(--card-border); border-radius:12px; width:480px; max-width:90vw; padding:22px; box-shadow:0 8px 32px rgba(0,0,0,0.5);">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
        <h3 style="font-size:17px; font-weight:700; color:var(--primary);">💬 Đánh Giá Nguồn: <span id="modal-rev-domain-title"></span></h3>
        <button onclick="closeModalReviewSource()" style="background:none; border:none; color:var(--text-muted); font-size:18px; cursor:pointer;">✕</button>
      </div>
      <div style="margin-bottom:10px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Chuyên đề / Môn học:</label>
        <input type="text" id="modal-rev-tag" value="#GiaXangDau" style="width:100%;" />
      </div>
      <div style="margin-bottom:10px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Độ uy tín:</label>
        <select id="modal-rev-rating" style="width:100%;">
          <option value="5">⭐⭐⭐⭐⭐ Nguồn chuẩn số liệu (5/5)</option>
          <option value="4">⭐⭐⭐⭐ Khá uy tín (4/5)</option>
          <option value="3">⭐⭐⭐ Tham khảo (3/5)</option>
        </select>
      </div>
      <div style="margin-bottom:12px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Nội dung nhận xét:</label>
        <textarea id="modal-rev-comment" rows="3" style="width:100%; resize:none;" placeholder="Nguồn này rất hay và chuẩn vì...">Nguồn này trích dẫn đúng số liệu thực tế, giải thích chi tiết rất đáng tin cậy!</textarea>
      </div>
      <button class="btn btn-green" style="width:100%; justify-content:center;" onclick="submitModalReviewSource()">💖 Gửi Nhận Xét</button>
    </div>
  </div>

  <!-- Modal: Tạo Nhóm Mới -->
  <div id="modal-create-team" style="display:none; position:fixed; inset:0; background:rgba(0,0,0,0.65); z-index:99999; justify-content:center; align-items:center;">
    <div style="background:var(--card-bg); border:1px solid var(--card-border); border-radius:12px; width:480px; max-width:90vw; padding:22px; box-shadow:0 8px 32px rgba(0,0,0,0.5);">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
        <h3 style="font-size:17px; font-weight:700; color:var(--purple);">👥 Tạo Không Gian Nhóm Mới (Teams)</h3>
        <button onclick="hideCreateTeamModal()" style="background:none; border:none; color:var(--text-muted); font-size:18px; cursor:pointer;">✕</button>
      </div>
      <div style="margin-bottom:10px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Tên Nhóm:</label>
        <input type="text" id="new-team-name" placeholder="vd: Nhóm Học tập Toán 12A2, Ban Pháp chế..." style="width:100%;" />
      </div>
      <div style="margin-bottom:10px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Môn học / Chuyên môn:</label>
        <input type="text" id="new-team-subject" placeholder="vd: Toán học, Pháp luật, Y tế..." value="Toán học" style="width:100%;" />
      </div>
      <div style="margin-bottom:10px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Tên Trưởng Nhóm:</label>
        <input type="text" id="new-team-author" placeholder="vd: Thầy Hùng, Bạn Nam..." value="Lớp trưởng" style="width:100%;" />
      </div>
      <div style="margin-bottom:14px;">
        <label style="font-size:13px; font-weight:700; display:block; margin-bottom:4px;">Mô tả Nhóm:</label>
        <textarea id="new-team-desc" rows="2" style="width:100%; resize:none;" placeholder="Mục đích nhóm cùng đối chiếu thông tin...">Cùng chia sẻ và xác minh kiến thức chuẩn môn học.</textarea>
      </div>
      <button class="btn btn-purple" style="width:100%; justify-content:center;" onclick="confirmCreateTeam()">✅ Tạo Nhóm & Lấy Mã Mời</button>
    </div>
  </div>

  <script>
    const API_BASE = "http://localhost:8000";
    let currentLogData = null;
    let allTeamsCache = {};
    let activeTeamId = "TEAM-TOAN-12";
    let targetModalDomain = "";

    function switchTab(tabId) {
      document.querySelectorAll(".tab-content").forEach(el => el.classList.remove("active"));
      document.querySelectorAll("nav.nav-tabs button").forEach(el => el.classList.remove("active"));
      document.getElementById("tab-" + tabId).classList.add("active");
      const btns = document.querySelectorAll("nav.nav-tabs button");
      if (tabId === 'inspector') btns[0].classList.add("active");
      if (tabId === 'discussions') { btns[1].classList.add("active"); loadCommunityDiscussions(); }
      if (tabId === 'teams') { btns[2].classList.add("active"); loadTeamsData(); }
    }

    // --- TAB 1: INSPECTOR ---
    async function loadInspectionData() {
      const logIdInput = document.getElementById("insp-log-id").value.trim();
      const url = logIdInput ? `${API_BASE}/verification-details?log_id=${encodeURIComponent(logIdInput)}` : `${API_BASE}/verification-details`;
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error("Không thể tải chi tiết kiểm chứng");
        const data = await res.json();
        currentLogData = data;
        renderInspector(data);
      } catch (err) {
        document.getElementById("insp-expl").innerText = "Lỗi kết nối Local Edge Node hoặc chưa có log kiểm chứng nào.";
      }
    }

    function renderInspector(data) {
      if (!data || !data.verdict) return;
      const verdict = data.verdict;
      const conf = Math.round(data.confidence_percent ?? 0);
      const isHall = verdict === "CONFIRMED_FALSE";
      const isTrue = verdict === "CONFIRMED_TRUE";
      const isInsuf = verdict === "INSUFFICIENT_EVIDENCE" || verdict === "OUT_OF_SCOPE";

      const banner = document.getElementById("insp-banner");
      const icon = document.getElementById("insp-icon");
      const verdictEl = document.getElementById("insp-verdict");
      const explEl = document.getElementById("insp-expl");
      const fillEl = document.getElementById("insp-gauge-fill");
      const valEl = document.getElementById("insp-gauge-value");
      const calloutEl = document.getElementById("insp-callout");

      if (isTrue) {
        banner.style.background = "rgba(166,227,161,0.15)";
        banner.style.borderColor = "var(--green)";
        icon.innerText = "✅";
        verdictEl.innerText = "CHÍNH XÁC (CONFIRMED_TRUE)";
        verdictEl.style.color = "var(--green)";
        fillEl.style.background = "var(--green)";
        valEl.style.color = "var(--green)";
        calloutEl.style.display = "none";
      } else if (isHall) {
        banner.style.background = "rgba(243,139,168,0.15)";
        banner.style.borderColor = "var(--red)";
        icon.innerText = "⚠️";
        verdictEl.innerText = "PHÁT HIỆN HALLUCINATION (CONFIRMED_FALSE)";
        verdictEl.style.color = "var(--red)";
        fillEl.style.background = "var(--red)";
        valEl.style.color = "var(--red)";
        calloutEl.style.display = "none";
      } else {
        banner.style.background = "rgba(203,166,247,0.15)";
        banner.style.borderColor = "var(--purple)";
        icon.innerText = "?";
        verdictEl.innerText = "CHƯA ĐỦ CĂN CỨ (INSUFFICIENT_EVIDENCE)";
        verdictEl.style.color = "var(--purple)";
        fillEl.style.background = "var(--purple)";
        valEl.style.color = "var(--purple)";
        calloutEl.style.display = "block";
      }

      explEl.innerText = data.explanation || "Không có giải thích bổ sung.";
      fillEl.style.width = conf + "%";
      valEl.innerText = conf + "%";

      // Hiển thị Hướng 5 (Minimum-Edit Span Repair 3 tầng) + Hướng 1 (SW-FActScore) trên Dashboard Tab Lớn
      const decomp = data.vn_hierarchical_decomposition || {};
      const repair = data.minimum_edit_repair || decomp.minimum_edit_repair || null;
      const swScore = data.sw_factscore_percent ?? decomp.sw_factscore_percent;
      const compStatus = data.compound_factuality_status || decomp.compound_factuality_status;
      const compStatusVn = data.compound_factuality_status_vn || decomp.compound_factuality_status_vn;
      const props = decomp.proposition_analyses || decomp.propositions || [];
      const dashCalloutParts = [];

      if (repair && repair.has_repair) {
        const quotes = (repair.tier1_verbatim_quotes || []).map(q => {
          const originBadge = `${q.origin || q.source_label || "Nguồn chuẩn"} (${q.tier_badge || "Tier " + (q.tier || 1)})`;
          const snippet = q.verbatim_1_2_sentences || q.verbatim_quote || "";
          const linkHtml = q.url ? ` <a href="${q.url}" target="_blank" style="color:var(--primary);">[Mở nguồn gốc ↗]</a>` : "";
          return `<div style="margin-top:6px; padding:8px 10px; background:#11111b; border-left:3px solid var(--primary); border-radius:4px;">
            <div style="color:var(--primary); font-weight:700; margin-bottom:2px;">📖 Trích nguyên văn (1–2 câu) từ ${originBadge}:${linkHtml}</div>
            <div style="font-style:italic; color:#bac2de;">"${snippet}"</div>
          </div>`;
        }).join("");

        dashCalloutParts.push(`
          <div style="margin-bottom:8px;">
            <div style="font-weight:700; color:var(--yellow); margin-bottom:6px; border-bottom:1px dashed #45475a; padding-bottom:4px;">
              ${repair.source_attribution_header || "📌 Đề xuất sửa lỗi trực tiếp căn cứ theo nguồn chính thống"}
            </div>
            <div style="margin-bottom:6px;">
              ✏️ <b>Sửa trực tiếp trên câu (Minimum-Edit Span Repair):</b><br>
              <span style="display:inline-block; margin-top:4px; padding:6px 10px; background:#11111b; border-radius:6px; border:1px solid #313244;">${repair.inline_diff_html || repair.repaired_claim_text}</span>
            </div>
            <div style="color:var(--green); margin-bottom:4px;">
              ✅ <b>Câu sau khi chuẩn hóa:</b> ${repair.repaired_claim_text || ""}
            </div>
            ${quotes}
          </div>
        `);
      }

      if (swScore != null && props.length >= 1 && (compStatus === "HALF_TRUTH_PARTIAL_HALLUCINATION" || props.length > 1)) {
        const propHtml = props.map((p, i) => {
          const badge = p.proposition_verdict === "FALSE"
            ? `<span style="color:var(--red); font-weight:700;">❌ Ảo giác</span>`
            : `<span style="color:var(--green); font-weight:700;">✅ Đúng</span>`;
          return `<div style="margin-top:4px;"><b>Mệnh đề #${i + 1}</b> [ω=${Number(p.salience_weight || 1.0).toFixed(1)}] ${badge}: ${p.proposition || p.proposition_text || ""}</div>`;
        }).join("");
        dashCalloutParts.push(`
          <div style="margin-top:6px; padding:8px 10px; background:#11111b; border-radius:6px; border:1px solid #313244;">
            <div style="display:flex; justify-content:space-between; font-weight:700; color:var(--yellow);">
              <span>🧩 ${compStatusVn || compStatus}</span>
              <span style="color:var(--primary);">SW-FActScore: ${Number(swScore).toFixed(1)}%</span>
            </div>
            ${propHtml}
          </div>
        `);
      }

      if (dashCalloutParts.length > 0) {
        calloutEl.innerHTML = dashCalloutParts.join("");
        calloutEl.style.borderLeftColor = isHall ? "var(--red)" : "var(--yellow)";
        calloutEl.style.background = isHall ? "rgba(243,139,168,0.12)" : "rgba(249,226,175,0.12)";
        calloutEl.style.display = "block";
      }

      document.getElementById("insp-response-text").innerText = data.response_text || data.claim || data.text || "Nội dung kiểm chứng";
      document.getElementById("insp-domain-badge").innerText = "Lĩnh vực: " + (data.domain || "news");

      // Pairwise Graph
      const pw = data.pairwise_summary;
      const pwCountEl = document.getElementById("insp-pairwise-count");
      const pwListEl = document.getElementById("insp-pairwise-list");
      if (pw && pw.pair_details && pw.pair_details.length > 0) {
        const totalPairs = pw.num_pairs_checked || pw.pair_details.length;
        pwCountEl.innerText = `${totalPairs} cặp bằng chứng đã đối chiếu`;
        const logParam = data.log_id ? `?log_id=${encodeURIComponent(data.log_id)}&t=${Date.now()}` : `?t=${Date.now()}`;
        const imgUrl = `${API_BASE}/pairwise-graph.png${logParam}`;
        const REL_VN = {
          CORROBORATING_EXACT: "✅ Khớp số liệu tuyệt đối",
          CORROBORATING_ROUNDING_TOLERANCE: "≈ Khớp dung sai làm tròn (<0.15%)",
          CORROBORATING_STANCE: "🤝 Đồng thuận chiều hướng",
          SAME_NEWSROOM_SYNDICATION: "🏢 Cùng tòa soạn (Đã gộp độc lập biên tập)",
          CONFLICTING_STANCE: "⚡ Mâu thuẫn chéo (Khác số liệu/thời điểm)",
        };
        let pwHtml = `
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              ${pw.corroborating_exact_pairs ? `<span class="badge badge-true">✅ Khớp số tuyệt đối: ${pw.corroborating_exact_pairs} cặp</span>` : ""}
              ${pw.corroborating_rounding_pairs ? `<span class="badge" style="background:rgba(148,226,213,0.2); color:#94e2d5; border:1px solid #94e2d5;">≈ Khớp làm tròn: ${pw.corroborating_rounding_pairs} cặp</span>` : ""}
              ${pw.same_newsroom_pairs ? `<span class="badge" style="background:rgba(249,226,175,0.18); color:var(--yellow); border:1px solid var(--yellow);">🏢 Gộp cùng tòa soạn: ${pw.same_newsroom_pairs} cặp</span>` : ""}
              ${pw.conflicting_pairs ? `<span class="badge badge-false">⚡ Mâu thuẫn chéo: ${pw.conflicting_pairs} cặp</span>` : ""}
              ${(pw.base_CS != null && pw.propagated_CS != null && Math.abs(pw.propagated_CS - pw.base_CS) > 1e-3) ? `<span class="badge" style="background:rgba(203,166,247,0.2); color:var(--purple); border:1px solid var(--purple);">🚀 Lan truyền KGAT (Hướng 2): CS ${Number(pw.base_CS).toFixed(2)} → ${Number(pw.propagated_CS).toFixed(2)}</span>` : ""}
              ${(data.conformal_guarantee && data.conformal_guarantee.target_coverage_percent != null) ? `<span class="badge badge-true" title="${data.conformal_guarantee.theoretical_guarantee || ""}">🛡️ Conformal 1-α=${data.conformal_guarantee.target_coverage_percent}% (q̂=${Number(data.conformal_guarantee.q_hat).toFixed(3)})</span>` : ""}
            </div>
            <a href="${imgUrl}" download="kgat_pairwise_graph.png" class="btn btn-green" style="text-decoration:none; font-size:12.5px; padding:6px 12px;">
              📥 Tải Ảnh Biểu Đồ PNG (Chuẩn Luận Văn)
            </a>
          </div>
          <div style="background:#ffffff; border-radius:10px; padding:10px; margin-bottom:12px; text-align:center; border:1px solid #45475a;">
            <img src="${imgUrl}" alt="KGAT Pairwise Evidence Graph" style="max-width:100%; height:auto; border-radius:6px;" />
          </div>
          <details style="cursor:pointer; background:#11111b; padding:10px 14px; border-radius:8px; border:1px solid #313244;">
            <summary style="font-weight:700; color:var(--primary); font-size:13.5px;">📋 Xem Bảng Gom Cụm Các Cặp Tòa Soạn (${pw.pair_details.length} nhóm quan hệ)</summary>
            <ul style="padding-left:18px; margin-top:8px;">`;
        for (const p of pw.pair_details) {
          const cnt = p.pair_count && p.pair_count > 1 ? ` <b>(${p.pair_count} cặp bài)</b>` : "";
          const dtDays = p.time_delta_hours != null
            ? (p.time_delta_hours >= 48 ? `Δt=${Math.round(p.time_delta_hours / 24)} ngày` : `Δt=${p.time_delta_hours}h`)
            : "";
          pwHtml += `<li style="margin-bottom:5px;"><b>${p.pair}</b>${cnt}: ${REL_VN[p.relation] || p.relation} ${dtDays ? `(${dtDays})` : ""}</li>`;
        }
        pwHtml += "</ul></details>";
        pwListEl.innerHTML = pwHtml;
      } else {
        pwCountEl.innerText = "0 cặp";
        pwListEl.innerHTML = "<span style='color:var(--text-muted);'>Chưa đủ số nguồn độc lập để dựng đồ thị so khớp cặp (cần ít nhất 2 nguồn đạt ngưỡng).</span>";
      }

      // Sources Table
      const tbody = document.getElementById("insp-sources-tbody");
      const candidates = data.candidates_checked || data.sources || [];
      if (candidates.length === 0) {
        tbody.innerHTML = `<tr><td colspan="5" style="text-align:center; color:var(--text-muted); padding:16px;">Không có ứng viên nào đạt ngưỡng hoặc không tìm thấy nguồn phù hợp.</td></tr>`;
        return;
      }
      let html = "";
      for (const c of candidates) {
        const dom = c.domain || (c.url ? new URL(c.url).hostname : "nguồn nội bộ");
        const sim = c.similarity_percent ?? c.match_percent ?? 0;
        let pass = c.passed_threshold ? `<span class="badge badge-true">✅ Đạt</span>` : `<span class="badge badge-false">❌ Chưa đạt</span>`;
        if (c.blocked_by_user) {
          pass = `<span class="badge badge-false">🚫 Đã chặn</span>`;
        } else if (c.legal_mismatch || c.commodity_mismatch) {
          pass = `<span class="badge badge-false">❌ Lệch chủ đề</span>`;
        } else if (c.superseded || c.nli_label === "SUPERSEDED") {
          pass = `<span class="badge badge-warn">⏳ Bài cũ (Đã loại)</span>`;
        } else if (c.is_draft_only && !c.passed_threshold) {
          pass = `<span class="badge badge-warn">📝 Bản dự thảo cũ</span>`;
        } else if (!c.passed_threshold && c.nli_label === "NEUTRAL") {
          pass = `<span class="badge" style="background:#313244; color:var(--text-muted);">⚪ Trung lập</span>`;
        } else if (c.passed_threshold && c.nli_label === "CONTRADICTION") {
          pass = `<span class="badge badge-warn">⚠️ Bác bỏ</span>`;
        }
        const tier = c.tier != null ? `Tier ${c.tier}` : "Tier 2";
        const snippet = (c.text || c.snippet || "").slice(0, 160);
        const pubDate = c.published_at ? `<div style="font-size:11px; color:var(--text-muted); margin-top:2px;">📅 ${String(c.published_at).slice(0, 10)}</div>` : "";
        const link = c.url ? `<a href="${c.url}" target="_blank" style="color:var(--primary); text-decoration:none; font-weight:700;">${dom} ↗</a>${pubDate}` : `<b>${dom}</b>${pubDate}`;

        html += `<tr>
          <td>${link}</td>
          <td><span class="badge" style="background:#313244; color:var(--text);">${tier}</span></td>
          <td>${pass} <b>${sim}%</b></td>
          <td style="font-size:13px; color:var(--text-muted); line-height:1.4;">${snippet}</td>
          <td>
            <button class="btn btn-secondary" style="font-size:11.5px; padding:3px 7px;" onclick="openReviewModalFor('${dom}')">💬 Khen Nguồn</button>
          </td>
        </tr>`;
      }
      tbody.innerHTML = html;
    }

    // --- TAB 2: DISCUSSIONS ---
    async function loadCommunityDiscussions() {
      const container = document.getElementById("disc-reviews-container");
      try {
        const res = await fetch(`${API_BASE}/trust-sources/feedback`);
        if (!res.ok) throw new Error("Lỗi tải đánh giá");
        const data = await res.json();
        const allFb = data.all_feedbacks || {};
        const entries = Object.entries(allFb);
        if (entries.length === 0) {
          container.innerHTML = `<p style="color:var(--text-muted);">Chưa có nguồn nào được đánh giá. Hãy là người đầu tiên khen nguồn uy tín nhé!</p>`;
          return;
        }
        let html = "";
        for (const [dom, info] of entries) {
          const up = info.upvotes || 0;
          const tags = (info.tags || ["#Chung"]).map(t => `<span class="badge" style="background:#313244; color:var(--primary); margin-right:4px;">${t}</span>`).join("");
          const reviews = info.reviews || [];
          html += `<div style="background:#11111b; border:1px solid var(--card-border); border-radius:10px; padding:14px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
              <div>
                <b style="font-size:16px; color:#fff;">${dom}</b>
                <span style="margin-left:8px;">${tags}</span>
              </div>
              <span class="badge badge-true">👍 ${up} Lượt khen</span>
            </div>`;
          if (reviews.length === 0) {
            html += `<p style="font-size:12.5px; color:var(--text-muted); italic;">Chưa có bình luận chi tiết.</p>`;
          } else {
            for (const r of reviews.slice(0, 4)) {
              html += `<div class="review-bubble">
                <div class="review-meta">
                  <b>${r.author || "Người dùng"}</b>
                  <span>${r.date || ""} · ${"⭐".repeat(r.rating || 5)}</span>
                </div>
                <div style="font-size:13.5px;">${r.comment}</div>
              </div>`;
            }
          }
          html += `</div>`;
        }
        container.innerHTML = html;
      } catch (err) {
        container.innerHTML = `<p style="color:var(--red);">Không thể kết nối đến máy chủ để tải đánh giá.</p>`;
      }
    }

    async function submitDiscussionReview() {
      const domain = document.getElementById("disc-domain").value.trim();
      const tag = document.getElementById("disc-tag").value.trim();
      const rating = parseInt(document.getElementById("disc-rating").value, 10);
      const comment = document.getElementById("disc-comment").value.trim();
      const author = document.getElementById("disc-author").value.trim();

      if (!domain || !domain.includes(".")) {
        alert("Vui lòng nhập tên miền hợp lệ (vd: toanmath.com)!");
        return;
      }
      try {
        const res = await fetch(`${API_BASE}/trust-sources/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ domain, rating, tag, comment, author })
        });
        if (res.ok) {
          alert(`Đã lưu đánh giá cho nguồn ${domain} (+1 Uy tín Bayes C3)!`);
          document.getElementById("disc-domain").value = "";
          loadCommunityDiscussions();
        } else {
          alert("Lỗi khi gửi đánh giá.");
        }
      } catch (err) {
        alert("Lỗi kết nối khi gửi đánh giá.");
      }
    }

    // Modal Review nhanh
    function openReviewModalFor(dom) {
      targetModalDomain = dom;
      document.getElementById("modal-rev-domain-title").innerText = dom;
      document.getElementById("modal-review-source").style.display = "flex";
    }
    function closeModalReviewSource() {
      document.getElementById("modal-review-source").style.display = "none";
    }
    async function submitModalReviewSource() {
      const tag = document.getElementById("modal-rev-tag").value.trim();
      const rating = parseInt(document.getElementById("modal-rev-rating").value, 10);
      const comment = document.getElementById("modal-rev-comment").value.trim();
      try {
        const res = await fetch(`${API_BASE}/trust-sources/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ domain: targetModalDomain, rating, tag, comment, author: "Thành viên kiểm chứng" })
        });
        if (res.ok) {
          alert(`Đã gửi đánh giá cho ${targetModalDomain}!`);
          closeModalReviewSource();
        }
      } catch (_) {}
    }

    // --- TAB 3: TEAMS ---
    async function loadTeamsData() {
      try {
        const res = await fetch(`${API_BASE}/teams`);
        if (!res.ok) throw new Error("Lỗi tải danh sách nhóm");
        const data = await res.json();
        allTeamsCache = data.teams || {};
        renderTeamsSidebar();
        renderActiveTeam();
      } catch (err) {
        document.getElementById("teams-list-box").innerText = "Lỗi kết nối máy chủ để tải nhóm.";
      }
    }

    function renderTeamsSidebar() {
      const box = document.getElementById("teams-list-box");
      const list = Object.values(allTeamsCache);
      if (list.length === 0) {
        box.innerHTML = `<p style="font-size:12.5px; color:var(--text-muted);">Chưa có nhóm nào. Hãy bấm "Tạo Nhóm" để bắt đầu!</p>`;
        return;
      }
      let html = "";
      for (const t of list) {
        const isAct = t.team_id === activeTeamId ? "active" : "";
        html += `<div class="team-item ${isAct}" onclick="selectTeam('${t.team_id}')">
          <h4>${t.team_name}</h4>
          <p>${t.subject} · ${t.members ? t.members.length : 1} thành viên</p>
        </div>`;
      }
      box.innerHTML = html;
    }

    function selectTeam(teamId) {
      activeTeamId = teamId;
      renderTeamsSidebar();
      renderActiveTeam();
    }

    function renderActiveTeam() {
      const t = allTeamsCache[activeTeamId];
      if (!t) return;
      document.getElementById("team-header-name").innerText = t.team_name;
      document.getElementById("team-header-meta").innerText = `Môn: ${t.subject} | Tạo bởi: ${t.author} (${t.created_at || ""})`;
      document.getElementById("team-header-code").innerText = t.team_id;
      document.getElementById("team-desc-text").innerText = t.description || "Không có mô tả";

      // Shared Claims
      const claimsContainer = document.getElementById("team-claims-container");
      const claims = t.shared_claims || [];
      document.getElementById("team-claims-count").innerText = `${claims.length} bài chia sẻ`;
      if (claims.length === 0) {
        claimsContainer.innerHTML = `<div style="background:#11111b; border-radius:8px; padding:16px; text-align:center; color:var(--text-muted); font-size:13.5px;">
          Chưa có bài kiểm chứng nào được chia sẻ trong nhóm. Hãy bôi đen câu trả lời AI trên ChatGPT và chọn "Chia sẻ vào Nhóm" nhé!
        </div>`;
        return;
      }
      let html = "";
      for (const c of claims) {
        const isTrue = c.verdict === "CONFIRMED_TRUE";
        const isHall = c.verdict === "CONFIRMED_FALSE";
        const vBadge = isTrue ? `<span class="badge badge-true">✅ Chính xác (${c.confidence_percent}%)</span>`
          : isHall ? `<span class="badge badge-false">⚠️ Hallucination (${c.confidence_percent}%)</span>`
          : `<span class="badge badge-insufficient">? Chưa đủ căn cứ</span>`;

        html += `<div style="background:#11111b; border:1px solid var(--card-border); border-radius:10px; padding:14px; margin-bottom:14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <div>
              <b>${c.author || "Thành viên"}</b> đã kiểm chứng:
              <span style="font-size:12px; color:var(--text-muted); margin-left:6px;">${c.date || ""}</span>
            </div>
            <div>${vBadge}</div>
          </div>
          <div style="background:#181825; padding:10px 12px; border-radius:6px; font-size:14px; margin-bottom:8px; line-height:1.45;">
            ${c.claim_text}
          </div>
          ${c.notes ? `<div style="font-size:13px; color:var(--yellow); margin-bottom:8px;">📌 <i>Ghi chú: ${c.notes}</i></div>` : ""}`;

        // Comments thread
        const comms = c.comments || [];
        if (comms.length > 0) {
          html += `<div style="margin-top:8px; padding-left:12px; border-left:2px solid #45475a;">`;
          for (const cm of comms) {
            html += `<div style="font-size:13px; margin-bottom:4px;"><b>${cm.author}</b>: ${cm.comment} <span style="font-size:11px; color:var(--text-muted);">(${cm.date})</span></div>`;
          }
          html += `</div>`;
        }
        // Input comment nhanh
        html += `<div style="display:flex; gap:6px; margin-top:8px;">
          <input type="text" id="comm-input-${c.id}" placeholder="Viết phản hồi cho bài này..." style="flex:1; font-size:12.5px; padding:6px 8px;" />
          <button class="btn btn-secondary" style="font-size:12px; padding:4px 10px;" onclick="sendTeamComment('${c.id}')">Gửi</button>
        </div>`;

        html += `</div>`;
      }
      claimsContainer.innerHTML = html;
    }

    async function sendTeamComment(claimId) {
      const input = document.getElementById("comm-input-" + claimId);
      const text = input ? input.value.trim() : "";
      if (!text) return;
      try {
        const res = await fetch(`${API_BASE}/teams/comment`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            team_id: activeTeamId,
            claim_id: claimId,
            author: "Tôi",
            comment: text
          })
        });
        if (res.ok) {
          loadTeamsData();
        }
      } catch (_) {}
    }

    async function syncActiveTeamProfile() {
      try {
        const res = await fetch(`${API_BASE}/teams/sync-sources`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ team_id: activeTeamId, merge_mode: "merge" })
        });
        if (res.ok) {
          const d = await res.json();
          alert(`Đã nạp ${d.total_imported} nguồn tin cậy của nhóm ${d.pack_name} vào máy cá nhân của bạn!`);
        }
      } catch (err) {
        alert("Lỗi khi đồng bộ nguồn.");
      }
    }

    // Modal Create Team
    function showCreateTeamModal() { document.getElementById("modal-create-team").style.display = "flex"; }
    function hideCreateTeamModal() { document.getElementById("modal-create-team").style.display = "none"; }
    async function confirmCreateTeam() {
      const name = document.getElementById("new-team-name").value.trim();
      const subject = document.getElementById("new-team-subject").value.trim();
      const author = document.getElementById("new-team-author").value.trim();
      const desc = document.getElementById("new-team-desc").value.trim();
      if (!name) { alert("Vui lòng nhập tên nhóm!"); return; }

      try {
        const res = await fetch(`${API_BASE}/teams/create`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ team_name: name, subject, author, description: desc })
        });
        if (res.ok) {
          const t = await res.json();
          alert(`Đã tạo nhóm thành công! Mã mời nhóm của bạn là: ${t.team.team_id}`);
          hideCreateTeamModal();
          activeTeamId = t.team.team_id;
          loadTeamsData();
        }
      } catch (_) {}
    }

    async function joinTeamByCode() {
      const code = document.getElementById("join-team-code").value.trim();
      if (!code) { alert("Vui lòng nhập mã nhóm!"); return; }
      try {
        const res = await fetch(`${API_BASE}/teams/join`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ team_id: code, member_name: "Thành viên mới" })
        });
        if (res.ok) {
          alert("Tham gia nhóm thành công!");
          activeTeamId = code.toUpperCase();
          document.getElementById("join-team-code").value = "";
          loadTeamsData();
        } else {
          alert("Không tìm thấy nhóm với mã này.");
        }
      } catch (_) {}
    }

    // Khởi động
    document.addEventListener("DOMContentLoaded", () => {
      const urlParams = new URLSearchParams(window.location.search);
      const logIdParam = urlParams.get("log_id");
      if (logIdParam) {
        document.getElementById("insp-log-id").value = logIdParam;
      }
      loadInspectionData();
    });
  </script>
</body>
</html>
"""

