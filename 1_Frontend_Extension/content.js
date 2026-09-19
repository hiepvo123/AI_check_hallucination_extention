// ============================================================
// C-FedRAG Chrome Extension - Content Script v2.1
// Tích hợp: Domain Router (TSCV/CGV) + NLI Detection + RAG Augmentation Display
// ============================================================

const LOCAL_API = "http://localhost:8000";
let currentLogId   = "";
let currentIsHall  = false;   // dùng trong sendFeedback
let isChecking     = false;

const DOMAIN_LABELS = {
    news: "🗞️ Tin tức (TSCV)",
    textbook: "📘 Kiến thức textbook (CGV)",
    other: "🗂️ Khác (RAG chung)",
};

const VERDICT_UI = {
    CONFIRMED_TRUE:        { icon: "✅", title: "ĐÃ XÁC MINH — AN TOÀN",   color: "#4caf50" },
    CONFIRMED_FALSE:       { icon: "⚠️", title: "HALLUCINATION DETECTED", color: "#ff4a4a" },
    CONTESTED:              { icon: "⚡", title: "NGUỒN MÂU THUẪN NHAU",   color: "#ff9800" },
    INSUFFICIENT_EVIDENCE: { icon: "❓", title: "CHƯA ĐỦ CĂN CỨ",          color: "#89b4fa" },
    OUT_OF_SCOPE:           { icon: "📭", title: "NGOÀI PHẠM VI DỮ LIỆU",  color: "#a6adc8" },
};

// ============================================================
// 1. INJECT UI VÀO TRANG
// ============================================================

function createUI() {
    // Nút Check
    const btn = document.createElement("button");
    btn.id = "cfedrag-btn";
    btn.innerHTML = "🕵️ Check Hallucination";
    document.body.appendChild(btn);

    // Panel kết quả
    const panel = document.createElement("div");
    panel.id = "cfedrag-panel";
    panel.style.display = "none";
    panel.innerHTML = `
        <div class="panel-header">
            <span id="panel-icon">⚠️</span>
            <span id="panel-title">HALLUCINATION DETECTED</span>
            <button id="btn-close-panel">✕</button>
        </div>

        <div class="panel-body">
            <span id="domain-badge" class="domain-badge" style="display:none"></span>

            <div class="score-bar-wrap">
                <label id="score-label">Độ chắc chắn</label>
                <div class="score-bar">
                    <div id="score-fill" class="score-fill"></div>
                </div>
                <span id="score-text">0%</span>
            </div>

            <p id="panel-msg"></p>

            <!-- Workflow: các bước đã chạy để ra kết quả (domain router -> retrieve -> NLI -> decide) -->
            <div id="workflow-section" style="display:none">
                <div class="rag-header">🔎 Workflow đã chạy</div>
                <ol id="workflow-steps"></ol>
                <div id="sources-block" style="display:none">
                    <div class="rag-header" style="margin-top:8px">✅ Nguồn đã dùng để kết luận</div>
                    <ul id="sources-list"></ul>
                </div>
                <div id="candidates-block" style="display:none">
                    <div class="rag-header" style="margin-top:8px">📊 Đối chiếu chi tiết (tất cả ứng viên)</div>
                    <ul id="candidates-list"></ul>
                </div>
            </div>

            <!-- HITL: Uncertainty badge (Active Learning) -->
            <div id="uncertainty-badge" style="display:none; background:#ff9800; color:#fff;
                 padding:5px 10px; border-radius:6px; margin:8px 0; font-size:12px;">
                ⚡ Model không chắc — feedback của bạn rất có giá trị!
            </div>

            <!-- Feedback buttons — luôn hiện để thu thập cả true/false negative -->
            <div id="feedback-section" class="feedback-row" style="display:none">
                <span style="font-size:11px; color:#aaa; width:100%; margin-bottom:4px;">
                    Kết quả phát hiện có đúng không?
                </span>
                <button id="btn-correct" class="btn-green">✅ Đúng</button>
                <button id="btn-wrong" class="btn-orange">❌ Sai</button>
            </div>

            <div id="thanks-msg" style="display:none; color:#4caf50; margin-top:10px; font-size:12px;">
                🙏 Cảm ơn! Dữ liệu đang vào luồng Federated Learning.
            </div>
        </div>
    `;
    document.body.appendChild(panel);

    bindEvents(btn, panel);
}

// ============================================================
// 2. BIND EVENTS
// ============================================================

function bindEvents(btn, panel) {
    btn.addEventListener("click", handleCheck);

    document.getElementById("btn-close-panel")
        .addEventListener("click", () => { panel.style.display = "none"; });

    document.getElementById("btn-correct")
        .addEventListener("click", () => sendFeedback(true));

    document.getElementById("btn-wrong")
        .addEventListener("click", () => sendFeedback(false));
}

// ============================================================
// 3. MAIN CHECK LOGIC
// ============================================================

async function handleCheck() {
    if (isChecking) return;

    const selectedText = window.getSelection().toString().trim();
    if (!selectedText) {
        showToast("Vui lòng bôi đen câu trả lời của AI trước!");
        return;
    }

    // Thử lấy câu hỏi: dựa vào DOM của ChatGPT (selector tùy version)
    const promptEl = document.querySelector(
        "[data-message-author-role='user'] p, .text-base p"
    );
    const prompt = promptEl ? promptEl.innerText.trim() : "Người dùng hỏi về thông tin này";

    isChecking = true;
    const btn = document.getElementById("cfedrag-btn");
    btn.innerHTML = "⏳ Checking...";
    btn.disabled = true;

    try {
        // v2: đi qua domain_router (TSCV cho tin tức / CGV cho textbook / RAG cũ cho domain khác)
        const res = await fetch(`${LOCAL_API}/check-text-v2`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt, response: selectedText })
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const result = await res.json();
        currentLogId = result.log_id;
        renderResult(result);

    } catch (err) {
        console.error("[C-FedRAG]", err);
        showToast("❌ Không kết nối được Local API (localhost:8000). Đảm bảo local_agent.py đang chạy!");
    } finally {
        isChecking = false;
        btn.innerHTML = "🕵️ Check Hallucination";
        btn.disabled = false;
    }
}

// ============================================================
// 4. RENDER KẾT QUẢ (v2 — domain + verdict + workflow + sources)
// ============================================================

function renderResult(result) {
    const panel   = document.getElementById("cfedrag-panel");
    const domain  = result.domain || "other";
    const verdict = result.verdict || "INSUFFICIENT_EVIDENCE";
    const conf    = result.confidence_percent ?? 0;
    const ui      = VERDICT_UI[verdict] || VERDICT_UI.INSUFFICIENT_EVIDENCE;

    // Verdict CONFIRMED_FALSE ~ tương đương "hallucination" của hệ cũ — dùng để map feedback
    // 4 loại (true_positive/false_positive/true_negative/false_negative) ở bước sendFeedback().
    // Các verdict khác (CONTESTED/INSUFFICIENT_EVIDENCE/OUT_OF_SCOPE) coi là "chưa khẳng định sai".
    const isHall = verdict === "CONFIRMED_FALSE";
    currentIsHall = isHall;

    // --- Domain badge ---
    const badge = document.getElementById("domain-badge");
    badge.innerText = DOMAIN_LABELS[domain] || domain;
    badge.style.display = "inline-block";

    // --- Score bar (confidence_percent, không còn là contradiction_score) ---
    const pct = Math.round(conf);
    document.getElementById("score-label").innerText =
        verdict === "INSUFFICIENT_EVIDENCE" || verdict === "OUT_OF_SCOPE"
            ? "Độ chắc chắn (chưa đủ căn cứ nên = 0%)"
            : "Độ chắc chắn";
    document.getElementById("score-fill").style.width = pct + "%";
    document.getElementById("score-fill").style.background = ui.color;
    document.getElementById("score-text").innerText = pct + "%";
    document.getElementById("score-text").style.color = ui.color;

    // --- Title + icon theo verdict ---
    document.getElementById("panel-icon").innerText = ui.icon;
    document.getElementById("panel-title").innerText = ui.title;
    document.getElementById("panel-title").style.color = ui.color;

    document.getElementById("panel-msg").innerText =
        `Domain: ${domain} | Verdict: ${verdict}\n${result.explanation || ""}`;

    // --- Workflow: hiển thị các bước đã chạy (domain router -> retrieve -> NLI -> decide) ---
    const steps = document.getElementById("workflow-steps");
    const sourcesList = document.getElementById("sources-list");
    steps.innerHTML = "";
    sourcesList.innerHTML = "";

    const stepTexts = [
        `🔀 Phân loại domain: <b>${DOMAIN_LABELS[domain] || domain}</b>`,
        (result.num_sources_checked ?? 0) > 0
            ? `🔍 Đã kiểm tra <b>${result.num_sources_checked}</b> nguồn`
            : `🔍 Không tìm thấy nguồn phù hợp trong kho dữ liệu`,
        `⚖️ Đối chiếu NLI + luật quyết định (${domain === "news" ? "TSCV — đồng thuận đa nguồn" : domain === "textbook" ? "CGV — thẩm quyền theo tier" : "RAG chung"})`,
        `${ui.icon} Kết luận: <b>${verdict}</b> — ${pct}%`,
    ];
    for (const t of stepTexts) {
        const li = document.createElement("li");
        li.className = "workflow-step";
        li.innerHTML = t;
        steps.appendChild(li);
    }

    const ORIGIN_LABELS = {
        textbook_corpus: "📚 Kho nội bộ",
        textbook_search_live: "🌐 Tìm trực tuyến (dự phòng)",
        news_search: "🌐 Tìm trực tuyến",
    };
    const sources = result.sources || [];
    for (const s of sources) {
        const li = document.createElement("li");
        li.className = "source-item";
        const tierBadge = s.tier != null ? `<span class="tier-badge">Tier ${s.tier}</span>` : "";
        const label = s.nli_label ? `<span class="nli-badge">${s.nli_label}</span>` : "";
        const originBadge = s.origin && ORIGIN_LABELS[s.origin]
            ? `<span class="nli-badge">${ORIGIN_LABELS[s.origin]}</span>` : "";
        const origin = s.textbook_name ? s.textbook_name : (s.url ? s.url : "nguồn nội bộ");
        const linkOrText = s.url
            ? `<a href="${s.url}" target="_blank" rel="noopener">${origin}</a>`
            : `<span>${origin}</span>`;
        li.innerHTML = `${tierBadge}${label}${originBadge} ${linkOrText}<br><span class="source-snippet">${(s.text || "").slice(0, 140)}</span>`;
        sourcesList.appendChild(li);
    }
    document.getElementById("sources-block").style.display = sources.length ? "block" : "none";

    // --- Đối chiếu chi tiết: TẤT CẢ ứng viên đã tra (kể cả không đạt ngưỡng) + % khớp ---
    // Trả lời câu hỏi "đã check nguồn nào, khớp bao nhiêu %" ngay cả khi verdict là
    // OUT_OF_SCOPE / INSUFFICIENT_EVIDENCE (lúc đó "sources" ở trên rỗng, nhưng vẫn có ứng viên).
    const candidatesList = document.getElementById("candidates-list");
    candidatesList.innerHTML = "";
    const candidates = result.candidates_checked || [];
    for (const c of candidates) {
        const li = document.createElement("li");
        li.className = "source-item";
        const pct = c.similarity_percent ?? c.match_percent ?? 0;
        const passed = c.passed_threshold;
        const passBadge = passed
            ? `<span class="nli-badge" style="color:#a6e3a1">✅ đạt ngưỡng</span>`
            : `<span class="nli-badge" style="color:#f38ba8">❌ chưa đạt ngưỡng</span>`;
        const tierBadge = c.tier != null ? `<span class="tier-badge">Tier ${c.tier}</span>` : "";
        const nliBadge = c.nli_label ? `<span class="nli-badge">${c.nli_label}</span>` : "";
        const originBadge = c.origin && ORIGIN_LABELS[c.origin]
            ? `<span class="nli-badge">${ORIGIN_LABELS[c.origin]}</span>` : "";
        const origin = c.textbook_name || c.url || c.domain || "nguồn nội bộ";
        li.innerHTML = `${tierBadge}${nliBadge}${originBadge}${passBadge} <b>${pct}% khớp</b> — ${origin}` +
            `<br><span class="source-snippet">${(c.text || "").slice(0, 140)}</span>`;
        candidatesList.appendChild(li);
    }
    document.getElementById("candidates-block").style.display = candidates.length ? "block" : "none";

    document.getElementById("workflow-section").style.display = "block";

    // HITL: Uncertainty badge — chỉ còn ý nghĩa rõ với domain "other" (giữ nguyên field cũ nếu có)
    const uBadge = document.getElementById("uncertainty-badge");
    uBadge.style.display = (result.confidence_level === "uncertain") ? "block" : "none";

    // HITL: Feedback buttons — luôn hiện, đổi label tùy ngữ cảnh
    document.getElementById("btn-correct").innerText =
        isHall ? "✅ Đúng (AI đang bịa)" : "✅ Đúng (kết luận hợp lý)";
    document.getElementById("btn-wrong").innerText =
        isHall ? "❌ Sai (AI thật ra đúng)" : "❌ Sai (thật ra AI bịa)";

    document.getElementById("feedback-section").style.display = "flex";
    document.getElementById("thanks-msg").style.display = "none";

    panel.style.display = "block";
}

// ============================================================
// 5. FEEDBACK
// ============================================================

async function sendFeedback(isCorrect) {
    // Map (isCorrect, isHall) → 4 feedback types (confusion matrix)
    // true_positive  → model nói hall, user xác nhận ✅
    // false_positive → model nói hall, user bảo sai ❌  (correction!)
    // true_negative  → model nói safe, user xác nhận ✅
    // false_negative → model nói safe, user bảo sai ❌  (correction!)
    let feedbackType;
    if (currentIsHall) {
        feedbackType = isCorrect ? "true_positive" : "false_positive";
    } else {
        feedbackType = isCorrect ? "true_negative" : "false_negative";
    }

    try {
        const resp = await fetch(`${LOCAL_API}/submit-feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ log_id: currentLogId, feedback: feedbackType })
        });
        const data = await resp.json();

        document.getElementById("feedback-section").style.display = "none";

        const thanksEl = document.getElementById("thanks-msg");
        if (data.training_triggered) {
            thanksEl.innerText = "🔥 Đủ dữ liệu — Training FL đang chạy nền!";
            thanksEl.style.color = "#ff9800";
        } else {
            const remaining = data.feedbacks_until_training ?? "?";
            thanksEl.innerText = `🙏 Cảm ơn! Còn ${remaining} feedback nữa để trigger training.`;
            thanksEl.style.color = "#4caf50";
        }
        thanksEl.style.display = "block";

    } catch (err) {
        console.error("[C-FedRAG] Feedback error:", err);
    }
}

// ============================================================
// 6. TOAST NOTIFICATION
// ============================================================

function showToast(msg) {
    let toast = document.getElementById("cfedrag-toast");
    if (!toast) {
        toast = document.createElement("div");
        toast.id = "cfedrag-toast";
        document.body.appendChild(toast);
    }
    toast.innerText = msg;
    toast.classList.add("show");
    setTimeout(() => toast.classList.remove("show"), 3500);
}

// ============================================================
// 8. MULTI-CLAIM CHECK (v2.2 — /check-claims, MỚI, không đụng UI ở trên)
// ============================================================
// Nút + panel HOÀN TOÀN RIÊNG so với mục 1-4: tách response thành nhiều
// atomic claim (nlp_engine/claim_extractor.py) trước khi domain-classify,
// mỗi claim ra 1 thẻ kết quả + feedback riêng, thay vì gộp cả đoạn bôi đen
// thành 1 verdict duy nhất như nút "🕵️ Check Hallucination" ở trên.
// KHÔNG sửa bất kỳ hàm/ID nào ở mục 1-6 — đúng nguyên tắc additive integration
// đã dùng xuyên suốt project (xem verify_v2_router.py).

let isCheckingMulti = false;

const ORIGIN_LABELS_MULTI = {
    textbook_corpus: "📚 Kho nội bộ",
    textbook_search_live: "🌐 Tìm trực tuyến (dự phòng)",
    news_search: "🌐 Tìm trực tuyến",
};

function createMultiClaimUI() {
    const btn = document.createElement("button");
    btn.id = "cfedrag-btn-multi";
    btn.innerHTML = "🔍 Check nhiều claim";
    document.body.appendChild(btn);

    const panel = document.createElement("div");
    panel.id = "cfedrag-panel-multi";
    panel.style.display = "none";
    panel.innerHTML = `
        <div class="panel-header">
            <span>🧩</span>
            <span id="panel-multi-title">KIỂM CHỨNG NHIỀU CLAIM</span>
            <button id="btn-close-panel-multi">✕</button>
        </div>
        <div class="panel-body">
            <p id="multi-summary" class="multi-summary"></p>
            <div id="multi-claims-list"></div>
        </div>
    `;
    document.body.appendChild(panel);

    btn.addEventListener("click", handleCheckClaims);
    document.getElementById("btn-close-panel-multi")
        .addEventListener("click", () => { panel.style.display = "none"; });
}

async function handleCheckClaims() {
    if (isCheckingMulti) return;

    const selectedText = window.getSelection().toString().trim();
    if (!selectedText) {
        showToast("Vui lòng bôi đen đoạn văn bản cần kiểm tra trước!");
        return;
    }

    const promptEl = document.querySelector(
        "[data-message-author-role='user'] p, .text-base p"
    );
    const prompt = promptEl ? promptEl.innerText.trim() : "Người dùng hỏi về thông tin này";

    isCheckingMulti = true;
    const btn = document.getElementById("cfedrag-btn-multi");
    btn.innerHTML = "⏳ Đang tách & kiểm tra...";
    btn.disabled = true;

    try {
        // Endpoint MỚI /check-claims: tách nhiều atomic claim trước khi domain-classify,
        // khác /check-text-v2 (coi cả đoạn bôi đen là 1 claim duy nhất).
        const res = await fetch(`${LOCAL_API}/check-claims`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt, response: selectedText })
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        renderMultiResult(data);

    } catch (err) {
        console.error("[C-FedRAG]", err);
        showToast("❌ Không gọi được /check-claims — kiểm tra local_agent.py đã có endpoint này chưa (khởi động lại sau khi thêm verify_v2_router.py mới)!");
    } finally {
        isCheckingMulti = false;
        btn.innerHTML = "🔍 Check nhiều claim";
        btn.disabled = false;
    }
}

function renderMultiResult(data) {
    const panel = document.getElementById("cfedrag-panel-multi");
    const summaryEl = document.getElementById("multi-summary");
    const listEl = document.getElementById("multi-claims-list");
    listEl.innerHTML = "";

    const claims = data.claims || [];
    if (claims.length === 0) {
        summaryEl.innerText = data.message ||
            "Không tìm thấy phát biểu factual nào để kiểm chứng (toàn bộ là ý kiến/câu hỏi/quá ngắn).";
        panel.style.display = "block";
        return;
    }

    summaryEl.innerText =
        `Đã tách được ${claims.length} claim factual từ đoạn bôi đen — mỗi claim được kiểm chứng độc lập bên dưới.`;

    claims.forEach((c, idx) => {
        listEl.appendChild(buildClaimCard(c, idx));
    });

    panel.style.display = "block";
}

function buildClaimCard(c, idx) {
    const domain  = c.domain || "other";
    const verdict = c.verdict || "INSUFFICIENT_EVIDENCE";
    const conf    = c.confidence_percent ?? 0;
    const ui      = VERDICT_UI[verdict] || VERDICT_UI.INSUFFICIENT_EVIDENCE;
    const isHall  = verdict === "CONFIRMED_FALSE";
    const pct     = Math.round(conf);

    const card = document.createElement("div");
    card.className = "claim-card";

    // Header: số thứ tự + domain badge + verdict
    const header = document.createElement("div");
    header.className = "claim-card-header";
    header.innerHTML = `
        <span class="claim-card-idx">#${idx + 1}</span>
        <span class="domain-badge">${DOMAIN_LABELS[domain] || domain}</span>
        <span class="claim-card-verdict" style="color:${ui.color}">${ui.icon} ${ui.title}</span>
    `;
    card.appendChild(header);

    // Nguyên văn claim đã tách
    const claimTextEl = document.createElement("p");
    claimTextEl.className = "claim-card-text";
    claimTextEl.innerText = c.claim_text || "";
    card.appendChild(claimTextEl);

    // Cảnh báo tách claim (vd: câu được gộp với câu trước vì có đại từ mơ hồ)
    if (c.standalone === false && (c.extraction_warnings || []).length) {
        const warn = document.createElement("p");
        warn.className = "claim-card-warning";
        warn.innerText = "⚠ " + c.extraction_warnings.join(" ");
        card.appendChild(warn);
    }

    // Score bar
    const scoreWrap = document.createElement("div");
    scoreWrap.className = "score-bar-wrap";
    scoreWrap.innerHTML = `
        <div class="score-bar"><div class="score-fill" style="width:${pct}%; background:${ui.color}"></div></div>
        <span style="color:${ui.color}; font-weight:700; margin-left:8px;">${pct}%</span>
    `;
    card.appendChild(scoreWrap);

    // Workflow steps (rút gọn, cùng ngôn ngữ với panel đơn ở mục 4)
    const steps = document.createElement("ol");
    steps.className = "";
    const stepTexts = [
        `🔀 Domain: <b>${DOMAIN_LABELS[domain] || domain}</b>`,
        (c.num_sources_checked ?? 0) > 0
            ? `🔍 Đã kiểm tra <b>${c.num_sources_checked}</b> nguồn`
            : `🔍 Không tìm thấy nguồn phù hợp`,
        `⚖️ ${domain === "news" ? "TSCV — đồng thuận đa nguồn" : domain === "textbook" ? "CGV — thẩm quyền theo tier" : "RAG chung"}`,
        `${ui.icon} <b>${verdict}</b> — ${pct}%`,
    ];
    for (const t of stepTexts) {
        const li = document.createElement("li");
        li.className = "workflow-step";
        li.innerHTML = t;
        steps.appendChild(li);
    }
    card.appendChild(steps);

    // Nguồn đã dùng
    const sources = c.sources || [];
    if (sources.length) {
        const sourcesList = document.createElement("ul");
        sourcesList.className = "claim-card-sources";
        for (const s of sources) {
            const li = document.createElement("li");
            li.className = "source-item";
            const tierBadge = s.tier != null ? `<span class="tier-badge">Tier ${s.tier}</span>` : "";
            const label = s.nli_label ? `<span class="nli-badge">${s.nli_label}</span>` : "";
            const originBadge = s.origin && ORIGIN_LABELS_MULTI[s.origin]
                ? `<span class="nli-badge">${ORIGIN_LABELS_MULTI[s.origin]}</span>` : "";
            const origin = s.textbook_name ? s.textbook_name : (s.url ? s.url : "nguồn nội bộ");
            const linkOrText = s.url
                ? `<a href="${s.url}" target="_blank" rel="noopener">${origin}</a>`
                : `<span>${origin}</span>`;
            li.innerHTML = `${tierBadge}${label}${originBadge} ${linkOrText}<br><span class="source-snippet">${(s.text || "").slice(0, 140)}</span>`;
            sourcesList.appendChild(li);
        }
        card.appendChild(sourcesList);
    }

    // Feedback riêng cho từng claim (log_id riêng — xem verify_v2_router.py::check_claims)
    const feedbackRow = document.createElement("div");
    feedbackRow.className = "feedback-row";

    const btnCorrect = document.createElement("button");
    btnCorrect.className = "btn-green";
    btnCorrect.innerText = isHall ? "✅ Đúng (AI đang bịa)" : "✅ Đúng (kết luận hợp lý)";

    const btnWrong = document.createElement("button");
    btnWrong.className = "btn-orange";
    btnWrong.innerText = isHall ? "❌ Sai (AI thật ra đúng)" : "❌ Sai (thật ra AI bịa)";

    const thanksEl = document.createElement("p");
    thanksEl.className = "claim-card-thanks";

    btnCorrect.addEventListener("click", () => sendFeedbackMulti(c.log_id, isHall, true, feedbackRow, thanksEl));
    btnWrong.addEventListener("click", () => sendFeedbackMulti(c.log_id, isHall, false, feedbackRow, thanksEl));

    feedbackRow.appendChild(btnCorrect);
    feedbackRow.appendChild(btnWrong);
    card.appendChild(feedbackRow);
    card.appendChild(thanksEl);

    return card;
}

async function sendFeedbackMulti(logId, isHall, isCorrect, feedbackRowEl, thanksEl) {
    // Y hệt logic sendFeedback() ở mục 5, chỉ khác: thao tác trên đúng card của
    // claim đó (feedbackRowEl/thanksEl truyền vào) thay vì #feedback-section/#thanks-msg
    // cố định — vì mỗi claim trong /check-claims có log_id riêng, cần feedback độc lập.
    let feedbackType;
    if (isHall) {
        feedbackType = isCorrect ? "true_positive" : "false_positive";
    } else {
        feedbackType = isCorrect ? "true_negative" : "false_negative";
    }

    try {
        const resp = await fetch(`${LOCAL_API}/submit-feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ log_id: logId, feedback: feedbackType })
        });
        const data = await resp.json();

        feedbackRowEl.style.display = "none";
        if (data.training_triggered) {
            thanksEl.innerText = "🔥 Đủ dữ liệu — Training FL đang chạy nền!";
            thanksEl.style.color = "#ff9800";
        } else {
            const remaining = data.feedbacks_until_training ?? "?";
            thanksEl.innerText = `🙏 Cảm ơn! Còn ${remaining} feedback nữa để trigger training.`;
            thanksEl.style.color = "#4caf50";
        }
        thanksEl.style.display = "block";

    } catch (err) {
        console.error("[C-FedRAG] Feedback error (multi):", err);
    }
}

// ============================================================
// 9. INIT
// ============================================================

createUI();
createMultiClaimUI();
