// ============================================================
// C-FedRAG Chrome Extension - Content Script v2.1
// Tích hợp: Domain Router (TSCV/CGV) + NLI Detection + RAG Augmentation Display
// ============================================================

const LOCAL_API = "http://localhost:8000";
const LOCAL_API_FALLBACK = "http://127.0.0.1:8000";
let currentLogId   = "";
let currentCheckResult = null;
let currentIsHall  = false;   // dùng trong sendFeedback
let isChecking     = false;

/**
 * Gọi Local API với cơ chế tự động vượt lỗi:
 *  1) Thử gọi trực tiếp http://localhost:8000 và http://127.0.0.1:8000 (nhanh nhất, hoạt động ngay cả khi chưa reload tab).
 *  2) Nếu bị Chrome Private Network Access (PNA) hoặc Content-Security-Policy (connect-src) của ChatGPT/Gemini chặn,
 *     tự động chuyển tiếp qua Background Service Worker (background.js).
 */
async function cfedragFetch(url, options = {}) {
    const pathPart = url
        .replace(/^https?:\/\/127\.0\.0\.1:8000/i, "")
        .replace(/^https?:\/\/localhost:8000/i, "");
    const candidateUrls = [
        `${LOCAL_API}${pathPart}`,
        `${LOCAL_API_FALLBACK}${pathPart}`,
    ];

    // 1. Thử direct fetch trước (localhost:8000 -> 127.0.0.1:8000)
    let lastError = null;
    for (const candidate of candidateUrls) {
        try {
            return await fetch(candidate, options);
        } catch (err) {
            lastError = err;
        }
    }

    // 2. Fallback qua Background Service Worker (background.js) nếu trang web chặn CSP / PNA
    if (typeof chrome !== "undefined" && chrome.runtime && typeof chrome.runtime.sendMessage === "function") {
        try {
            const bgResp = await new Promise((resolve, reject) => {
                chrome.runtime.sendMessage(
                    { type: "CFEDRAG_API_FETCH", url: `${LOCAL_API}${pathPart}`, options },
                    (response) => {
                        if (chrome.runtime.lastError) {
                            reject(new Error(chrome.runtime.lastError.message));
                        } else if (!response) {
                            reject(new Error("Empty background response"));
                        } else {
                            resolve(response);
                        }
                    }
                );
            });
            if (bgResp && bgResp.success) {
                return {
                    ok: Boolean(bgResp.ok),
                    status: bgResp.status || 200,
                    json: async () => bgResp.data,
                    text: async () => bgResp.text || "",
                };
            }
        } catch (bgErr) {
            lastError = bgErr;
        }
    }

    throw lastError || new Error("Cannot connect to Local Edge Node (localhost:8000 / 127.0.0.1:8000)");
}

const DOMAIN_LABELS = {
    news: "🗞️ Tin tức (TSCV)",
    textbook: "📘 Kiến thức textbook (CGV)",
    law: "⚖️ Pháp lý (TSCV-Law)",
    other: "🗂️ Khác (RAG chung)",
};

const VERDICT_UI = {
    CONFIRMED_TRUE:        { icon: "✅", title: "ĐÃ XÁC MINH — AN TOÀN",   color: "#4caf50" },
    CONFIRMED_FALSE:       { icon: "⚠️", title: "HALLUCINATION DETECTED", color: "#ff4a4a" },
    CONTESTED:              { icon: "⚡", title: "NGUỒN MÂU THUẪN NHAU",   color: "#ff9800" },
    INSUFFICIENT_EVIDENCE: { icon: "❓", title: "CHƯA ĐỦ CĂN CỨ",          color: "#89b4fa" },
    OUT_OF_SCOPE:           { icon: "📭", title: "NGOÀI PHẠM VI DỮ LIỆU",  color: "#a6adc8" },
};

function escapeHTML(str) {
    if (!str) return "";
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function extractTextWithMath(selection) {
    if (!selection || !selection.rangeCount) return "";
    
    const container = document.createElement("div");
    for (let i = 0; i < selection.rangeCount; i++) {
        container.appendChild(selection.getRangeAt(i).cloneContents());
    }
    
    // Xử lý toán học KaTeX (ChatGPT)
    const katexNodes = container.querySelectorAll('.katex');
    katexNodes.forEach(node => {
        const annotation = node.querySelector('annotation[encoding="application/x-tex"]');
        if (annotation) {
            const isDisplay = node.classList.contains('katex-display');
            const tex = annotation.textContent.trim();
            // Không dùng $, để nguyên chuỗi LaTeX cho hệ thống Symbolic xử lý dễ hơn
            const replacement = document.createTextNode(isDisplay ? `\n\n${tex}\n\n` : ` ${tex} `);
            node.parentNode.replaceChild(replacement, node);
        }
    });

    // Xử lý MathJax
    const mathjaxNodes = container.querySelectorAll('.MathJax');
    mathjaxNodes.forEach(node => {
        const texScript = node.querySelector('script[type^="math/tex"]');
        if (texScript) {
            const isDisplay = texScript.getAttribute("type").includes("mode=display");
            const tex = texScript.textContent.trim();
            const replacement = document.createTextNode(isDisplay ? `\n\n${tex}\n\n` : ` ${tex} `);
            node.parentNode.replaceChild(replacement, node);
        }
    });

    // Lấy innerText để giữ nguyên layout (xuống dòng)
    const hiddenDiv = document.createElement("div");
    hiddenDiv.style.position = "absolute";
    hiddenDiv.style.left = "-9999px";
    hiddenDiv.style.whiteSpace = "pre-wrap"; 
    hiddenDiv.appendChild(container);
    document.body.appendChild(hiddenDiv);
    
    const finalTxt = hiddenDiv.innerText;
    document.body.removeChild(hiddenDiv);
    
    return finalTxt;
}

// ============================================================
// 1. INJECT UI VÀO TRANG
// ============================================================

function createUI() {
    // Nút Check
    const btn = document.createElement("button");
    btn.id = "cfedrag-btn";
    btn.innerHTML = "🕵️ Check Hallucination";
    document.body.appendChild(btn);

    // Persona Selector & Domain Trust Settings (Floating on page)
    const personaContainer = document.createElement("div");
    personaContainer.id = "cfedrag-persona-container";
    personaContainer.style.position = "fixed";
    personaContainer.style.bottom = "124px"; // Ngay trên các nút check
    personaContainer.style.right = "24px";
    personaContainer.style.zIndex = "999999";
    personaContainer.style.display = "flex";
    personaContainer.style.gap = "8px";
    personaContainer.style.alignItems = "center";
    personaContainer.innerHTML = `
        <select id="cfedrag-persona-select" style="
            background: #1e1e2e; color: #cdd6f4; border: 1px solid #45475a; 
            border-radius: 8px; padding: 6px 10px; font-size: 12px; 
            outline: none; box-shadow: 0 4px 14px rgba(0,0,0,0.25); cursor: pointer;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;">
            <option value="auto">🤖 Persona: Tự động (Auto)</option>
            <option value="news">📰 Persona: Phụ huynh (Chỉ Tin tức)</option>
            <option value="textbook">🎓 Persona: Học sinh (Chỉ SGK)</option>
            <option value="law">⚖️ Persona: Chuyên viên Pháp lý (Luật/Chính phủ)</option>
        </select>
        <button id="cfedrag-btn-trust-settings" title="Cài đặt nguồn tin cậy & Tôn giáo/Tín ngưỡng cá nhân" style="
            background: #1e1e2e; color: #fab387; border: 1px solid #fab387;
            border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 700;
            cursor: pointer; box-shadow: 0 4px 14px rgba(0,0,0,0.25);
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            display: flex; align-items: center; gap: 4px; transition: all 0.2s;">
            ⚙️ Chỉnh Nguồn Tín Nhiệm
        </button>
    `;
    document.body.appendChild(personaContainer);

    // Trust Settings Modal (Tùy chỉnh Nguồn & Tín ngưỡng cá nhân trực tiếp trên trang)
    const trustModal = document.createElement("div");
    trustModal.id = "cfedrag-trust-modal";
    trustModal.style.position = "fixed";
    trustModal.style.bottom = "80px";
    trustModal.style.right = "24px";
    trustModal.style.width = "380px";
    trustModal.style.maxHeight = "80vh";
    trustModal.style.overflowY = "auto";
    trustModal.style.background = "#1e1e2e";
    trustModal.style.color = "#cdd6f4";
    trustModal.style.border = "1px solid #fab387";
    trustModal.style.borderRadius = "14px";
    trustModal.style.boxShadow = "0 12px 40px rgba(0,0,0,0.65)";
    trustModal.style.padding = "16px";
    trustModal.style.zIndex = "1000000";
    trustModal.style.fontFamily = "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    trustModal.style.fontSize = "13px";
    trustModal.style.display = "none";
    trustModal.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #313244; padding-bottom:8px; margin-bottom:10px;">
            <div style="font-weight:800; font-size:13px; color:#fab387; display:flex; align-items:center; gap:6px;">
                <span>⚙️ TÙY CHỈNH NGUỒN & TÍN NGƯỠNG</span>
            </div>
            <button id="cfedrag-btn-close-trust" style="background:none; border:none; color:#a6adc8; cursor:pointer; font-size:16px;">✕</button>
        </div>
        <div style="font-size:11.5px; color:#a6adc8; margin-bottom:12px; line-height:1.4;">
            💡 <b>Quyền tín nhiệm cá nhân:</b> Bạn toàn quyền chọn cơ quan, giáo phận, tôn giáo hoặc tờ báo mà mình tin tưởng làm <b>Tier 1/2/3</b> hoặc <b>Chặn (Tier 0)</b>. Hệ thống vẫn gợi ý mặc định nhưng ưu tiên theo đức tin của bạn.
        </div>

        <!-- 1. Preset -->
        <div style="background:#181825; border:1px solid #313244; border-radius:8px; padding:10px; margin-bottom:12px;">
            <div style="font-weight:700; font-size:12px; color:#89b4fa; margin-bottom:6px;">1. Chọn nhanh Bộ Gợi ý (Preset)</div>
            <div style="display:flex; gap:6px;">
                <select id="cfedrag-preset-select" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 8px; font-size:11.5px; outline:none;">
                    <option value="default">🌟 Gợi ý Mặc định Chuẩn (Chính phủ & Báo lớn)</option>
                    <option value="catholic_community">⛪ Cộng đồng Công giáo (Vatican News, HĐGMVN)</option>
                    <option value="buddhist_community">☸️ Cộng đồng Phật giáo (GHPGVN, Giác Ngộ)</option>
                    <option value="intl_health_parent">🌍 Phụ huynh Quốc tế (WHO, UNICEF, CDC)</option>
                    <option value="strict_legal_tier1">⚖️ Khắt khe Pháp lý (Chỉ Cổng VBPL & Công báo)</option>
                    <option value="faith_community_priority">⛪☸️ Tín ngưỡng & Tôn giáo Tổng hợp</option>
                    <option value="mainstream_press">📰 Tập trung Báo chí Chính thống</option>
                </select>
                <button id="cfedrag-btn-apply-preset" style="background:#89b4fa; color:#11111b; border:none; border-radius:6px; padding:5px 10px; font-size:11.5px; font-weight:700; cursor:pointer;">Áp dụng</button>
            </div>
        </div>

        <!-- 2. Thêm / Sửa Domain -->
        <div style="background:#181825; border:1px solid #313244; border-radius:8px; padding:10px; margin-bottom:12px;">
            <div style="font-weight:700; font-size:12px; color:#a6e3a1; margin-bottom:6px;">2. Thêm / Đổi Tier Domain Bất kỳ</div>
            <div style="font-size: 11px; color: #a6adc8; margin-bottom: 4px;">
                💡 Gợi ý nhanh (chọn để tự điền):
            </div>
            <select id="cfedrag-suggested-domain-select" style="width:100%; box-sizing:border-box; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 8px; font-size:11.5px; margin-bottom:6px; outline:none;">
                <option value="">-- Chọn nguồn gợi ý hoặc tự nhập bên dưới --</option>
                <option value="vaticannews.va|news|1">vaticannews.va (Vatican News - Công giáo)</option>
                <option value="hdgmvietnam.com|news|1">hdgmvietnam.com (HĐ Giám mục VN - Công giáo)</option>
                <option value="cgvdt.vn|news|2">cgvdt.vn (Báo Công giáo & Dân tộc)</option>
                <option value="phatgiao.org.vn|news|1">phatgiao.org.vn (Cổng TT Phật giáo GHPGVN)</option>
                <option value="giacngo.vn|news|1">giacngo.vn (Báo Giác Ngộ - Phật giáo)</option>
                <option value="btgcp.gov.vn|law|1">btgcp.gov.vn (Ban Tôn giáo Chính phủ - Law)</option>
                <option value="who.int|news|1">who.int (Tổ chức Y tế Thế giới WHO)</option>
                <option value="unicef.org|news|1">unicef.org (Quỹ Nhi đồng LHQ UNICEF)</option>
                <option value="vnexpress.net|news|1">vnexpress.net (Nâng lên Tier 1)</option>
                <option value="tuoitre.vn|news|1">tuoitre.vn (Nâng lên Tier 1)</option>
            </select>
            <input id="cfedrag-custom-domain-input" type="text" placeholder="vd: plo.vn, vietnamnet.vn, conggiaovietnam.net..." style="width:100%; box-sizing:border-box; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:6px 8px; font-size:12px; margin-bottom:6px; outline:none;" />
            <div style="display:flex; gap:6px; margin-bottom:8px;">
                <select id="cfedrag-custom-scope-select" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 6px; font-size:11.5px; outline:none;">
                    <option value="news">Tin tức Phụ huynh / Xã hội</option>
                    <option value="law">Pháp luật & Quy định</option>
                </select>
                <select id="cfedrag-custom-tier-select" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 6px; font-size:11.5px; outline:none;">
                    <option value="1">Tier 1 — Tuyệt đối tin (w=1.0)</option>
                    <option value="2">Tier 2 — Uy tín cao (w=0.6)</option>
                    <option value="3">Tier 3 — Nguồn dự phòng (w=0.2)</option>
                    <option value="0">Tier 0 — Chặn nguồn (w=0.0)</option>
                </select>
            </div>
            <button id="cfedrag-btn-save-domain" style="width:100%; background:#a6e3a1; color:#11111b; border:none; border-radius:6px; padding:6px 10px; font-size:12px; font-weight:700; cursor:pointer;">➕ Lưu Nguồn Tùy Chỉnh</button>
        </div>

        <!-- 3. Gói Nguồn Lớp Học (Chia sẻ Offline Môn Học) -->
        <div style="background:#181825; border:1px solid #313244; border-radius:8px; padding:10px; margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <div style="font-weight:700; font-size:12px; color:#cba6f7;">3. 🎒 Gói Nguồn Nhóm Lớp (Offline Trust Pack)</div>
            </div>
            <div style="font-size:11px; color:#a6adc8; margin-bottom:6px;">
                Thầy cô hoặc lớp trưởng tạo gói nguồn chuẩn môn học để chia sẻ offline cho các bạn:
            </div>
            <div style="display:flex; gap:6px; margin-bottom:6px;">
                <select id="cfedrag-classroom-pack-select" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 6px; font-size:11.5px; outline:none;">
                    <option value="pack_toan_thpt">📐 Toán THPT (SGK KNTT, Cánh Diều, ToanMath...)</option>
                    <option value="pack_gdcd_phapluat">⚖️ GDCD & Pháp luật (Cổng VBPL, Thư viện PL...)</option>
                    <option value="pack_y_te_phuhuynh">🏥 Y tế Học đường (WHO, UNICEF, Bộ Y tế...)</option>
                </select>
                <button id="cfedrag-btn-apply-pack" style="background:#cba6f7; color:#11111b; border:none; border-radius:6px; padding:5px 10px; font-size:11.5px; font-weight:700; cursor:pointer;">Nạp Gói</button>
            </div>
            <div style="display:flex; gap:6px;">
                <button id="cfedrag-btn-export-pack" style="flex:1; background:#313244; color:#89b4fa; border:1px solid #89b4fa; border-radius:6px; padding:4px 8px; font-size:11px; cursor:pointer;">📤 Xuất Gói (Copy JSON)</button>
                <button id="cfedrag-btn-toggle-import-pack" style="flex:1; background:#313244; color:#fab387; border:1px solid #fab387; border-radius:6px; padding:4px 8px; font-size:11px; cursor:pointer;">📥 Nhập Gói Offline</button>
            </div>
            <div id="cfedrag-import-pack-container" style="display:none; margin-top:8px;">
                <textarea id="cfedrag-import-pack-textarea" placeholder="Dán mã JSON gói nguồn nhận từ bạn bè/thầy cô vào đây..." style="width:100%; box-sizing:border-box; height:60px; background:#11111b; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; font-size:10.5px; padding:6px; font-family:monospace; outline:none; resize:none;"></textarea>
                <button id="cfedrag-btn-confirm-import-pack" style="width:100%; margin-top:4px; background:#fab387; color:#11111b; border:none; border-radius:6px; padding:5px 8px; font-size:11.5px; font-weight:700; cursor:pointer;">✅ Nhập Gói Này Vào Máy</button>
            </div>
        </div>

        <!-- 4. Đánh giá / Feedback Nguồn ("Nguồn này tốt nè!") -->
        <div style="background:#181825; border:1px solid #313244; border-radius:8px; padding:10px; margin-bottom:12px;">
            <div style="font-weight:700; font-size:12px; color:#f38ba8; margin-bottom:6px;">4. ⭐ Đánh Giá Nguồn ("Nguồn này tốt nè!")</div>
            <div style="font-size:11px; color:#a6adc8; margin-bottom:6px;">
                Thấy nguồn nào uy tín, giải thích hay? Hãy đánh giá để củng cố độ tin cậy cộng đồng (C3 Bayes):
            </div>
            <div style="display:flex; gap:6px; margin-bottom:6px;">
                <input id="cfedrag-fb-domain-input" type="text" placeholder="Tên miền (vd: toanmath.com)..." style="flex:1.4; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 8px; font-size:11.5px; outline:none;" />
                <input id="cfedrag-fb-tag-input" type="text" placeholder="Tag (#Toan12, #GDCD...)" value="#Toan12" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 8px; font-size:11.5px; outline:none;" />
            </div>
            <input id="cfedrag-fb-comment-input" type="text" placeholder="Lời khen (vd: Nguồn này chuẩn bài thi thử tốt nghiệp!)..." value="Nguồn này chuẩn và giải thích rất hay nè!" style="width:100%; box-sizing:border-box; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:5px 8px; font-size:11.5px; margin-bottom:6px; outline:none;" />
            <button id="cfedrag-btn-submit-fb" style="width:100%; background:linear-gradient(90deg, #f38ba8, #eba0ac); color:#11111b; border:none; border-radius:6px; padding:6px 10px; font-size:12px; font-weight:700; cursor:pointer;">💖 Gửi Đánh Giá (+1 Uy Tín Cộng Đồng)</button>
            <div id="cfedrag-fb-latest-box" style="margin-top:6px; font-size:11px; color:#a6adc8; line-height:1.4;">
                Đang tải nhận xét cộng đồng...
            </div>
        </div>

        <!-- 5. Danh sách đang áp dụng -->
        <div style="background:#181825; border:1px solid #313244; border-radius:8px; padding:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <div style="font-weight:700; font-size:12px; color:#f9e2af;">5. Nguồn Tùy chỉnh Đang Bật</div>
                <button id="cfedrag-btn-reset-domains" style="background:none; border:1px solid #f38ba8; color:#f38ba8; border-radius:4px; padding:2px 6px; font-size:11px; cursor:pointer;">🔄 Đặt lại Mặc định</button>
            </div>
            <div id="cfedrag-custom-tier-list" style="max-height:140px; overflow-y:auto; font-size:11.5px; line-height:1.45; color:#cdd6f4;">
                Đang tải danh sách nguồn...
            </div>
        </div>
    `;
    document.body.appendChild(trustModal);

    const personaSelect = document.getElementById("cfedrag-persona-select");
    // Load from storage
    try {
        if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
            chrome.storage.local.get(["userProfile"], (res) => {
                if (res && res.userProfile) personaSelect.value = res.userProfile;
            });
        }
    } catch (_) {}
    // Save on change
    personaSelect.addEventListener("change", (e) => {
        try {
            if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
                chrome.storage.local.set({ userProfile: e.target.value });
            }
        } catch (_) {}
    });

    // Panel kết quả
    const panel = document.createElement("div");
    panel.id = "cfedrag-panel";
    panel.style.display = "none";
    panel.innerHTML = `
        <div class="panel-header" style="display:flex; align-items:center; justify-content:space-between; gap:8px; padding:12px 16px; border-bottom:1px solid #313244;">
            <div style="display:flex; align-items:center; gap:8px;">
                <span id="panel-icon" style="font-size:20px;">⚠️</span>
                <span id="panel-title" style="font-size:15.5px; font-weight:800; letter-spacing:.03em;">HALLUCINATION DETECTED</span>
            </div>
            <div style="display:flex; align-items:center; gap:6px; margin-left:auto;">
                <!-- Bộ điều chỉnh cỡ chữ trực tiếp -->
                <div style="display:flex; align-items:center; background:#11111b; border:1px solid #45475a; border-radius:6px; padding:1px 4px;">
                    <button id="btn-font-smaller" title="Giảm cỡ chữ" style="background:none; border:none; color:#a6adc8; font-size:12px; font-weight:bold; padding:2px 5px; cursor:pointer;">A-</button>
                    <span id="font-size-label" style="font-size:12px; color:#89b4fa; padding:0 3px; font-weight:700;">15px</span>
                    <button id="btn-font-bigger" title="Tăng cỡ chữ to hơn" style="background:none; border:none; color:#a6adc8; font-size:13px; font-weight:bold; padding:2px 5px; cursor:pointer;">A+</button>
                </div>
                <button id="btn-toggle-wide" title="Chuyển đổi giao diện Rộng (980px) / Chuẩn (650px)" style="background:#313244; color:#89b4fa; border:1px solid #45475a; border-radius:6px; font-size:12px; font-weight:700; padding:4px 9px; cursor:pointer;">↔️ Rộng</button>
                <button id="btn-open-dashboard" title="Mở Tab Dashboard riêng toàn màn hình font lớn, xem đầy đủ chi tiết" style="background:linear-gradient(135deg, #89b4fa, #b4befe); color:#11111b; border:none; border-radius:6px; font-size:12.5px; font-weight:800; padding:4px 10px; cursor:pointer; box-shadow:0 2px 8px rgba(137,180,250,0.35);">🖥️ Tab Lớn</button>
                <button id="btn-close-panel" title="Đóng bảng" style="background:none; border:none; color:#a6adc8; cursor:pointer; font-size:18px; padding:0 4px; line-height:1;">✕</button>
            </div>
        </div>

        <div class="panel-body" style="padding:14px 18px 18px;">
            <!-- Tùy chọn Tự động mở Tab Lớn khi Check -->
            <div style="display:flex; justify-content:space-between; align-items:center; background:rgba(137,180,250,0.08); border:1px solid rgba(137,180,250,0.2); border-radius:8px; padding:6px 12px; margin-bottom:10px; font-size:12.5px; color:#cdd6f4;">
                <label style="display:flex; align-items:center; gap:6px; cursor:pointer; margin:0;">
                    <input type="checkbox" id="cfedrag-cb-auto-open-tab" style="accent-color:#89b4fa; width:15px; height:15px; cursor:pointer;">
                    <span>🚀 <b>Tự động mở Tab Lớn (Toàn màn hình)</b> khi Check</span>
                </label>
                <span style="color:#a6adc8; font-size:11.5px;">(Khuyên dùng)</span>
            </div>

            <!-- Action bar: Teams & Open Full Dashboard -->
            <div style="display:flex; gap:8px; margin-bottom:10px;">
                <button id="btn-share-team-prompt" style="flex:1.2; background:rgba(203,166,247,0.15); color:#cba6f7; border:1px solid #cba6f7; border-radius:6px; font-size:12.5px; font-weight:700; padding:6px 10px; cursor:pointer;">👥 Chia sẻ vào Nhóm Teams</button>
                <button id="btn-open-team-hub" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; font-size:12.5px; font-weight:600; padding:6px 10px; cursor:pointer;">🎒 Mở Nhóm Lớp Học</button>
            </div>

            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <span id="domain-badge" class="domain-badge" style="display:none; font-size:13px; padding:3px 10px;"></span>
                <button id="btn-switch-atomic" title="Tách đoạn văn thành các mệnh đề nguyên tử (Atomic Claims) để chấm độc lập từng câu" style="background:#313244; color:#89b4fa; border:1px solid #45475a; border-radius:6px; font-size:12px; font-weight:600; padding:4px 10px; cursor:pointer;">🧩 Tách từng câu (Atomic)</button>
            </div>

            <!-- Chỉ báo Hồ sơ Nguồn Tín nhiệm Tùy chỉnh (Domain Trust Indicator) -->
            <div id="trust-profile-indicator" style="font-size:13px; color:#fab387; background:rgba(250,179,135,0.1); border:1px solid rgba(250,179,135,0.25); border-radius:8px; padding:7px 10px; margin-bottom:10px; display:flex; justify-content:space-between; align-items:center;">
                <span>⚙️ Nguồn tín nhiệm: <b id="trust-indicator-text">Tùy chỉnh cá nhân</b></span>
                <button id="cfedrag-link-open-trust" style="background:none; border:none; color:#89b4fa; text-decoration:underline; cursor:pointer; font-size:12.5px; font-weight:700; padding:0;">Đổi Tier nguồn ⚙️</button>
            </div>

            <div class="score-bar-wrap" style="margin-bottom:12px;">
                <label id="score-label" style="font-size:13px; margin-bottom:5px;">Độ chắc chắn</label>
                <div class="score-bar" style="height:10px;">
                    <div id="score-fill" class="score-fill"></div>
                </div>
                <span id="score-text" style="font-size:14px;">0%</span>
            </div>

            <!-- Hộp Đính Chính Nổi Bật (Correction / Lex Posterior Callout Card) -->
            <div id="correction-callout" style="display:none; background:rgba(243, 139, 168, 0.14); border-left:4px solid #f38ba8; color:#cdd6f4; padding:10px 12px; border-radius:8px; margin:10px 0; font-size:13.5px; line-height:1.5;"></div>

            <div id="panel-msg"></div>

            <!-- Workflow: các bước đã chạy để ra kết quả (domain router -> retrieve -> NLI -> decide) -->
            <div id="workflow-section" style="display:none">
                <div class="rag-header">🔎 Workflow đã chạy</div>
                <ol id="workflow-steps"></ol>

                <!-- Đồ thị Đối chiếu Cặp Bằng chứng (Pairwise Evidence Graph - KGAT) -->
                <div id="pairwise-block" style="display:none; margin-top:8px; background:#181825; border:1px solid #313244; border-radius:6px; padding:8px;">
                    <div class="rag-header" style="margin-top:0; color:#89b4fa;">🕸️ Đối chiếu Cặp Bằng chứng (Pairwise Evidence Graph)</div>
                    <div id="pairwise-summary-badges" style="font-size:11px; color:#bac2de; margin:4px 0 6px 0;"></div>
                    <ul id="pairwise-list" style="margin:0; padding-left:16px; font-size:11px; color:#a6adc8;"></ul>
                </div>

                <div id="sources-block" style="display:none">
                    <div class="rag-header" style="margin-top:8px">Nguồn đã đối chiếu</div>
                    <ul id="sources-list"></ul>
                </div>
                <div id="local-reference-links" hidden></div>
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

    // Modal đánh giá & bình luận nguồn chi tiết trong trang (Floating Source Review Dialog)
    const inPageReviewModal = document.createElement("div");
    inPageReviewModal.id = "cfedrag-review-modal";
    inPageReviewModal.style.position = "fixed";
    inPageReviewModal.style.inset = "0";
    inPageReviewModal.style.background = "rgba(0,0,0,0.65)";
    inPageReviewModal.style.zIndex = "1000002";
    inPageReviewModal.style.display = "none";
    inPageReviewModal.style.justifyContent = "center";
    inPageReviewModal.style.alignItems = "center";
    inPageReviewModal.innerHTML = `
        <div style="background:#1e1e2e; border:1px solid #313244; border-radius:12px; width:440px; max-width:92vw; padding:18px; box-shadow:0 8px 32px rgba(0,0,0,0.5); font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; color:#cdd6f4;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; border-bottom:1px solid #313244; padding-bottom:8px;">
                <div style="font-weight:800; font-size:14px; color:#89b4fa;">💬 BÌNH LUẬN NGUỒN: <span id="cfedrag-modal-rev-domain" style="color:#a6e3a1;"></span></div>
                <button id="cfedrag-btn-close-rev-modal" style="background:none; border:none; color:#a6adc8; cursor:pointer; font-size:16px;">✕</button>
            </div>
            <div id="cfedrag-rev-existing-list" style="max-height:120px; overflow-y:auto; font-size:11.5px; background:#11111b; border-radius:6px; padding:8px; margin-bottom:10px; line-height:1.4;">
                Đang tải các bình luận của cộng đồng...
            </div>
            <div style="font-size:11.5px; font-weight:700; color:#cba6f7; margin-bottom:4px;">Nhận xét / Đánh giá của bạn:</div>
            <div style="display:flex; gap:6px; margin-bottom:6px;">
                <select id="cfedrag-modal-rev-rating" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:4px 6px; font-size:11.5px; outline:none;">
                    <option value="5">⭐⭐⭐⭐⭐ Nguồn chuẩn (5/5)</option>
                    <option value="4">⭐⭐⭐⭐ Rất tốt (4/5)</option>
                    <option value="3">⭐⭐⭐ Tham khảo (3/5)</option>
                </select>
                <input id="cfedrag-modal-rev-tag" type="text" placeholder="#Tag (#Toan12, #GDCD...)" value="#TinCay" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:4px 6px; font-size:11.5px; outline:none;" />
            </div>
            <textarea id="cfedrag-modal-rev-comment" rows="2" placeholder="Nguồn này rất hay và chuẩn vì..." style="width:100%; box-sizing:border-box; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:6px 8px; font-size:12px; margin-bottom:8px; outline:none; resize:none;">Nguồn này cập nhật đúng giờ điều hành, giải thích rõ ràng và số liệu rất chuẩn!</textarea>
            <div style="display:flex; gap:6px;">
                <input id="cfedrag-modal-rev-author" type="text" placeholder="Tên / Biệt danh" value="Bạn học" style="width:120px; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:4px 6px; font-size:11.5px; outline:none;" />
                <button id="cfedrag-btn-submit-modal-rev" style="flex:1; background:#a6e3a1; color:#11111b; border:none; border-radius:6px; padding:6px 10px; font-size:12px; font-weight:700; cursor:pointer;">💖 Gửi Bình Luận Này</button>
            </div>
        </div>
    `;
    document.body.appendChild(inPageReviewModal);

    bindEvents(btn, panel);
}

// ============================================================
// 2. BIND EVENTS
// ============================================================

function formatInPageTierBadge(tier) {
    if (tier === 1) return `<span style="background:rgba(166,227,161,0.2); color:#a6e3a1; border:1px solid #a6e3a1; padding:1px 6px; border-radius:4px; font-size:10px; font-weight:700;">Tier 1 (1.0)</span>`;
    if (tier === 2) return `<span style="background:rgba(137,180,250,0.2); color:#89b4fa; border:1px solid #89b4fa; padding:1px 6px; border-radius:4px; font-size:10px; font-weight:700;">Tier 2 (0.6)</span>`;
    if (tier === 3) return `<span style="background:rgba(205,214,244,0.15); color:#cdd6f4; border:1px solid #6c7086; padding:1px 6px; border-radius:4px; font-size:10px;">Tier 3 (0.2)</span>`;
    return `<span style="background:rgba(243,139,168,0.2); color:#f38ba8; border:1px solid #f38ba8; padding:1px 6px; border-radius:4px; font-size:10px; font-weight:700;">Đã chặn (0.0)</span>`;
}

function renderInPageTrustOverrides(customOverrides, effective) {
    const container = document.getElementById("cfedrag-custom-tier-list");
    if (!container) return;

    const newsCustom = (customOverrides && customOverrides.news) || {};
    const lawCustom = (customOverrides && customOverrides.law) || {};
    const newsEntries = Object.entries(newsCustom);
    const lawEntries = Object.entries(lawCustom);

    const totalNews = effective && effective.news ? Object.keys(effective.news).length : 0;
    const totalLaw = effective && effective.law ? Object.keys(effective.law).length : 0;

    const indicatorText = document.getElementById("trust-indicator-text");
    if (newsEntries.length === 0 && lawEntries.length === 0) {
        if (indicatorText) indicatorText.innerText = "Mặc định gợi ý";
        container.innerHTML =
            `<div style="color:#a6e3a1; margin-bottom:4px;">✅ Đang dùng <b>Bộ Gợi ý Mặc định Chuẩn</b> (${totalNews} nguồn News/Parent, ${totalLaw} nguồn Law).</div>` +
            `<div style="color:#a6adc8; font-size:11px;">Bạn có thể nhập domain tổ chức, tôn giáo hoặc đổi Tier ở mục 2 bên trên.</div>`;
        return;
    }

    if (indicatorText) indicatorText.innerText = `Tùy chỉnh (${newsEntries.length + lawEntries.length} nguồn)`;
    let html = `<div style="margin-bottom:6px; color:#a6e3a1; font-weight:700;">Đang áp dụng ${newsEntries.length + lawEntries.length} nguồn tùy chỉnh:</div>`;
    for (const [dom, tier] of newsEntries) {
        html += `<div style="margin-bottom:4px; display:flex; justify-content:space-between; align-items:center;"><span>📰 [News] <b>${dom}</b></span> ${formatInPageTierBadge(tier)}</div>`;
    }
    for (const [dom, tier] of lawEntries) {
        html += `<div style="margin-bottom:4px; display:flex; justify-content:space-between; align-items:center;"><span>⚖️ [Law] <b>${dom}</b></span> ${formatInPageTierBadge(tier)}</div>`;
    }
    container.innerHTML = html;
}

async function fetchInPageTrustStats() {
    try {
        const resTrust = await cfedragFetch(`${LOCAL_API}/trust-sources`);
        if (resTrust.ok) {
            const trustData = await resTrust.json();
            renderInPageTrustOverrides(trustData.custom_overrides, trustData.effective);
        }
    } catch (err) {
        console.warn("Không kết nối được tới Local Edge Node để tải hồ sơ nguồn:", err);
    }
}

function setFloatingToolbarVisibility(visible) {
    const persona = document.getElementById("cfedrag-persona-container");
    const btnCheck = document.getElementById("cfedrag-btn");
    const btnMulti = document.getElementById("cfedrag-btn-multi");
    const disp = visible ? "flex" : "none";
    const btnDisp = visible ? "block" : "none";
    if (persona) persona.style.display = disp;
    if (btnCheck) btnCheck.style.display = btnDisp;
    if (btnMulti) btnMulti.style.display = btnDisp;
}

function bindEvents(btn, panel) {
    btn.addEventListener("click", handleCheck);

    document.getElementById("btn-close-panel")
        .addEventListener("click", () => {
            panel.style.display = "none";
            setFloatingToolbarVisibility(true);
        });

    // 1. Bộ điều chỉnh Cỡ Chữ (Font Zoomer)
    let currentFontSize = parseInt(localStorage.getItem("cfedrag_font_size") || "15", 10);
    const fontSizeLabel = document.getElementById("font-size-label");
    function applyFontSize(size) {
        currentFontSize = Math.max(12, Math.min(24, size));
        panel.style.fontSize = currentFontSize + "px";
        if (fontSizeLabel) fontSizeLabel.innerText = currentFontSize + "px";
        localStorage.setItem("cfedrag_font_size", currentFontSize.toString());
    }
    applyFontSize(currentFontSize);

    const btnFontSmaller = document.getElementById("btn-font-smaller");
    if (btnFontSmaller) {
        btnFontSmaller.addEventListener("click", () => applyFontSize(currentFontSize - 1));
    }
    const btnFontBigger = document.getElementById("btn-font-bigger");
    if (btnFontBigger) {
        btnFontBigger.addEventListener("click", () => applyFontSize(currentFontSize + 1));
    }

    // 2. Chuyển đổi Kích thước Khung: Chuẩn (650px) -> Rộng (980px) -> Cực Lớn (1220px)
    const btnToggleWide = document.getElementById("btn-toggle-wide");
    let panelMode = localStorage.getItem("cfedrag_panel_mode") || "normal";
    function applyPanelMode(mode) {
        panel.classList.remove("cfedrag-wide", "cfedrag-huge");
        panelMode = mode;
        localStorage.setItem("cfedrag_panel_mode", mode);
        if (mode === "wide") {
            panel.classList.add("cfedrag-wide");
            if (btnToggleWide) btnToggleWide.innerText = "↔️ Cực Rộng";
        } else if (mode === "huge") {
            panel.classList.add("cfedrag-huge");
            if (btnToggleWide) btnToggleWide.innerText = "◀️ Thu Về Chuẩn";
        } else {
            if (btnToggleWide) btnToggleWide.innerText = "↔️ Rộng (980px)";
        }
    }
    applyPanelMode(panelMode);

    if (btnToggleWide) {
        btnToggleWide.addEventListener("click", () => {
            if (panelMode === "normal") applyPanelMode("wide");
            else if (panelMode === "wide") applyPanelMode("huge");
            else applyPanelMode("normal");
        });
    }

    // 3. Tùy chọn Tự Động Mở Tab Lớn (Toàn Màn Hình) Khi Check
    const cbAutoOpen = document.getElementById("cfedrag-cb-auto-open-tab");
    if (cbAutoOpen) {
        cbAutoOpen.checked = localStorage.getItem("cfedrag_auto_open_tab") === "true";
        cbAutoOpen.addEventListener("change", (e) => {
            localStorage.setItem("cfedrag_auto_open_tab", e.target.checked ? "true" : "false");
            if (e.target.checked) {
                showToast("🚀 Đã BẬT: Từ giờ mỗi khi bấm Check sẽ tự động mở Tab Lớn toàn màn hình!");
            } else {
                showToast("ℹ️ Đã TẮT tự động mở tab.");
            }
        });
    }

    // Mở Tab Dashboard Độc lập (Toàn màn hình font to, rõ, đầy đủ công cụ)
    const btnOpenDash = document.getElementById("btn-open-dashboard");
    if (btnOpenDash) {
        btnOpenDash.addEventListener("click", () => {
            const url = `${LOCAL_API}/dashboard?log_id=${encodeURIComponent(currentLogId || "")}`;
            window.open(url, "_blank");
        });
    }

    // Mở Không Gian Nhóm (Teams Hub) trong Dashboard
    const btnOpenTeams = document.getElementById("btn-open-team-hub");
    if (btnOpenTeams) {
        btnOpenTeams.addEventListener("click", () => {
            window.open(`${LOCAL_API}/dashboard#teams`, "_blank");
        });
    }

    // Chia sẻ kết quả kiểm chứng hiện tại vào Nhóm Teams
    const btnShareTeam = document.getElementById("btn-share-team-prompt");
    if (btnShareTeam) {
        btnShareTeam.addEventListener("click", async () => {
            if (!currentCheckResult) {
                showToast("⚠️ Vui lòng bôi đen và bấm Check để có kết quả kiểm chứng trước khi chia sẻ!");
                return;
            }
            try {
                btnShareTeam.disabled = true;
                btnShareTeam.innerText = "⏳ Đang kết nối...";
                const res = await cfedragFetch(`${LOCAL_API}/teams`);
                if (!res.ok) throw new Error("HTTP error");
                const data = await res.json();
                const teams = data.teams || [];
                if (teams.length === 0) {
                    showToast("⚠️ Hiện chưa có nhóm nào. Vui lòng bấm 'Mở Nhóm Lớp Học' để tạo nhóm trước!");
                    return;
                }
                const teamOptions = teams.map((t, idx) => `${idx + 1}. [${t.team_id}] ${t.team_name} (${t.members ? t.members.length : 0} thành viên)`).join("\n");
                const choice = prompt(`Chọn số thứ tự nhóm để chia sẻ kết quả kiểm chứng:\n\n${teamOptions}\n\nNhập số (1-${teams.length}):`, "1");
                if (!choice) return;
                const chosenIdx = parseInt(choice, 10) - 1;
                if (isNaN(chosenIdx) || chosenIdx < 0 || chosenIdx >= teams.length) {
                    showToast("⚠️ Số lựa chọn không hợp lệ.");
                    return;
                }
                const targetTeam = teams[chosenIdx];
                const authorName = prompt(`Tên / Biệt danh của bạn trong nhóm "${targetTeam.team_name}":`, "Bạn học") || "Bạn học";
                const note = prompt("Lời nhắn / Ghi chú đối chiếu gửi nhóm:", "Mình vừa phát hiện AI nói điều này, mọi người cùng đối chiếu nhé!") || "";

                const sharePayload = {
                    team_id: targetTeam.team_id,
                    author: authorName,
                    claim_text: (currentCheckResult.claim || currentCheckResult.response || "").slice(0, 300),
                    verdict: currentCheckResult.verdict || "INSUFFICIENT_EVIDENCE",
                    confidence_percent: currentCheckResult.confidence_percent || 0,
                    domain: currentCheckResult.domain || "other",
                    notes: note
                };

                const shareRes = await cfedragFetch(`${LOCAL_API}/teams/share-claim`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(sharePayload)
                });
                if (shareRes.ok) {
                    showToast(`🎉 Đã chia sẻ thành công vào nhóm [${targetTeam.team_name}]!`);
                } else {
                    const err = await shareRes.json().catch(() => ({}));
                    showToast(`❌ Lỗi: ${err.detail || "Không thể chia sẻ vào nhóm."}`);
                }
            } catch (err) {
                showToast("❌ Không thể kết nối tới máy chủ nhóm Teams.");
            } finally {
                btnShareTeam.disabled = false;
                btnShareTeam.innerText = "👥 Chia sẻ vào Nhóm Teams";
            }
        });
    }

    // Xử lý Modal Bình luận Nguồn
    const revModal = document.getElementById("cfedrag-review-modal");
    const btnCloseRev = document.getElementById("cfedrag-btn-close-rev-modal");
    if (btnCloseRev && revModal) {
        btnCloseRev.addEventListener("click", () => {
            revModal.style.display = "none";
        });
    }

    const btnSubmitRevModal = document.getElementById("cfedrag-btn-submit-modal-rev");
    if (btnSubmitRevModal && revModal) {
        btnSubmitRevModal.addEventListener("click", async () => {
            const domain = revModal.getAttribute("data-active-domain") || "";
            if (!domain) return;
            const rating = parseInt(document.getElementById("cfedrag-modal-rev-rating").value, 10) || 5;
            const tag = (document.getElementById("cfedrag-modal-rev-tag").value || "#TinCay").trim();
            const comment = (document.getElementById("cfedrag-modal-rev-comment").value || "").trim();
            const author = (document.getElementById("cfedrag-modal-rev-author").value || "Bạn học").trim();

            if (!comment) {
                showToast("⚠️ Vui lòng viết một câu nhận xét ngắn!");
                return;
            }

            try {
                btnSubmitRevModal.disabled = true;
                btnSubmitRevModal.innerText = "⏳...";
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources/feedback`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ domain, rating, tag, comment, author })
                });
                if (res.ok) {
                    showToast(`💖 Đã gửi bình luận cho ${domain}! (+1 Uy tín cộng đồng)`);
                    openInPageReviewModal(domain);
                    setTimeout(() => { revModal.style.display = "none"; }, 1200);
                } else {
                    showToast("❌ Không thể lưu bình luận.");
                }
            } catch (_) {
                showToast("❌ Lỗi kết nối khi gửi bình luận.");
            } finally {
                btnSubmitRevModal.disabled = false;
                btnSubmitRevModal.innerText = "💖 Gửi Bình Luận Này";
            }
        });
    }

    const btnAtomic = document.getElementById("btn-switch-atomic");
    if (btnAtomic) {
        btnAtomic.addEventListener("click", () => {
            panel.style.display = "none";
            handleCheckClaims();
        });
    }

    document.getElementById("btn-correct")
        .addEventListener("click", () => sendFeedback(true));

    document.getElementById("btn-wrong")
        .addEventListener("click", () => sendFeedback(false));

    // Nút mở/đóng Modal Tùy chỉnh Nguồn & Tín ngưỡng
    const trustModal = document.getElementById("cfedrag-trust-modal");
    const btnTrustSettings = document.getElementById("cfedrag-btn-trust-settings");
    const btnCloseTrust = document.getElementById("cfedrag-btn-close-trust");
    const linkOpenTrust = document.getElementById("cfedrag-link-open-trust");

    function toggleTrustModal() {
        if (!trustModal) return;
        const isHidden = trustModal.style.display === "none";
        trustModal.style.display = isHidden ? "block" : "none";
        if (isHidden) fetchInPageTrustStats();
    }

    if (btnTrustSettings) btnTrustSettings.addEventListener("click", toggleTrustModal);
    if (btnCloseTrust) btnCloseTrust.addEventListener("click", () => { trustModal.style.display = "none"; });
    if (linkOpenTrust) linkOpenTrust.addEventListener("click", (e) => {
        e.preventDefault();
        toggleTrustModal();
    });

    // Chọn domain theo danh sách gợi ý
    const suggestedSelect = document.getElementById("cfedrag-suggested-domain-select");
    if (suggestedSelect) {
        suggestedSelect.addEventListener("change", (e) => {
            const val = e.target.value;
            if (!val) return;
            const [dom, scope, tier] = val.split("|");
            const domInput = document.getElementById("cfedrag-custom-domain-input");
            const scopeSelect = document.getElementById("cfedrag-custom-scope-select");
            const tierSelect = document.getElementById("cfedrag-custom-tier-select");
            if (domInput) domInput.value = dom;
            if (scopeSelect) scopeSelect.value = scope;
            if (tierSelect) tierSelect.value = tier;
        });
    }

    // Lưu nguồn tùy chỉnh
    const btnSaveDomain = document.getElementById("cfedrag-btn-save-domain");
    if (btnSaveDomain) {
        btnSaveDomain.addEventListener("click", async () => {
            const domInput = document.getElementById("cfedrag-custom-domain-input");
            const scope = document.getElementById("cfedrag-custom-scope-select").value;
            const tier = parseInt(document.getElementById("cfedrag-custom-tier-select").value, 10);
            let rawDomain = (domInput ? domInput.value : "").trim().toLowerCase();
            let domain = rawDomain.replace(/^https?:\/\//, "").split("/")[0].split("?")[0].replace(/^www\./, "");
            if (!domain || !domain.includes(".")) {
                showToast("⚠️ Vui lòng nhập tên miền hợp lệ (vd: vaticannews.va, plo.vn)!");
                return;
            }

            try {
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ scope, domain, tier }),
                });
                if (res.ok) {
                    showToast(`✅ Đã lưu tùy chỉnh cho ${domain} -> Tier ${tier}!`);
                    if (suggestedSelect) suggestedSelect.selectedIndex = 0;
                    await fetchInPageTrustStats();
                } else {
                    const errData = await res.json().catch(() => ({}));
                    showToast(`❌ Lỗi: ${errData.detail || "Không thể lưu nguồn trên server."}`);
                }
            } catch (err) {
                showToast("❌ Lỗi kết nối Local Edge Node khi lưu nguồn.");
            }
        });
    }

    // Áp dụng Preset nhanh
    const btnApplyPreset = document.getElementById("cfedrag-btn-apply-preset");
    if (btnApplyPreset) {
        btnApplyPreset.addEventListener("click", async () => {
            const presetSelect = document.getElementById("cfedrag-preset-select");
            const presetId = presetSelect ? presetSelect.value : "";
            if (!presetId) return;

            try {
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources/preset`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ preset_id: presetId }),
                });
                if (res.ok) {
                    showToast(`✅ Đã áp dụng preset: ${presetSelect.options[presetSelect.selectedIndex].text}!`);
                    await fetchInPageTrustStats();
                } else {
                    const errData = await res.json().catch(() => ({}));
                    showToast(`❌ Lỗi: ${errData.detail || "Preset không hợp lệ"}`);
                }
            } catch (err) {
                showToast("❌ Lỗi khi áp dụng preset nguồn.");
            }
        });
    }

    // Khôi phục mặc định
    const btnResetDomains = document.getElementById("cfedrag-btn-reset-domains");
    if (btnResetDomains) {
        btnResetDomains.addEventListener("click", async () => {
            try {
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources/reset`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ scope: "all" }),
                });
                if (res.ok) {
                    showToast("🔄 Đã khôi phục về Bộ Nguồn Gợi Ý Mặc Định!");
                    await fetchInPageTrustStats();
                }
            } catch (err) {
                showToast("❌ Lỗi khi đặt lại nguồn mặc định.");
            }
        });
    }

    // --- 3. GÓI NGUỒN NHÓM LỚP (OFFLINE TRUST PACKS) ---
    const btnApplyPack = document.getElementById("cfedrag-btn-apply-pack");
    if (btnApplyPack) {
        btnApplyPack.addEventListener("click", async () => {
            const packSelect = document.getElementById("cfedrag-classroom-pack-select");
            const packId = packSelect ? packSelect.value : "";
            try {
                const packsRes = await cfedragFetch(`${LOCAL_API}/trust-sources/classroom-packs`);
                if (!packsRes.ok) throw new Error("Không thể tải danh sách gói");
                const packsData = await packsRes.json();
                const targetPack = (packsData.packs || []).find(p => p.id === packId);
                if (!targetPack) {
                    showToast("❌ Không tìm thấy gói đã chọn.");
                    return;
                }

                const impRes = await cfedragFetch(`${LOCAL_API}/trust-sources/import-pack`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ pack_data: targetPack, merge_mode: "merge" })
                });
                if (impRes.ok) {
                    const impData = await impRes.json();
                    showToast(`🎒 Đã nạp thành công: ${impData.pack_name} (+${impData.total_imported} nguồn)!`);
                    await fetchInPageTrustStats();
                } else {
                    showToast("❌ Lỗi khi nạp gói lớp học.");
                }
            } catch (err) {
                showToast("❌ Lỗi kết nối Edge Node khi nạp gói.");
            }
        });
    }

    // Xuất gói nguồn chia sẻ
    const btnExportPack = document.getElementById("cfedrag-btn-export-pack");
    if (btnExportPack) {
        btnExportPack.addEventListener("click", async () => {
            try {
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources/export-pack`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        pack_name: "Gói Nguồn Nhóm Lớp (Tùy chỉnh)",
                        subject: "Môn học Tổng hợp",
                        class_name: "Nhóm Offline",
                        author: "Thành viên lớp",
                        description: "Gói nguồn tin cậy chia sẻ nội bộ."
                    })
                });
                if (res.ok) {
                    const data = await res.json();
                    const packStr = JSON.stringify(data.pack, null, 2);
                    if (navigator.clipboard && navigator.clipboard.writeText) {
                        await navigator.clipboard.writeText(packStr);
                        showToast("📋 Đã copy mã Gói Nguồn JSON vào clipboard! Bạn có thể dán gửi Zalo/nhóm lớp.");
                    } else {
                        prompt("Copy mã Gói Nguồn này để chia sẻ:", packStr);
                    }
                }
            } catch (err) {
                showToast("❌ Không thể xuất gói nguồn.");
            }
        });
    }

    // Bật/tắt ô dán nhập gói offline
    const btnToggleImportPack = document.getElementById("cfedrag-btn-toggle-import-pack");
    const importPackContainer = document.getElementById("cfedrag-import-pack-container");
    if (btnToggleImportPack && importPackContainer) {
        btnToggleImportPack.addEventListener("click", () => {
            const isHide = importPackContainer.style.display === "none";
            importPackContainer.style.display = isHide ? "block" : "none";
        });
    }

    // Xác nhận nạp gói từ textarea
    const btnConfirmImportPack = document.getElementById("cfedrag-btn-confirm-import-pack");
    if (btnConfirmImportPack) {
        btnConfirmImportPack.addEventListener("click", async () => {
            const txt = document.getElementById("cfedrag-import-pack-textarea").value.trim();
            if (!txt) {
                showToast("⚠️ Vui lòng dán mã JSON gói nguồn vào ô.");
                return;
            }
            try {
                const packData = JSON.parse(txt);
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources/import-pack`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ pack_data: packData, merge_mode: "merge" })
                });
                if (res.ok) {
                    const resJson = await res.json();
                    showToast(`✅ Đã nạp thành công: ${resJson.pack_name} (+${resJson.total_imported} nguồn)!`);
                    importPackContainer.style.display = "none";
                    document.getElementById("cfedrag-import-pack-textarea").value = "";
                    await fetchInPageTrustStats();
                } else {
                    const err = await res.json().catch(() => ({}));
                    showToast(`❌ Lỗi nạp gói: ${err.detail || "Không hợp lệ"}`);
                }
            } catch (err) {
                showToast("❌ Dữ liệu gói không đúng định dạng JSON.");
            }
        });
    }

    // --- 4. ĐÁNH GIÁ / FEEDBACK NGUỒN ("NGUỒN NÀY TỐT NÈ!") ---
    const btnSubmitFb = document.getElementById("cfedrag-btn-submit-fb");
    if (btnSubmitFb) {
        btnSubmitFb.addEventListener("click", async () => {
            const domInput = document.getElementById("cfedrag-fb-domain-input");
            const tagInput = document.getElementById("cfedrag-fb-tag-input");
            const commentInput = document.getElementById("cfedrag-fb-comment-input");
            let domain = (domInput ? domInput.value : "").trim().toLowerCase();
            domain = domain.replace(/^https?:\/\//, "").split("/")[0].split("?")[0].replace(/^www\./, "");
            if (!domain || !domain.includes(".")) {
                showToast("⚠️ Vui lòng nhập tên miền cần khen (vd: toanmath.com)!");
                return;
            }

            try {
                const res = await cfedragFetch(`${LOCAL_API}/trust-sources/feedback`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        domain,
                        rating: 5,
                        tag: tagInput ? tagInput.value : "#TinCay",
                        comment: commentInput ? commentInput.value : "Nguồn này tốt nè!",
                        author: "Thành viên lớp học"
                    })
                });
                if (res.ok) {
                    showToast(`💖 Đã ghi nhận: "Nguồn ${domain} tốt nè!" (+1 Uy tín cộng đồng)`);
                    fetchLatestCommunityReviews();
                } else {
                    showToast("❌ Không thể gửi đánh giá nguồn.");
                }
            } catch (err) {
                showToast("❌ Lỗi kết nối khi gửi đánh giá.");
            }
        });
    }

    async function fetchLatestCommunityReviews() {
        const box = document.getElementById("cfedrag-fb-latest-box");
        if (!box) return;
        try {
            const res = await cfedragFetch(`${LOCAL_API}/trust-sources/feedback`);
            if (!res.ok) return;
            const data = await res.json();
            const allFb = data.all_feedbacks || {};
            const entries = Object.entries(allFb).slice(0, 3);
            if (entries.length === 0) {
                box.innerHTML = `<span style="color:#a6adc8;">Chưa có đánh giá nào. Bạn hãy là người đầu tiên khen nguồn uy tín nhé!</span>`;
                return;
            }
            let html = `<div style="color:#a6e3a1; font-weight:700; margin-bottom:3px;">🏆 Đánh giá gần đây từ các nhóm lớp:</div>`;
            for (const [dom, info] of entries) {
                const up = info.upvotes || 0;
                const latest = (info.reviews && info.reviews[0]) ? info.reviews[0].comment : "Nguồn chuẩn môn học";
                const tag = (info.tags && info.tags[0]) ? info.tags[0] : "#Chung";
                html += `<div style="margin-bottom:3px; font-size:11px;">• <b>${dom}</b> (${up} 👍) <span style="color:#89b4fa;">${tag}</span>: <i>"${latest.slice(0, 60)}"</i></div>`;
            }
            box.innerHTML = html;
        } catch (_) {}
    }

    // Tải cấu hình nguồn & review ban đầu
    fetchInPageTrustStats();
    fetchLatestCommunityReviews();
}

async function openInPageReviewModal(domain) {
    const modal = document.getElementById("cfedrag-review-modal");
    if (!modal) return;
    const domSpan = document.getElementById("cfedrag-modal-rev-domain");
    if (domSpan) domSpan.innerText = domain;
    modal.setAttribute("data-active-domain", domain);
    modal.style.display = "flex";

    const listEl = document.getElementById("cfedrag-rev-existing-list");
    if (listEl) {
        listEl.innerHTML = `<span style="color:#a6adc8;">Đang tải bình luận về <b>${domain}</b>...</span>`;
        try {
            const res = await cfedragFetch(`${LOCAL_API}/trust-sources/feedback?domain=${encodeURIComponent(domain)}`);
            if (res.ok) {
                const data = await res.json();
                const reviews = data.reviews || [];
                if (reviews.length === 0) {
                    listEl.innerHTML = `<span style="color:#a6adc8;">Chưa có bình luận nào cho nguồn <b>${domain}</b>. Hãy là người đầu tiên để lại nhận xét!</span>`;
                } else {
                    let html = "";
                    reviews.forEach(r => {
                        const stars = "⭐".repeat(r.rating || 5);
                        html += `<div style="margin-bottom:6px; border-bottom:1px solid #313244; padding-bottom:4px;">
                            <div style="display:flex; justify-content:space-between; font-size:11px;">
                                <b style="color:#cba6f7;">${escapeHTML(r.author || "Thành viên")}</b>
                                <span>${stars} <span style="color:#89b4fa;">${escapeHTML(r.tag || "")}</span></span>
                            </div>
                            <div style="font-size:11.5px; color:#cdd6f4; margin-top:2px;">${escapeHTML(r.comment || "")}</div>
                        </div>`;
                    });
                    listEl.innerHTML = html;
                }
            }
        } catch (err) {
            listEl.innerHTML = `<span style="color:#f38ba8;">Không thể tải danh sách bình luận.</span>`;
        }
    }
}

// ============================================================
// 3. MAIN CHECK LOGIC
// ============================================================

async function handleCheck() {
    if (isChecking) return;

    const selectedText = extractTextWithMath(window.getSelection()).trim();
    if (!selectedText) {
        showToast("Vui lòng bôi đen câu trả lời của AI trước!");
        return;
    }

    // Lấy User Profile (Persona) từ storage (bọc try/catch chống lỗi Extension context invalidated khi vừa reload extension)
    const profile = await new Promise(resolve => {
        try {
            const selEl = document.getElementById("cfedrag-persona-select");
            if (selEl && selEl.value) {
                resolve(selEl.value);
                return;
            }
            if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
                chrome.storage.local.get(["userProfile"], res => {
                    if (chrome.runtime && chrome.runtime.lastError) {
                        resolve("auto");
                    } else {
                        resolve((res && res.userProfile) || "auto");
                    }
                });
            } else {
                resolve("auto");
            }
        } catch (_) {
            resolve("auto");
        }
    });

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
        const payload = { prompt, response: selectedText };
        if (profile !== "auto") payload.force_domain = profile;

        // v2: đi qua domain_router (TSCV cho tin tức / CGV cho textbook / RAG cũ cho domain khác)
        const res = await cfedragFetch(`${LOCAL_API}/check-text-v2`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const result = await res.json();
        currentLogId = result.log_id;
        renderResult(result);

        // Tự động mở Tab Lớn (Toàn màn hình) nếu người dùng đã bật tùy chọn
        if (localStorage.getItem("cfedrag_auto_open_tab") === "true") {
            window.open(`${LOCAL_API}/dashboard?log_id=${encodeURIComponent(result.log_id || "")}`, "_blank");
        }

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

function buildMinimumEditAndFactScoreHTML(resultObj, rawExpl) {
    const decomp = resultObj.vn_hierarchical_decomposition || {};
    const repair = resultObj.minimum_edit_repair || decomp.minimum_edit_repair || null;
    const swScore = resultObj.sw_factscore_percent ?? decomp.sw_factscore_percent;
    const compStatus = resultObj.compound_factuality_status || decomp.compound_factuality_status;
    const compStatusVn = resultObj.compound_factuality_status_vn || decomp.compound_factuality_status_vn;
    const props = decomp.proposition_analyses || [];

    const parts = [];

    // --- HƯỚNG 5: Minimum-Edit Contrastive Span Repair (RARR ACL 2023 / FAVA ICLR 2024) ---
    // Cấu trúc 3 tầng theo đúng yêu cầu:
    //   1. Trên đầu: Nguồn chính thống nào (Tier 1 / Tier 2) bảo chứng cho đề xuất sửa lỗi
    //   2. Ở giữa: Gạch ngang cụm từ sai (<del>) + Bôi đậm xanh cụm từ đúng (<ins>)
    //   3. Ở dưới: Giữ nguyên trích dẫn nguyên văn 1-2 câu từ nguồn Tier 1 để đối chiếu
    if (repair && repair.has_repair) {
        const srcHeader = escapeHTML(repair.source_attribution_header || "📌 Đề xuất sửa lỗi trực tiếp căn cứ theo nguồn chính thống");
        const diffHtml = repair.inline_diff_html || escapeHTML(repair.repaired_claim_text || "");
        const cleanText = escapeHTML(repair.repaired_claim_text || "");
        const quotes = repair.tier1_verbatim_quotes || [];

        const quotesHtml = quotes.map(q => {
            const originBadge = escapeHTML(`${q.origin || "Nguồn chính thống"} (${q.tier_badge || "Tier 1"})`);
            const snippet = escapeHTML(q.verbatim_1_2_sentences || "");
            const linkHtml = q.url
                ? `<a href="${escapeHTML(q.url)}" target="_blank" rel="noopener noreferrer" style="color:#89b4fa; text-decoration:underline; margin-left:6px; font-size:10.5px;">[Mở nguồn gốc ↗]</a>`
                : "";
            return `<div style="margin-top:5px; padding:6px 8px; background:rgba(17,17,27,0.65); border-left:3px solid #89b4fa; border-radius:4px; font-size:11px; color:#cdd6f4;">
                <div style="color:#89b4fa; font-weight:700; margin-bottom:2px;">📖 Trích nguyên văn (1–2 câu) từ ${originBadge}:${linkHtml}</div>
                <div style="font-style:italic; color:#bac2de;">"${snippet}"</div>
            </div>`;
        }).join("");

        parts.push(`
            <div style="margin-bottom:8px; padding:8px 10px; background:rgba(30,30,46,0.75); border:1px solid #45475a; border-radius:6px;">
                <div style="font-size:11.5px; font-weight:700; color:#f9e2af; margin-bottom:6px; border-bottom:1px dashed #45475a; padding-bottom:4px;">
                    ${srcHeader}
                </div>
                <div style="font-size:12px; line-height:1.55; color:#cdd6f4; margin-bottom:5px;">
                    ✏️ <b>Sửa trực tiếp trên câu (Minimum-Edit Span Repair):</b><br>
                    <span style="display:inline-block; margin-top:3px; padding:4px 7px; background:#11111b; border-radius:4px; border:1px solid #313244;">${diffHtml}</span>
                </div>
                <div style="font-size:11.2px; color:#a6e3a1; margin-bottom:4px;">
                    ✅ <b>Câu sau khi chuẩn hóa:</b> ${cleanText}
                </div>
                ${quotesHtml}
            </div>
        `);
    }

    // --- HƯỚNG 1: SW-FActScore & Nhận diện Bán Sự Thật (Half-Truth / Partial Hallucination) ---
    if (swScore != null && props.length >= 1 && (compStatus === "HALF_TRUTH_PARTIAL_HALLUCINATION" || props.length > 1)) {
        const statusColor = compStatus === "HALF_TRUTH_PARTIAL_HALLUCINATION"
            ? "#f9e2af"
            : (compStatus === "FULL_TRUTH" ? "#a6e3a1" : "#f38ba8");
        const propRows = props.map((p, idx) => {
            const isFalse = p.proposition_verdict === "FALSE";
            const badge = isFalse
                ? `<span style="color:#f38ba8; font-weight:700;">❌ Ảo giác</span>`
                : `<span style="color:#a6e3a1; font-weight:700;">✅ Đúng</span>`;
            const wBadge = `<span style="color:#cba6f7; font-size:10.5px;">[ω=${Number(p.salience_weight || 1.0).toFixed(1)}]</span>`;
            const propDiff = (p.span_repair && p.span_repair.has_repair)
                ? `<div style="margin-left:14px; margin-top:2px; font-size:11px;">↳ Đề xuất sửa mệnh đề: ${p.span_repair.inline_diff_html}</div>`
                : "";
            return `<div style="margin-top:3px; font-size:11.2px; line-height:1.45;">
                <b>Mệnh đề #${idx + 1}</b> ${wBadge} ${badge}: ${escapeHTML(p.proposition || "")}
                ${propDiff}
            </div>`;
        }).join("");

        parts.push(`
            <div style="margin-bottom:6px; padding:7px 9px; background:rgba(17,17,27,0.55); border:1px solid #313244; border-radius:6px;">
                <div style="display:flex; justify-content:space-between; align-items:center; font-size:11.5px; margin-bottom:4px;">
                    <span style="color:${statusColor}; font-weight:700;">🧩 ${escapeHTML(compStatusVn || compStatus || "")}</span>
                    <span style="background:#313244; color:#89b4fa; padding:1px 6px; border-radius:4px; font-weight:700;">SW-FActScore: ${Number(swScore).toFixed(1)}%</span>
                </div>
                ${propRows}
            </div>
        `);
    }

    // --- Các nhãn [Đính chính ...] truyền thống từ Verifier ---
    const calloutMatches = (rawExpl || "").match(/\[(?:Đính chính Sự thật|Đính chính Pháp lý|Đính chính SGK Toán THPT|Lưu ý Hiệu lực Pháp lý - Lex Posterior):[^\]]+\]/g);
    if (calloutMatches && calloutMatches.length > 0) {
        parts.push(
            calloutMatches
                .map(c => `<div style="margin-bottom:4px;">💡 <b>${escapeHTML(c)}</b></div>`)
                .join("")
        );
    }

    return parts.join("");
}

function renderResult(result) {
    currentCheckResult = result;
    setFloatingToolbarVisibility(false); // Ẩn các nút nổi ở góc để không đè lên bảng kết quả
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

    const rawExpl = result.explanation || "";
    const calloutEl = document.getElementById("correction-callout");
    if (calloutEl) {
        const richCalloutHtml = buildMinimumEditAndFactScoreHTML(result, rawExpl);
        if (richCalloutHtml) {
            calloutEl.innerHTML = richCalloutHtml;
            calloutEl.style.borderLeftColor = isHall ? "#f38ba8" : "#f9e2af";
            calloutEl.style.background = isHall ? "rgba(243, 139, 168, 0.14)" : "rgba(249, 226, 175, 0.14)";
            calloutEl.style.display = "block";
        } else if (verdict === "INSUFFICIENT_EVIDENCE") {
            calloutEl.innerHTML = `<div style="font-size:11.5px; line-height:1.45; color:#cdd6f4;">
                💡 <b>Độ chắc chắn 0% = "Chưa đủ bài báo mới để kết luận", KHÔNG PHẢI AI nói sai!</b><br>
                Hệ thống chưa tìm thấy bài báo chính thống trong 24h qua xác nhận các con số này (đã loại các bài cũ).<br>
                👉 <b>Mẹo khắc phục:</b> Hãy bấm nút <b>🧩 Tách từng câu (Atomic)</b> ở trên hoặc chỉ bôi đen 1 dòng số liệu ngắn cần kiểm tra nhé!
            </div>`;
            calloutEl.style.borderLeftColor = "#cba6f7";
            calloutEl.style.background = "rgba(203, 166, 247, 0.14)";
            calloutEl.style.display = "block";
        } else {
            calloutEl.style.display = "none";
        }
    }

    const panelMsgEl = document.getElementById("panel-msg");
    if (panelMsgEl) {
        panelMsgEl.innerHTML = `
            <div style="background:rgba(255,255,255,0.03); border:1px solid #313244; border-radius:8px; padding:10px 12px; margin:10px 0;">
                <div style="display:flex; justify-content:space-between; align-items:center; font-size:13.5px;">
                    <span>Phân nhánh: <b style="color:#89b4fa;">${DOMAIN_LABELS[domain] || domain}</b></span>
                    <span>Phán quyết: <b style="color:${ui.color};">${ui.icon} ${verdict}</b></span>
                </div>
                <details style="margin-top:8px; cursor:pointer;">
                    <summary style="font-size:12.5px; color:#cba6f7; outline:none; user-select:none;">🔍 Xem chi tiết thông số thuật toán (MAFC & Bộ lọc thời gian)</summary>
                    <div style="font-size:12px; color:#a6adc8; margin-top:6px; line-height:1.55; white-space:pre-wrap; background:#11111b; padding:10px; border-radius:6px; border:1px solid #45475a; font-family:monospace;">${escapeHTML(rawExpl)}</div>
                </details>
            </div>
        `;
    }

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
        `⚖️ ${domain === "news" || domain === "law" ? "TSCV — đồng thuận đa nguồn + Đồ thị cặp bằng chứng (KGAT)" : domain === "textbook" ? "CGV — 3 lớp (SymPy CAS + KG + Lexicon)" : "RAG chung"}`,
        `${ui.icon} Kết luận: <b>${verdict}</b> — ${pct}%`,
    ];
    for (const t of stepTexts) {
        const li = document.createElement("li");
        li.className = "workflow-step";
        li.innerHTML = t;
        steps.appendChild(li);
    }

    // --- Đồ thị Đối chiếu Cặp Bằng chứng (Pairwise Evidence Graph - KGAT) ---
    const pwBlock = document.getElementById("pairwise-block");
    const pwBadges = document.getElementById("pairwise-summary-badges");
    const pwList = document.getElementById("pairwise-list");
    const pw = result.pairwise_summary;
    if (pwBlock && pw && (pw.num_pairs_checked ?? 0) > 0) {
        const pngUrl = `${LOCAL_API}/pairwise-graph.png?log_id=${encodeURIComponent(result.log_id || "")}&t=${Date.now()}`;
        const kgatBadge = (pw.base_CS != null && pw.propagated_CS != null && Math.abs(pw.propagated_CS - pw.base_CS) > 1e-3)
            ? `<span class="nli-badge" style="color:#cba6f7" title="Hướng 2: Lan truyền niềm tin trên Đồ thị Cặp Bằng chứng (KGAT ACL 2020)">🚀 KGAT CS: ${Number(pw.base_CS).toFixed(2)} → ${Number(pw.propagated_CS).toFixed(2)}</span> `
            : "";
        const cg = result.conformal_guarantee;
        const conformalBadge = (cg && cg.target_coverage_percent != null)
            ? `<span class="nli-badge" style="color:#a6e3a1" title="${escapeHTML(cg.theoretical_guarantee || "")}">🛡️ Conformal 1-α=${cg.target_coverage_percent}% (q̂=${Number(cg.q_hat).toFixed(3)})</span> `
            : "";
        pwBadges.innerHTML =
            `<span class="nli-badge" style="color:#89b4fa">Tổng: ${pw.num_pairs_checked} cặp</span> ` +
            (pw.corroborating_exact_pairs ? `<span class="nli-badge" style="color:#a6e3a1">✅ Khớp số tuyệt đối: ${pw.corroborating_exact_pairs}</span> ` : "") +
            (pw.corroborating_rounding_pairs ? `<span class="nli-badge" style="color:#94e2d5">≈ Khớp làm tròn (&lt;0.15%): ${pw.corroborating_rounding_pairs}</span> ` : "") +
            (pw.same_newsroom_pairs ? `<span class="nli-badge" style="color:#f9e2af">🏢 Gộp cùng tòa soạn: ${pw.same_newsroom_pairs}</span> ` : "") +
            (pw.conflicting_pairs ? `<span class="nli-badge" style="color:#f38ba8">⚡ Mâu thuẫn chéo: ${pw.conflicting_pairs}</span> ` : "") +
            kgatBadge +
            conformalBadge +
            `<a href="${pngUrl}" target="_blank" rel="noopener noreferrer" style="color:#a6e3a1; font-weight:700; text-decoration:underline; margin-left:4px;">[📊 Mở Ảnh Đồ Thị PNG ↗]</a>`;
        pwList.innerHTML = "";
        const REL_LABELS = {
            CORROBORATING_EXACT: "✅ Khớp số liệu tuyệt đối",
            CORROBORATING_ROUNDING_TOLERANCE: "≈ Khớp dung sai làm tròn (<0.15%)",
            CORROBORATING_STANCE: "🤝 Đồng thuận chiều hướng",
            SAME_NEWSROOM_SYNDICATION: "🏢 Cùng tòa soạn chủ quản (đã gộp)",
            CONFLICTING_STANCE: "⚡ Mâu thuẫn chiều hướng/số liệu",
        };
        for (const p of (pw.pair_details || []).slice(0, 6)) {
            const li = document.createElement("li");
            const wArr = p.continuous_weights || [];
            const wText = wArr.length === 2 ? ` <span style="color:#9399b2">(w=${wArr[0]} ↔ w=${wArr[1]})</span>` : "";
            const cntText = (p.pair_count && p.pair_count > 1) ? ` <b style="color:#f9e2af">(${p.pair_count} cặp)</b>` : "";
            const dtText = p.time_delta_hours != null
                ? (p.time_delta_hours >= 48 ? ` · Δt=${Math.round(p.time_delta_hours / 24)} ngày` : ` · Δt=${p.time_delta_hours}h`)
                : "";
            li.innerHTML = `<b>${escapeHTML(p.pair)}</b>${cntText}${wText}: ${REL_LABELS[p.relation] || p.relation}${dtText}`;
            pwList.appendChild(li);
        }
        pwBlock.style.display = "block";
    } else if (pwBlock) {
        pwBlock.style.display = "none";
    }

    const ORIGIN_LABELS = {
        reviewed_record: "Dữ kiện chuẩn hóa từ văn bản",
        local_rss: "RSS lưu cục bộ",
        public_archive: "Văn bản gốc lưu cục bộ",
        textbook_corpus: "📚 Kho nội bộ",
        textbook_search_live: "🌐 Tìm trực tuyến (dự phòng)",
        news_search: "🌐 Tìm trực tuyến",
        law_search: "⚖️ Tra cứu Pháp luật",
    };

    function extractHostFromItem(item) {
        if (item.domain) return item.domain.toLowerCase().replace(/^www\./, "");
        if (item.url) {
            try {
                return new URL(item.url).hostname.toLowerCase().replace(/^www\./, "");
            } catch (_) {}
        }
        return "";
    }

    function renderInteractiveTierControl(item) {
        const host = extractHostFromItem(item);
        const t = item.tier ?? 3;
        const cwBadge = item.continuous_weight != null
            ? `<span class="nli-badge" title="Trọng số liên tục 3 tiêu chí (C1+C2+C3 Bayes k=10)" style="color:#cba6f7">w=${Number(item.continuous_weight).toFixed(2)}</span>`
            : "";
        const likeBtn = host
            ? `<button class="cfedrag-btn-like-source" data-domain="${escapeHTML(host)}" title="Đánh giá nhanh: Nguồn này tốt nè!" style="background:rgba(166,227,161,0.15); color:#a6e3a1; border:1px solid #a6e3a1; border-radius:4px; font-size:10px; padding:1px 5px; margin-left:4px; cursor:pointer;">👍</button>`
            : "";
        const commentBtn = host
            ? `<button class="cfedrag-btn-comment-source" data-domain="${escapeHTML(host)}" title="Xem nhận xét & Bình luận chi tiết về ${escapeHTML(host)}" style="background:rgba(137,180,250,0.15); color:#89b4fa; border:1px solid #89b4fa; border-radius:4px; font-size:10px; padding:1px 5px; margin-left:3px; cursor:pointer;">💬 Nhận xét</button>`
            : "";
        if (!host || (domain !== "news" && domain !== "law")) {
            return (item.tier != null ? `<span class="tier-badge">Tier ${item.tier}</span>` : "") + cwBadge + likeBtn + commentBtn;
        }
        const scope = domain === "law" ? "law" : "news";
        return `<select class="cfedrag-inline-tier" data-domain="${escapeHTML(host)}" data-scope="${scope}" title="Đổi mức tín nhiệm (Tier) của ${escapeHTML(host)} theo quan điểm cá nhân" style="background:#2b2b3b; color:#cdd6f4; border:1px solid #585b70; border-radius:4px; font-size:10px; padding:1px 4px; margin-right:4px; cursor:pointer;">
            <option value="1" ${t === 1 ? "selected" : ""}>Tier 1 (w=1.0)</option>
            <option value="2" ${t === 2 ? "selected" : ""}>Tier 2 (w=0.6)</option>
            <option value="3" ${t === 3 ? "selected" : ""}>Tier 3 (w=0.2)</option>
            <option value="0" ${t === 0 ? "selected" : ""}>🚫 Chặn (w=0)</option>
        </select>${cwBadge}${likeBtn}${commentBtn}`;
    }

    const sources = result.sources || [];
    for (const s of sources) {
        const li = document.createElement("li");
        li.className = "source-item";
        const tierBadge = renderInteractiveTierControl(s);
        const label = s.nli_label ? `<span class="nli-badge">${s.nli_label}</span>` : "";
        const originBadge = s.origin && ORIGIN_LABELS[s.origin]
            ? `<span class="nli-badge">${ORIGIN_LABELS[s.origin]}</span>` : "";
        const origin = escapeHTML(s.textbook_name ? s.textbook_name : (s.url ? s.url : "nguồn nội bộ"));
        const safeUrl = escapeHTML(s.url || "");
        const linkOrText = s.url
            ? `<a href="${safeUrl}" target="_blank" rel="noopener">${origin}</a>`
            : `<span>${origin}</span>`;
        li.innerHTML = `${tierBadge}${label}${originBadge} ${linkOrText}<br><span class="source-snippet">${escapeHTML((s.text || "").slice(0, 140))}</span>`;
        appendSourceTimes(li, s);
        sourcesList.appendChild(li);
    }
    document.getElementById("sources-block").style.display = sources.length ? "block" : "none";
    renderReferenceLinks(document.getElementById("local-reference-links"), result);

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
        const passBadge = c.blocked_by_user
            ? `<span class="nli-badge" style="color:#f38ba8">🚫 Đã chặn bởi người dùng</span>`
            : (c.legal_mismatch || c.commodity_mismatch)
                ? `<span class="nli-badge" style="color:#f38ba8">❌ lệch chủ đề</span>`
                : c.is_draft_only && !passed
                    ? `<span class="nli-badge" style="color:#f9e2af">📝 bản dự thảo cũ</span>`
                    : passed
                        ? `<span class="nli-badge" style="color:#a6e3a1">✅ đạt ngưỡng</span>`
                        : `<span class="nli-badge" style="color:#9399b2">⚪ trung lập / chưa đạt</span>`;
        const tierBadge = renderInteractiveTierControl(c);
        const nliBadge = c.nli_label ? `<span class="nli-badge">${c.nli_label}</span>` : "";
        const originBadge = c.origin && ORIGIN_LABELS[c.origin]
            ? `<span class="nli-badge">${ORIGIN_LABELS[c.origin]}</span>` : "";
        const origin = escapeHTML(c.textbook_name || c.url || c.domain || "nguồn nội bộ");
        li.innerHTML = `${tierBadge}${nliBadge}${originBadge}${passBadge} <b>${pct}% tương đồng RAG</b> — ${origin}` +
            `<br><span class="source-snippet">${escapeHTML((c.text || "").slice(0, 140))}</span>`;
        candidatesList.appendChild(li);
    }
    document.getElementById("candidates-block").style.display = candidates.length ? "block" : "none";

    // Gắn sự kiện đổi Tier trực tiếp ngay trên Panel
    panel.querySelectorAll(".cfedrag-inline-tier").forEach(sel => {
        sel.addEventListener("change", async (e) => {
            const dom = e.target.getAttribute("data-domain");
            const scope = e.target.getAttribute("data-scope") || "news";
            const newTier = parseInt(e.target.value, 10);
            try {
                const resp = await cfedragFetch(`${LOCAL_API}/trust-sources`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ scope, domain: dom, tier: newTier }),
                });
                if (resp.ok) {
                    showToast(`✅ Đã cập nhật ${dom} -> ${newTier === 0 ? "Chặn (Tier 0)" : "Tier " + newTier}. Bấm Check lại để tính điểm mới!`);
                }
            } catch (err) {
                console.error("[C-FedRAG] Inline tier update failed:", err);
            }
        });
    });

    // Gắn sự kiện Thả tim / Khen nguồn ("Nguồn này tốt nè!") ngay trên Panel
    panel.querySelectorAll(".cfedrag-btn-like-source").forEach(btn => {
        btn.addEventListener("click", async (e) => {
            const dom = e.target.getAttribute("data-domain");
            if (!dom) return;
            try {
                e.target.disabled = true;
                e.target.innerText = "⏳...";
                const resp = await cfedragFetch(`${LOCAL_API}/trust-sources/feedback`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        domain: dom,
                        rating: 5,
                        tag: "#KiemChungTot",
                        comment: "Nguồn này trích dẫn đúng và giải thích hay nè!",
                        author: "Thành viên kiểm chứng"
                    })
                });
                if (resp.ok) {
                    e.target.innerText = "💖 Đã thích!";
                    e.target.style.background = "#a6e3a1";
                    e.target.style.color = "#11111b";
                    showToast(`💖 Đã ghi nhận: "Nguồn ${dom} tốt nè!" (+1 Uy tín cộng đồng)`);
                } else {
                    e.target.disabled = false;
                    e.target.innerText = "👍";
                }
            } catch (_) {
                e.target.disabled = false;
                e.target.innerText = "👍";
            }
        });
    });

    // Gắn sự kiện Bình luận / Thảo luận nguồn chi tiết (mở modal dialog)
    panel.querySelectorAll(".cfedrag-btn-comment-source").forEach(btn => {
        btn.addEventListener("click", (e) => {
            const dom = e.target.getAttribute("data-domain");
            if (!dom) return;
            openInPageReviewModal(dom);
        });
    });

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
        const resp = await cfedragFetch(`${LOCAL_API}/submit-feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ log_id: currentLogId, feedback: feedbackType })
        });
        const data = await resp.json();

        document.getElementById("feedback-section").style.display = "none";

        const thanksEl = document.getElementById("thanks-msg");
        const c3Count = data.c3_bayesian_update?.updated_domains || 0;
        const c3Note = c3Count > 0 ? ` Đã cập nhật trọng số Bayes C3 cho ${c3Count} nguồn.` : "";
        if (data.training_triggered) {
            thanksEl.innerText = `🔥 Đủ dữ liệu — Training FL đang chạy nền!${c3Note}`;
            thanksEl.style.color = "#ff9800";
        } else {
            const remaining = data.feedbacks_until_training ?? "?";
            thanksEl.innerText = `🙏 Cảm ơn!${c3Note} Còn ${remaining} feedback nữa để trigger training FL.`;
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

function appendSourceTimes(row, source) {
    const formatVN = (value) => {
        const stamp = String(value);
        if (/^\d{4}-\d\d-\d\d$/.test(stamp)) return stamp.split("-").reverse().join("/");
        const date = new Date(/[zZ]|[+-]\d\d:\d\d$/.test(stamp) ? stamp : stamp + "+07:00");
        if (Number.isNaN(date.getTime())) return "";
        return date.toLocaleString("vi-VN", {timeZone: "Asia/Ho_Chi_Minh", dateStyle:"short", timeStyle:"short"}) + " (GMT+7)";
    };
    for (const [label, value] of [["Ngày đăng", source.published_at], ["Ngày lưu", source.snapshot_date]]) {
        if (value && formatVN(value)) row.append(document.createElement("br"), label + " " + formatVN(value));
    }
}

function renderReferenceLinks(container, result) {
    container.replaceChildren();
    container.hidden = true;
    const references = result.reference_links || [];
    for (const entry of references) {
        let url;
        try { url = new URL(entry.url); } catch { continue; }
        if (url.protocol !== "https:" || url.username || url.password ||
            !(url.hostname.endsWith(".chinhphu.vn") || ["www.nso.gov.vn", "moit.gov.vn",
              "tragiavang.com", "www.vietinbank.vn", "thannong.net", "aristock.vn",
              "cms.baochinhphu.vn"].includes(url.hostname))) continue;
        if (container.hidden) {
            const heading = document.createElement("div");
            heading.className = "rag-header";
            heading.textContent = "Tài liệu tham khảo · Bản tóm tắt, chưa dùng để kết luận";
            container.appendChild(heading);
            container.hidden = false;
        }
        const row = document.createElement("div");
        row.className = "source-item";
        const link = document.createElement("a");
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = url.hostname;
        row.append(link, document.createElement("br"), entry.text || "");
        container.appendChild(row);
    }
}

const ORIGIN_LABELS_MULTI = {
    reviewed_record: "Dữ kiện chuẩn hóa từ văn bản",
    local_rss: "RSS lưu cục bộ",
    public_archive: "Văn bản gốc lưu cục bộ",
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

    // Modal đánh giá & bình luận nguồn chi tiết trong trang (Floating Source Review Dialog)
    const inPageReviewModal = document.createElement("div");
    inPageReviewModal.id = "cfedrag-review-modal";
    inPageReviewModal.style.position = "fixed";
    inPageReviewModal.style.inset = "0";
    inPageReviewModal.style.background = "rgba(0,0,0,0.65)";
    inPageReviewModal.style.zIndex = "1000002";
    inPageReviewModal.style.display = "none";
    inPageReviewModal.style.justifyContent = "center";
    inPageReviewModal.style.alignItems = "center";
    inPageReviewModal.innerHTML = `
        <div style="background:#1e1e2e; border:1px solid #313244; border-radius:12px; width:440px; max-width:92vw; padding:18px; box-shadow:0 8px 32px rgba(0,0,0,0.5); font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; color:#cdd6f4;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; border-bottom:1px solid #313244; padding-bottom:8px;">
                <div style="font-weight:800; font-size:14px; color:#89b4fa;">💬 BÌNH LUẬN NGUỒN: <span id="cfedrag-modal-rev-domain" style="color:#a6e3a1;"></span></div>
                <button id="cfedrag-btn-close-rev-modal" style="background:none; border:none; color:#a6adc8; cursor:pointer; font-size:16px;">✕</button>
            </div>
            <div id="cfedrag-rev-existing-list" style="max-height:120px; overflow-y:auto; font-size:11.5px; background:#11111b; border-radius:6px; padding:8px; margin-bottom:10px; line-height:1.4;">
                Đang tải các bình luận của cộng đồng...
            </div>
            <div style="font-size:11.5px; font-weight:700; color:#cba6f7; margin-bottom:4px;">Nhận xét / Đánh giá của bạn:</div>
            <div style="display:flex; gap:6px; margin-bottom:6px;">
                <select id="cfedrag-modal-rev-rating" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:4px 6px; font-size:11.5px; outline:none;">
                    <option value="5">⭐⭐⭐⭐⭐ Nguồn chuẩn (5/5)</option>
                    <option value="4">⭐⭐⭐⭐ Rất tốt (4/5)</option>
                    <option value="3">⭐⭐⭐ Tham khảo (3/5)</option>
                </select>
                <input id="cfedrag-modal-rev-tag" type="text" placeholder="#Tag (#Toan12, #GDCD...)" value="#TinCay" style="flex:1; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:4px 6px; font-size:11.5px; outline:none;" />
            </div>
            <textarea id="cfedrag-modal-rev-comment" rows="2" placeholder="Nguồn này rất hay và chuẩn vì..." style="width:100%; box-sizing:border-box; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:6px 8px; font-size:12px; margin-bottom:8px; outline:none; resize:none;">Nguồn này cập nhật đúng giờ điều hành, giải thích rõ ràng và số liệu rất chuẩn!</textarea>
            <div style="display:flex; gap:6px;">
                <input id="cfedrag-modal-rev-author" type="text" placeholder="Tên / Biệt danh" value="Bạn học" style="width:120px; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:6px; padding:4px 6px; font-size:11.5px; outline:none;" />
                <button id="cfedrag-btn-submit-modal-rev" style="flex:1; background:#a6e3a1; color:#11111b; border:none; border-radius:6px; padding:6px 10px; font-size:12px; font-weight:700; cursor:pointer;">💖 Gửi Bình Luận Này</button>
            </div>
        </div>
    `;
    document.body.appendChild(inPageReviewModal);

    btn.addEventListener("click", handleCheckClaims);
    document.getElementById("btn-close-panel-multi")
        .addEventListener("click", () => {
            panel.style.display = "none";
            setFloatingToolbarVisibility(true);
        });
}

async function handleCheckClaims() {
    if (isCheckingMulti) return;

    const selectedText = extractTextWithMath(window.getSelection()).trim();
    if (!selectedText) {
        showToast("Vui lòng bôi đen đoạn văn bản cần kiểm tra trước!");
        return;
    }

    // Lấy User Profile (Persona) từ storage (bọc try/catch chống lỗi Extension context invalidated khi vừa reload extension)
    const profile = await new Promise(resolve => {
        try {
            const selEl = document.getElementById("cfedrag-persona-select");
            if (selEl && selEl.value) {
                resolve(selEl.value);
                return;
            }
            if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
                chrome.storage.local.get(["userProfile"], res => {
                    if (chrome.runtime && chrome.runtime.lastError) {
                        resolve("auto");
                    } else {
                        resolve((res && res.userProfile) || "auto");
                    }
                });
            } else {
                resolve("auto");
            }
        } catch (_) {
            resolve("auto");
        }
    });

    const promptEl = document.querySelector(
        "[data-message-author-role='user'] p, .text-base p"
    );
    const prompt = promptEl ? promptEl.innerText.trim() : "Người dùng hỏi về thông tin này";

    isCheckingMulti = true;
    const btn = document.getElementById("cfedrag-btn-multi");
    btn.innerHTML = "⏳ Đang tách & kiểm tra...";
    btn.disabled = true;

    try {
        const payload = { prompt, response: selectedText };
        if (profile !== "auto") payload.force_domain = profile;

        // Endpoint MỚI /check-claims: tách nhiều atomic claim trước khi domain-classify,
        // khác /check-text-v2 (coi cả đoạn bôi đen là 1 claim duy nhất).
        const res = await cfedragFetch(`${LOCAL_API}/check-claims`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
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
    setFloatingToolbarVisibility(false);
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

    // Hộp Đính Chính Nổi Bật + Minimum-Edit Span Repair (Hướng 5) + SW-FActScore (Hướng 1)
    const rawExpl = c.explanation || "";
    const richCardCalloutHtml = buildMinimumEditAndFactScoreHTML(c, rawExpl);
    if (richCardCalloutHtml) {
        const calloutBox = document.createElement("div");
        calloutBox.style.cssText = `background:${isHall ? "rgba(243,139,168,0.14)" : "rgba(249,226,175,0.14)"}; border-left:4px solid ${isHall ? "#f38ba8" : "#f9e2af"}; color:#cdd6f4; padding:6px 8px; border-radius:5px; margin:6px 0; font-size:11px; line-height:1.4;`;
        calloutBox.innerHTML = richCardCalloutHtml;
        card.appendChild(calloutBox);
    }

    // Workflow steps (rút gọn, cùng ngôn ngữ với panel đơn ở mục 4)
    const steps = document.createElement("ol");
    steps.className = "";
    const stepTexts = [
        `🔀 Domain: <b>${DOMAIN_LABELS[domain] || domain}</b>`,
        (c.num_sources_checked ?? 0) > 0
            ? `🔍 Đã kiểm tra <b>${c.num_sources_checked}</b> nguồn`
            : `🔍 Không tìm thấy nguồn phù hợp`,
        `⚖️ ${domain === "news" || domain === "law" ? "TSCV — đồng thuận đa nguồn + Đồ thị cặp bằng chứng (KGAT)" : domain === "textbook" ? "CGV — 3 lớp (SymPy CAS + KG + Lexicon)" : "RAG chung"}`,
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
            const cwBadge = s.continuous_weight != null
                ? `<span class="nli-badge" style="color:#cba6f7">w=${Number(s.continuous_weight).toFixed(2)}</span>` : "";
            const label = s.nli_label ? `<span class="nli-badge">${s.nli_label}</span>` : "";
            const originBadge = s.origin && ORIGIN_LABELS_MULTI[s.origin]
                ? `<span class="nli-badge">${ORIGIN_LABELS_MULTI[s.origin]}</span>` : "";
            const origin = escapeHTML(s.textbook_name ? s.textbook_name : (s.url ? s.url : "nguồn nội bộ"));
            const safeUrl = escapeHTML(s.url || "");
            const linkOrText = s.url
                ? `<a href="${safeUrl}" target="_blank" rel="noopener">${origin}</a>`
                : `<span>${origin}</span>`;
            li.innerHTML = `${tierBadge}${cwBadge}${label}${originBadge} ${linkOrText}<br><span class="source-snippet">${escapeHTML((s.text || "").slice(0, 140))}</span>`;
            appendSourceTimes(li, s);
            sourcesList.appendChild(li);
        }
        card.appendChild(sourcesList);
    }

    const references = document.createElement("div");
    renderReferenceLinks(references, c);
    if (!references.hidden) card.appendChild(references);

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
        const resp = await cfedragFetch(`${LOCAL_API}/submit-feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ log_id: logId, feedback: feedbackType })
        });
        const data = await resp.json();

        feedbackRowEl.style.display = "none";
        const c3Count = data.c3_bayesian_update?.updated_domains || 0;
        const c3Note = c3Count > 0 ? ` Đã cập nhật trọng số Bayes C3 cho ${c3Count} nguồn.` : "";
        if (data.training_triggered) {
            thanksEl.innerText = `🔥 Đủ dữ liệu — Training FL đang chạy nền!${c3Note}`;
            thanksEl.style.color = "#ff9800";
        } else {
            const remaining = data.feedbacks_until_training ?? "?";
            thanksEl.innerText = `🙏 Cảm ơn!${c3Note} Còn ${remaining} feedback nữa để trigger training FL.`;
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

if (!(window.location.port === "8000" && window.location.pathname.startsWith("/dashboard"))) {
    createUI();
    createMultiClaimUI();
}
