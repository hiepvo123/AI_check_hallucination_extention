const LOCAL_API = "http://localhost:8000";
const LOCAL_API_FALLBACK = "http://127.0.0.1:8000";

async function popupFetch(url, options = {}) {
    const pathPart = url
        .replace(/^https?:\/\/127\.0\.0\.1:8000/i, "")
        .replace(/^https?:\/\/localhost:8000/i, "");
    const candidates = [`${LOCAL_API}${pathPart}`, `${LOCAL_API_FALLBACK}${pathPart}`];
    let lastErr = null;
    for (const c of candidates) {
        try {
            return await fetch(c, options);
        } catch (err) {
            lastErr = err;
        }
    }
    throw lastErr || new Error("Cannot connect to Local Edge Node");
}

function formatTierBadge(tier) {
    if (tier === 1) return `<span class="tier-badge t1">Tier 1 (1.0)</span>`;
    if (tier === 2) return `<span class="tier-badge t2">Tier 2 (0.6)</span>`;
    if (tier === 3) return `<span class="tier-badge t3">Tier 3 (0.2)</span>`;
    return `<span class="tier-badge t0">Đã chặn (0.0)</span>`;
}

function renderCustomOverrides(customOverrides, effective) {
    const container = document.getElementById("custom-tier-list");
    if (!container) return;

    const newsCustom = (customOverrides && customOverrides.news) || {};
    const lawCustom = (customOverrides && customOverrides.law) || {};
    const newsEntries = Object.entries(newsCustom);
    const lawEntries = Object.entries(lawCustom);

    const totalNews = effective && effective.news ? Object.keys(effective.news).length : 0;
    const totalLaw = effective && effective.law ? Object.keys(effective.law).length : 0;

    if (newsEntries.length === 0 && lawEntries.length === 0) {
        container.innerHTML =
            `<div>✅ Đang dùng <b>Bộ Gợi ý Mặc định Chuẩn</b> (${totalNews} nguồn News/Parent, ${totalLaw} nguồn Law).</div>` +
            `<div style="margin-top:3px; color:#888;">Bạn có thể thêm domain tôn giáo/tổ chức tín nhiệm hoặc đổi Tier ở trên.</div>`;
        return;
    }

    let html = `<div style="margin-bottom:4px; color:#a5d6a7;"><b>Nguồn tùy chỉnh cá nhân đang bật:</b></div>`;
    for (const [dom, tier] of newsEntries) {
        html += `<div style="margin-bottom:2px;">• [News] <b>${dom}</b> ${formatTierBadge(tier)}</div>`;
    }
    for (const [dom, tier] of lawEntries) {
        html += `<div style="margin-bottom:2px;">• [Law] <b>${dom}</b> ${formatTierBadge(tier)}</div>`;
    }
    container.innerHTML = html;
}

async function fetchStats() {
    const statusEl = document.getElementById("server-status");
    const indicator = document.getElementById("status-indicator");
    
    try {
        const resHealth = await popupFetch(`${LOCAL_API}/health`);
        if (resHealth.ok) {
            statusEl.innerText = "Online";
            statusEl.style.color = "#4caf50";
            indicator.classList.add("online");
            
            const resStats = await popupFetch(`${LOCAL_API}/stats`);
            const stats = await resStats.json();
            
            document.getElementById("stat-logs").innerText = stats.total_logs;
            document.getElementById("stat-labeled").innerText = stats.labeled;
            document.getElementById("stat-facts").innerText = stats.total_facts_in_rag;
            
            const resBuffer = await popupFetch(`${LOCAL_API}/feedback-status`);
            const buffer = await resBuffer.json();
            document.getElementById("stat-fl-buffer").innerText = `${buffer.feedback_buffer} / ${buffer.threshold}`;

            const resTrust = await popupFetch(`${LOCAL_API}/trust-sources`);
            if (resTrust.ok) {
                const trustData = await resTrust.json();
                renderCustomOverrides(trustData.custom_overrides, trustData.effective);
            }
        }
    } catch (err) {
        statusEl.innerText = "Offline";
        statusEl.style.color = "#ff4a4a";
        indicator.classList.remove("online");
        document.getElementById("stat-logs").innerText = "-";
        document.getElementById("stat-labeled").innerText = "-";
        document.getElementById("stat-facts").innerText = "-";
        document.getElementById("stat-fl-buffer").innerText = "-";
    }
}

document.getElementById("btn-refresh").addEventListener("click", fetchStats);

const btnOpenFullDashboard = document.getElementById("btn-open-full-dashboard");
if (btnOpenFullDashboard) {
    btnOpenFullDashboard.addEventListener("click", () => {
        if (typeof chrome !== "undefined" && chrome.tabs && chrome.tabs.create) {
            chrome.tabs.create({ url: `${LOCAL_API}/dashboard` });
        } else {
            window.open(`${LOCAL_API}/dashboard`, "_blank");
        }
    });
}

document.getElementById("suggested-domain-select").addEventListener("change", (e) => {
    const val = e.target.value;
    if (!val) return;
    const [dom, scope, tier] = val.split("|");
    document.getElementById("custom-domain-input").value = dom;
    document.getElementById("custom-scope-select").value = scope;
    document.getElementById("custom-tier-select").value = tier;
    fetchTierRecommendation();
});

async function fetchTierRecommendation() {
    const domInput = document.getElementById("custom-domain-input");
    const scopeSelect = document.getElementById("custom-scope-select");
    const tierSelect = document.getElementById("custom-tier-select");
    const box = document.getElementById("tier-recommend-box");
    if (!domInput || !box) return;

    const rawDomain = (domInput.value || "").trim();
    if (!rawDomain) {
        box.style.display = "none";
        return;
    }

    box.style.display = "block";
    box.style.borderLeftColor = "#42a5f5";
    box.innerHTML = "⏳ Đang kiểm định nguồn và tra cứu lịch sử cặp evidence...";

    try {
        const scope = scopeSelect ? scopeSelect.value : "news";
        const url = `${LOCAL_API}/trust-sources/recommend?domain=${encodeURIComponent(rawDomain)}&scope=${encodeURIComponent(scope)}`;
        const res = await popupFetch(url);
        const data = await res.json();
        if (!res.ok) {
            box.style.borderLeftColor = "#ef5350";
            box.innerHTML = `⚠️ ${data.detail || "Tên miền không hợp lệ."}`;
            return;
        }

        const statusMap = {
            "VERIFIED_REGISTRY": { icon: "✅", text: "Đã kiểm định trong danh mục chuẩn", color: "#4caf50" },
            "EMPIRICALLY_AUDITED": { icon: "🧪", text: "Đã kiểm chứng thực nghiệm", color: "#66bb6a" },
            "UNVERIFIED_NEW": { icon: "🆕", text: "Nguồn mới chưa kiểm định", color: "#ffa726" },
            "LOW_TRUST_WARNING": { icon: "⚠️", text: "Cảnh báo độ tin cậy thấp", color: "#ef5350" },
        };
        const st = statusMap[data.verified_status] || statusMap["UNVERIFIED_NEW"];
        box.style.borderLeftColor = st.color;

        const reasonsHtml = (data.reasons || []).map(r => `<div>• ${r}</div>`).join("");
        const warningsHtml = (data.warnings || []).map(w => `<div style="color:#ff8a80;">⚠️ ${w}</div>`).join("");

        box.innerHTML =
            `<div><b>💡 Gợi ý: ${formatTierBadge(data.recommended_tier)}</b> <span style="color:${st.color}; font-size:10.5px;">(${st.icon} ${st.text})</span></div>` +
            `<div style="margin-top:3px; color:#90caf9;">📊 <b>Lịch sử kiểm chứng:</b> ${data.evidence_summary}</div>` +
            warningsHtml +
            `<div style="margin-top:2px; color:#ccc;">${reasonsHtml}</div>` +
            `<div style="margin-top:3px; color:#9e9e9e; font-size:10px;">Bạn vẫn có thể tự chọn bất kỳ Tier nào bên dưới trước khi bấm Lưu.</div>`;

        if (tierSelect && [0, 1, 2, 3].includes(data.recommended_tier)) {
            tierSelect.value = String(data.recommended_tier);
        }
    } catch (err) {
        box.style.borderLeftColor = "#ef5350";
        box.innerHTML = "⚠️ Không thể kết nối Local Edge Node để gợi ý Tier.";
    }
}

const btnRecommendTier = document.getElementById("btn-recommend-tier");
if (btnRecommendTier) {
    btnRecommendTier.addEventListener("click", fetchTierRecommendation);
}
const customDomainInputEl = document.getElementById("custom-domain-input");
if (customDomainInputEl) {
    customDomainInputEl.addEventListener("blur", () => {
        if ((customDomainInputEl.value || "").trim().includes(".")) {
            fetchTierRecommendation();
        }
    });
}
const customScopeSelectEl = document.getElementById("custom-scope-select");
if (customScopeSelectEl) {
    customScopeSelectEl.addEventListener("change", () => {
        if ((customDomainInputEl && customDomainInputEl.value || "").trim().includes(".")) {
            fetchTierRecommendation();
        }
    });
}

document.getElementById("btn-save-domain").addEventListener("click", async () => {
    const domInput = document.getElementById("custom-domain-input");
    const suggestedSelect = document.getElementById("suggested-domain-select");
    const scope = document.getElementById("custom-scope-select").value;
    const tier = parseInt(document.getElementById("custom-tier-select").value, 10);
    let rawDomain = (domInput ? domInput.value : "").trim().toLowerCase();
    let domain = rawDomain.replace(/^https?:\/\//, "").split("/")[0].split("?")[0].replace(/^www\./, "");
    if (!domain || !domain.includes(".")) {
        alert("Vui lòng nhập tên miền hợp lệ (vd: vaticannews.va, plo.vn)!");
        return;
    }

    try {
        const res = await popupFetch(`${LOCAL_API}/trust-sources`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scope, domain, tier }),
        });
        if (res.ok) {
            if (suggestedSelect) suggestedSelect.selectedIndex = 0;
            await fetchStats();
        } else {
            const errData = await res.json().catch(() => ({}));
            alert(`Lỗi: ${errData.detail || "Không thể lưu tùy chỉnh nguồn."}`);
        }
    } catch (err) {
        console.error("Failed to update custom domain tier:", err);
        alert("Lỗi kết nối Local Edge Node khi lưu nguồn.");
    }
});

document.getElementById("btn-apply-preset").addEventListener("click", async () => {
    const presetSelect = document.getElementById("trust-preset-select");
    const presetId = presetSelect ? presetSelect.value : "";
    if (!presetId) return;

    try {
        const res = await popupFetch(`${LOCAL_API}/trust-sources/preset`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ preset_id: presetId }),
        });
        if (res.ok) {
            await fetchStats();
        } else {
            const errData = await res.json().catch(() => ({}));
            alert(`Lỗi áp dụng Preset: ${errData.detail || "Không hợp lệ"}`);
        }
    } catch (err) {
        console.error("Failed to apply trust preset:", err);
        alert("Lỗi kết nối Local Edge Node khi áp dụng preset.");
    }
});

document.getElementById("btn-reset-domains").addEventListener("click", async () => {
    try {
        const res = await popupFetch(`${LOCAL_API}/trust-sources/reset`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scope: "all" }),
        });
        if (res.ok) {
            await fetchStats();
        }
    } catch (err) {
        console.error("Failed to reset custom domain tiers:", err);
    }
});

// --- 3b. GÓI NGUỒN NHÓM LỚP (OFFLINE SHARING) ---
const btnApplyPack = document.getElementById("btn-apply-pack");
if (btnApplyPack) {
    btnApplyPack.addEventListener("click", async () => {
        const packSelect = document.getElementById("popup-pack-select");
        const packId = packSelect ? packSelect.value : "";
        try {
            const packsRes = await popupFetch(`${LOCAL_API}/trust-sources/classroom-packs`);
            if (!packsRes.ok) throw new Error("Không thể tải danh sách gói");
            const packsData = await packsRes.json();
            const targetPack = (packsData.packs || []).find(p => p.id === packId);
            if (!targetPack) {
                alert("Không tìm thấy gói đã chọn.");
                return;
            }

            const impRes = await popupFetch(`${LOCAL_API}/trust-sources/import-pack`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ pack_data: targetPack, merge_mode: "merge" })
            });
            if (impRes.ok) {
                const impData = await impRes.json();
                alert(`Đã nạp thành công: ${impData.pack_name} (+${impData.total_imported} nguồn)!`);
                await fetchStats();
            } else {
                alert("Lỗi khi nạp gói lớp học.");
            }
        } catch (err) {
            alert("Lỗi kết nối Local Edge Node khi nạp gói.");
        }
    });
}

const btnExportPack = document.getElementById("btn-export-pack");
if (btnExportPack) {
    btnExportPack.addEventListener("click", async () => {
        try {
            const res = await popupFetch(`${LOCAL_API}/trust-sources/export-pack`, {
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
                    alert("Đã sao chép mã Gói Nguồn JSON vào clipboard! Bạn có thể dán gửi Zalo/nhóm lớp.");
                } else {
                    prompt("Copy mã Gói Nguồn này:", packStr);
                }
            }
        } catch (err) {
            alert("Không thể xuất gói nguồn.");
        }
    });
}

const btnToggleImportPack = document.getElementById("btn-toggle-import-pack");
const popupImportBox = document.getElementById("popup-import-box");
if (btnToggleImportPack && popupImportBox) {
    btnToggleImportPack.addEventListener("click", () => {
        const isHide = popupImportBox.style.display === "none";
        popupImportBox.style.display = isHide ? "block" : "none";
    });
}

const btnConfirmImportPack = document.getElementById("btn-confirm-import-pack");
if (btnConfirmImportPack) {
    btnConfirmImportPack.addEventListener("click", async () => {
        const txt = (document.getElementById("popup-import-textarea")?.value || "").trim();
        if (!txt) {
            alert("Vui lòng dán mã JSON gói nguồn vào ô.");
            return;
        }
        try {
            const packData = JSON.parse(txt);
            const res = await popupFetch(`${LOCAL_API}/trust-sources/import-pack`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ pack_data: packData, merge_mode: "merge" })
            });
            if (res.ok) {
                const resJson = await res.json();
                alert(`Đã nạp thành công: ${resJson.pack_name} (+${resJson.total_imported} nguồn)!`);
                popupImportBox.style.display = "none";
                document.getElementById("popup-import-textarea").value = "";
                await fetchStats();
            } else {
                const err = await res.json().catch(() => ({}));
                alert(`Lỗi nạp gói: ${err.detail || "Không hợp lệ"}`);
            }
        } catch (err) {
            alert("Dữ liệu gói không đúng định dạng JSON.");
        }
    });
}

// --- 3c. ĐÁNH GIÁ NGUỒN ("NGUỒN NÀY TỐT NÈ!") ---
const btnSubmitSourceFb = document.getElementById("btn-submit-source-fb");
if (btnSubmitSourceFb) {
    btnSubmitSourceFb.addEventListener("click", async () => {
        const domInput = document.getElementById("fb-domain-input");
        const tagInput = document.getElementById("fb-tag-input");
        const commentInput = document.getElementById("fb-comment-input");
        let domain = (domInput ? domInput.value : "").trim().toLowerCase();
        domain = domain.replace(/^https?:\/\//, "").split("/")[0].split("?")[0].replace(/^www\./, "");
        if (!domain || !domain.includes(".")) {
            alert("Vui lòng nhập tên miền hợp lệ (vd: toanmath.com)!");
            return;
        }

        try {
            const res = await popupFetch(`${LOCAL_API}/trust-sources/feedback`, {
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
                alert(`Đã ghi nhận: "Nguồn ${domain} tốt nè!" (+1 Uy tín cộng đồng)`);
                fetchCommunityReviews();
            } else {
                alert("Không thể gửi đánh giá nguồn.");
            }
        } catch (err) {
            alert("Lỗi kết nối khi gửi đánh giá.");
        }
    });
}

async function fetchCommunityReviews() {
    const box = document.getElementById("popup-community-reviews");
    if (!box) return;
    try {
        const res = await popupFetch(`${LOCAL_API}/trust-sources/feedback`);
        if (!res.ok) return;
        const data = await res.json();
        const allFb = data.all_feedbacks || {};
        const entries = Object.entries(allFb).slice(0, 3);
        if (entries.length === 0) {
            box.innerText = "Chưa có đánh giá nào từ cộng đồng.";
            return;
        }
        let html = `<b>🏆 Đánh giá gần đây từ nhóm lớp:</b><br>`;
        for (const [dom, info] of entries) {
            const up = info.upvotes || 0;
            const tag = (info.tags && info.tags[0]) || "#Chung";
            const latest = (info.reviews && info.reviews[0]) ? info.reviews[0].comment : "Nguồn uy tín";
            html += `• <b>${dom}</b> (${up} 👍, ${tag}): <i>"${latest.slice(0, 45)}"</i><br>`;
        }
        box.innerHTML = html;
    } catch (_) {}
}

document.addEventListener("DOMContentLoaded", () => {
    fetchStats();
    fetchCommunityReviews();
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
        chrome.storage.local.get(["userProfile"], (res) => {
            if (res.userProfile) {
                document.getElementById("user-profile").value = res.userProfile;
            }
        });
    }
});

document.getElementById("user-profile").addEventListener("change", (e) => {
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
        chrome.storage.local.set({ userProfile: e.target.value });
    }
});

// ============================================================
// 4. KIỂM CHỨNG ĐA PHƯƠNG THỨC (ĐỒ THỊ TOÁN / ẢNH VĂN BẢN)
// ============================================================

const mmSampleSelect = document.getElementById("mm-sample-select");
if (mmSampleSelect) {
    mmSampleSelect.addEventListener("change", (e) => {
        if (e.target.value) {
            document.getElementById("mm-caption-input").value = e.target.value;
        }
    });
}

function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = (err) => reject(err);
        reader.readAsDataURL(file);
    });
}

const btnCheckMM = document.getElementById("btn-check-multimodal");
if (btnCheckMM) {
    btnCheckMM.addEventListener("click", async () => {
        const caption = (document.getElementById("mm-caption-input").value || "").trim();
        const fileInput = document.getElementById("mm-image-input");
        const box = document.getElementById("mm-result-box");
        let imageBase64 = null;

        if (fileInput && fileInput.files && fileInput.files[0]) {
            try {
                imageBase64 = await readFileAsBase64(fileInput.files[0]);
            } catch (_) {}
        }

        if (!caption && !imageBase64) {
            box.style.display = "block";
            box.style.borderLeftColor = "#ff9800";
            box.innerText = "⚠️ Vui lòng chọn mẫu đồ thị/văn bản hoặc tải ảnh lên để kiểm chứng.";
            return;
        }

        btnCheckMM.innerText = "⏳ Đang kiểm chứng...";
        btnCheckMM.disabled = true;

        try {
            const res = await popupFetch(`${LOCAL_API}/check-multimodal`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    caption_or_ocr_text: caption,
                    image_base64: imageBase64,
                }),
            });
            const data = await res.json();
            const isFalse = data.verdict === "CONFIRMED_FALSE";
            const isTrue = data.verdict === "CONFIRMED_TRUE";
            box.style.display = "block";
            box.style.borderLeftColor = isFalse ? "#ff4a4a" : isTrue ? "#4caf50" : "#ff9800";

            let html = `<div><b>${isFalse ? "❌ CONFIRMED_FALSE (Phát hiện Bịa đặt)" : isTrue ? "✅ CONFIRMED_TRUE (Chính xác)" : "⚠️ " + data.verdict}</b> — Độ tin cậy: <b>${data.confidence_percent ?? 0}%</b></div>`;
            html += `<div style="margin-top:4px;">${data.explanation || ""}</div>`;

            if (Array.isArray(data.visual_checks) && data.visual_checks.length > 0) {
                html += `<div style="margin-top:5px; border-top:1px solid #3a3a3a; padding-top:4px;"><b>📐 Đối chiếu Thuộc tính Đồ thị (SymPy):</b></div>`;
                for (const vc of data.visual_checks) {
                    const icon = vc.matched ? "✅" : "❌";
                    html += `<div>${icon} <b>${vc.feature}</b>: AI nêu <code>${vc.claimed}</code> | Chuẩn: <code>${vc.ground_truth}</code></div>`;
                }
            }
            box.innerHTML = html;
            await fetchStats();
        } catch (err) {
            box.style.display = "block";
            box.style.borderLeftColor = "#ff4a4a";
            box.innerText = "❌ Lỗi kết nối tới Local Edge Node (localhost:8000).";
        } finally {
            btnCheckMM.innerText = "🖼️ Kiểm chứng Đa phương thức";
            btnCheckMM.disabled = false;
        }
    });
}

