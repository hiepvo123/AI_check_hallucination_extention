// ============================================================
// C-FedRAG Background Service Worker (Manifest V3)
// ============================================================
// Giải quyết triệt để lỗi chặn kết nối trên Chrome (HTTPS Mixed Content,
// Content-Security-Policy connect-src của ChatGPT/Gemini/Claude,
// Chrome Private Network Access PNA, và xung đột IPv6 localhost vs 127.0.0.1 trên Windows).

const API_BASES = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
];

async function fetchWithFallback(pathOrUrl, options = {}) {
    let relativePath = pathOrUrl;
    for (const base of API_BASES) {
        if (relativePath.startsWith(base)) {
            relativePath = relativePath.slice(base.length);
            break;
        }
    }
    if (!relativePath.startsWith("/")) {
        relativePath = "/" + relativePath;
    }

    let lastErr = null;
    for (const base of API_BASES) {
        const targetUrl = `${base}${relativePath}`;
        try {
            const fetchOpts = {
                method: options.method || "GET",
                headers: options.headers || { "Content-Type": "application/json" },
            };
            if (options.body !== undefined && options.body !== null) {
                fetchOpts.body = typeof options.body === "string"
                    ? options.body
                    : JSON.stringify(options.body);
            }
            const res = await fetch(targetUrl, fetchOpts);
            const rawText = await res.text();
            let jsonData = null;
            try {
                jsonData = JSON.parse(rawText);
            } catch (_) {
                jsonData = null;
            }
            return {
                ok: res.ok,
                status: res.status,
                data: jsonData,
                text: rawText,
                usedBase: base,
            };
        } catch (err) {
            lastErr = err;
        }
    }
    throw lastErr || new Error("Cannot connect to Local Edge Node on 127.0.0.1:8000 or localhost:8000");
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (!message || message.type !== "CFEDRAG_API_FETCH") {
        return false;
    }
    fetchWithFallback(message.url || message.path || "/health", message.options || {})
        .then(result => sendResponse({ success: true, ...result }))
        .catch(err => sendResponse({
            success: false,
            ok: false,
            status: 0,
            error: err ? String(err.message || err) : "Network error",
        }));
    return true; // Giữ kênh message mở cho async response
});
