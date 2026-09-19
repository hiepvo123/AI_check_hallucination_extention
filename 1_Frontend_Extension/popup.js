const LOCAL_API = "http://localhost:8000";

async function fetchStats() {
    const statusEl = document.getElementById("server-status");
    const indicator = document.getElementById("status-indicator");
    
    try {
        const resHealth = await fetch(`${LOCAL_API}/health`);
        if (resHealth.ok) {
            statusEl.innerText = "Online";
            statusEl.style.color = "#4caf50";
            indicator.classList.add("online");
            
            const resStats = await fetch(`${LOCAL_API}/stats`);
            const stats = await resStats.json();
            
            document.getElementById("stat-logs").innerText = stats.total_logs;
            document.getElementById("stat-labeled").innerText = stats.labeled;
            document.getElementById("stat-facts").innerText = stats.total_facts_in_rag;
            
            const resBuffer = await fetch(`${LOCAL_API}/feedback-status`);
            const buffer = await resBuffer.json();
            document.getElementById("stat-fl-buffer").innerText = `${buffer.feedback_buffer} / ${buffer.threshold}`;
            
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

document.addEventListener("DOMContentLoaded", fetchStats);
